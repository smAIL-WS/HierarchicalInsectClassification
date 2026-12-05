"""
Train the flat comparison model (FlatClassifier, Section 3.3.4): one sigmoid output per hierarchy class.

Loss: class-balanced binary cross-entropy (Cui et al., 2019) on multi-label targets (the image's deepest
labelled class and all its ancestors). Outputs for classes below an image's labelled depth are excluded
from its loss, because an image labelled only to, e.g., order may belong to any of the families within
that order. Every binary term of an image is weighted by the class-balanced weight of the image's
(deepest labelled) class, with the weights normalised to mean 1. Targets are smoothed
(y * (1 - eps) + eps / 2) with eps = config.LABEL_SMOOTHING, mirroring the label smoothing of the
cross-entropy terms of the hierarchical model.

Everything else matches main.py --select_on_val: training on the training split, progressive resizing
and augmentation, SGD + OneCycle with the same learning rates, mixed precision, gradient clipping and
bias initialisation from class priors. After each epoch the L5 accuracy on the validation split is
computed (selection.py) and the checkpoint with the highest value is kept.

Usage:
    python insect_hier_class/train_flat.py --backbone resnet18 --use_pretrained --run_tag flat
"""
import argparse
import csv
import random
import time
from datetime import datetime
from multiprocessing import Manager

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast
from torch import GradScaler
from torch.optim.lr_scheduler import OneCycleLR

import config
from baselines import FlatClassifier, multilabel_targets
from hierarchical_target_generation_utils import raw_class_weight
from insect_dataset_loader import InsectDataset, DynamicTransform, safe_collate
from main import setup_backbone
from selection import val_selection_score
from transforms_utils import build_test_transform


def arg_parse():
    p = argparse.ArgumentParser(description='Training of the flat comparison model (Section 3.3.4)')
    p.add_argument('--worker', default=config.DEFAULT_NUM_WORKERS, type=int)
    p.add_argument('--seed', type=int, default=config.DEFAULT_SEED)
    p.add_argument('--epoch', type=int, default=config.DEFAULT_NUM_EPOCHS)
    p.add_argument('--batch', type=int, default=config.DEFAULT_BATCH_SIZE)
    p.add_argument('--device', default='0')
    p.add_argument('--backbone', type=str, default='resnet18', choices=list(config.BACKBONE_CONFIGS.keys()))
    p.add_argument('--use_pretrained', action='store_true')
    p.add_argument('--class_weighting', type=str, default=config.CLASS_WEIGHTING,
                   choices=['effective', 'none'])
    p.add_argument('--run_tag', type=str, default='flat')
    return p.parse_args()


def worker_init_fn(worker_id, epoch_tracker):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    ds = torch.utils.data.get_worker_info().dataset
    if hasattr(ds.transform, 'set_epoch'):
        ds.transform.set_epoch(epoch_tracker['current'])


def main():
    args = arg_parse()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    config.MODEL_TYPE = 'flat'
    config.CLASS_WEIGHTING = args.class_weighting
    device = torch.device(f'cuda:{args.device}')
    eps = getattr(config, 'LABEL_SMOOTHING', 0.1)

    manager = Manager()
    epoch_tracker = manager.dict(); epoch_tracker['current'] = 0
    dyn = DynamicTransform(schedule=config.PROGRESSIVE_RESIZE_SCHEDULE,
                           aug_config=config.TRAIN_AUGMENTATION, epoch_tracker=epoch_tracker)
    trainset = InsectDataset(config.get_train_list_path(), input_transform=dyn)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.batch, shuffle=True, num_workers=args.worker,
        persistent_workers=True, pin_memory=True, prefetch_factor=4,
        worker_init_fn=lambda wid: worker_init_fn(wid, epoch_tracker),
        collate_fn=safe_collate, drop_last=False)
    valset = InsectDataset(config.get_val_list_path(), input_transform=build_test_transform(
        image_size=config.PROGRESSIVE_RESIZE_SCHEDULE['final'], aug=config.TEST_AUGMENTATION))
    valloader = torch.utils.data.DataLoader(valset, batch_size=args.batch, shuffle=False,
                                            num_workers=max(1, args.worker // 2), pin_memory=True,
                                            collate_fn=safe_collate)

    backbone, _, _ = setup_backbone(args.backbone, args.use_pretrained)
    net = FlatClassifier(model=backbone, backbone_name=args.backbone).to(device)
    T_all, M_all = multilabel_targets()
    T_all, M_all = T_all.to(device), M_all.to(device)

    # Node counts in the training data: number of samples for which the node is positive
    labels = torch.tensor(trainset.labels, dtype=torch.long)
    pos_counts = T_all.cpu()[labels].sum(0)                     # [N]
    print('Node positive counts:', {i: int(c) for i, c in enumerate(pos_counts.tolist())})

    with torch.no_grad():   # bias init: logit of the node prior
        p = (pos_counts / len(labels)).clamp(1e-4, 1 - 1e-4)
        net.classifier.bias.copy_(torch.log(p / (1 - p)).to(device))

    # class-balanced weights: one weight per deepest-label class, mean 1 over classes
    label_ids = sorted(set(trainset.labels))
    lab_counts = torch.bincount(labels, minlength=config.TOTAL_NODES)
    raw_s = torch.tensor([raw_class_weight(int(lab_counts[g]), args.class_weighting) for g in label_ids])
    sample_w_of_label = torch.zeros(config.TOTAL_NODES)
    sample_w_of_label[label_ids] = raw_s / raw_s.mean()
    sample_w_of_label = sample_w_of_label.to(device)
    print('Class-balanced weights (mean 1): min %.4f max %.4f'
          % (sample_w_of_label[label_ids].min(), sample_w_of_label[label_ids].max()))

    backbone_ids = {id(q) for q in net.backbone.parameters()}
    head_params = [q for q in net.parameters() if id(q) not in backbone_ids]
    optimizer = optim.SGD([
        {'params': head_params, 'lr': config.LR_CLASSIFIER},
        {'params': net.backbone.parameters(), 'lr': config.LR_BACKBONE},
    ], momentum=config.MOMENTUM, weight_decay=config.WEIGHT_DECAY)
    scheduler = OneCycleLR(optimizer, max_lr=[config.LR_CLASSIFIER * 2.5, config.LR_BACKBONE * 2.5],
                           total_steps=args.epoch * len(trainloader), pct_start=0.3,
                           anneal_strategy='cos', div_factor=25.0, final_div_factor=1e4)
    scaler = GradScaler()

    now = datetime.now().strftime('%Y-%m-%d_%H-%M')
    save_name = (f"{config.DATASET_NAME}_{args.epoch}_{config.PROGRESSIVE_RESIZE_SCHEDULE['initial']}"
                 f"_bz{args.batch}_{args.backbone}_OneCycle_{now}_{args.run_tag}")
    log_path = config.MODELS_DIR / f'trainlog_{save_name}.csv'
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'image_size', 'train_loss', 'val_L5_acc', 'epoch_time_s'])

    best = -1.0
    for epoch in range(args.epoch):
        epoch_tracker['current'] = epoch
        trainset.transform.set_epoch(epoch)
        net.train()
        t0 = time.time(); loss_sum = 0.0; n_seen = 0
        for inputs, targets, _, _ in trainloader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device)
            y = T_all[targets] * (1 - eps) + eps / 2
            m = M_all[targets]
            optimizer.zero_grad()
            with autocast(device_type='cuda'):
                logits = net(inputs)
            bce = F.binary_cross_entropy_with_logits(logits.float(), y, reduction='none')
            wm = m * sample_w_of_label[targets].unsqueeze(1)
            loss = (bce * wm).sum() / wm.sum().clamp(min=1e-8)
            if not torch.isfinite(loss):
                raise ValueError(f'NaN/Inf loss at epoch {epoch}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            loss_sum += loss.item() * targets.numel(); n_seen += targets.numel()
        val_acc = val_selection_score(net, valloader, device, None)
        dt = time.time() - t0
        size = dyn.get_image_size()
        print(f'[Flat] epoch {epoch} size {size} loss {loss_sum / n_seen:.4f} '
              f'val L5 acc {val_acc:.2f}% ({dt:.0f}s)', flush=True)
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, size, loss_sum / n_seen, val_acc, dt])
        if val_acc > best:
            best = val_acc
            net.cpu(); torch.save(net, config.MODELS_DIR / f'model_{save_name}.pth'); net.to(device)
            print(f'  new best (validation) checkpoint at epoch {epoch}', flush=True)

    print(f'Best validation L5 accuracy {best:.2f}%.')


if __name__ == '__main__':
    main()
