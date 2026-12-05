"""
Evaluate the hierarchical model, its ablation variants and the comparison models with one common
protocol (Section 3.3.4 of the paper).

For every checkpoint the images are decoded into a predicted path (one class per level) and a
confidence score for every class:
  - hierarchical (HIFD2): sigmoid outputs, MAP over valid states (as in analysis_metrics.py)
  - multi-head:           independent per-level argmax of the softmax; confidence = softmax probability
  - flat (multi-label):   one sigmoid per class; per-level argmax of the sigmoid scores;
                          confidence = sigmoid score
Then the confidence backoff of analysis_metrics.py is applied for each threshold T (T = 0 means no
backoff), and per-level metrics are computed with the same definitions as analysis_metrics.py
(coverage, accuracy-on-covered, MCC on covered images, per-class precision, recall and F1), plus
  - macro-F1: mean of the per-class F1-scores of a level
  - path consistency: share of images whose predictions at the different levels form a valid path
    in the hierarchy

Sanity check: for the published checkpoint at T = 0.6 the level metrics equal Table 2.

Usage:
  python insect_hier_class/evaluate_variants.py \
      --model full=data/model_full.pth --model flat=data/model_flat.pth \
      --thresholds 0 0.6 --out_dir data/comparison_eval
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef

import config
from baselines import FlatClassifier, MultiHeadClassifier
from hierarchical_model import HIFD2
from hierarchical_target_generation_utils import get_5_level_targets
from insect_dataset_loader import InsectDataset
from transforms_utils import build_test_transform
from tree_loss import TreeLoss

LEVELS = ['pf4', 'pf3', 'pf2', 'pf1', 'leaf']
LEVEL_NAMES = {'pf4': 'L1', 'pf3': 'L2', 'pf2': 'L3', 'pf1': 'L4', 'leaf': 'L5'}
SENT = config.SENTINEL_VALUE


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', action='append', required=True, help='name=path/to/checkpoint.pth')
    p.add_argument('--thresholds', type=float, nargs='+', default=[0.0, 0.6])
    p.add_argument('--out_dir', type=Path, default=config.DATA_DIR / 'comparison_eval')
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--device_id', type=str, default='0')
    p.add_argument('--split', choices=['test', 'val', 'train'], default='test')
    return p.parse_args()


def valid_prefixes():
    out = set()
    for path in config.HIERARCHY:
        for k in range(1, len(path) + 1):
            out.add(tuple(path[:k]))
    return out


@torch.no_grad()
def decode(net, loader, device, S_states):
    """Return targets [B,5] (local ids or -1), predicted path [B,5] (global ids or -1), conf [B,N]."""
    all_t, all_p, all_c = [], [], []
    for inputs, targets, _, _ in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        t = get_5_level_targets(targets, device, config.DATASET_NAME, config.HIERARCHY, run_folder=config.RUN_FOLDER)
        T5 = torch.stack(t, dim=1)
        B = inputs.shape[0]
        if isinstance(net, FlatClassifier):
            conf = torch.sigmoid(net(inputs).float())                  # [B, N] one sigmoid per node
        else:
            masks = {lvl: (t[i] != SENT) for i, lvl in enumerate(LEVELS)}
            outs = net(inputs, masks_dict=masks)
            if isinstance(net, MultiHeadClassifier):
                conf = torch.cat([F.softmax(o.float(), dim=1) for o in outs], dim=1)   # [B, N]
            else:
                conf = torch.cat([torch.sigmoid(o.float()) for o in outs], dim=1)
        pred = torch.full((B, 5), -1, dtype=torch.long, device=device)
        if isinstance(net, (FlatClassifier, MultiHeadClassifier)):
            # comparison models: highest-scoring class of each level, independently per level
            for d, lvl in enumerate(LEVELS):
                s, e = config.GLOBAL_INDEX_RANGES[lvl]
                pred[:, d] = conf[:, s:e].argmax(1) + s
        else:
            # hierarchical: MAP over valid states on sigmoid outputs (as analysis_metrics.py)
            best = S_states[(S_states @ conf.T).argmax(0)]              # [B, N]
            for d, lvl in enumerate(LEVELS):
                s, e = config.GLOBAL_INDEX_RANGES[lvl]
                act = best[:, s:e] > 0
                has = act.any(1)
                pred[has, d] = act.float().argmax(1)[has] + s
        all_t.append(T5.cpu()); all_p.append(pred.cpu()); all_c.append(conf.cpu())
    return torch.cat(all_t), torch.cat(all_p), torch.cat(all_c)


def backoff(T5, pred, conf, thr):
    """Confidence backoff bounded by the label depth, identical to hierarchical_predict_map_backoff_sigmoid
    in analysis_metrics.py."""
    B = T5.shape[0]
    avail = T5 != SENT
    gt_depth = 4 - torch.flip(avail.int(), dims=[1]).argmax(1)
    trunc = pred.clone()
    for d in range(5):
        trunc[gt_depth < d, d] = -1
    acc_level = torch.full((B,), -1, dtype=torch.long)
    for d in reversed(range(5)):
        m = (acc_level == -1) & (gt_depth >= d)
        if not m.any():
            continue
        idx = torch.where(m)[0]
        cand = trunc[idx, d]
        valid = cand >= 0
        c = torch.zeros(len(idx))
        c[valid] = conf[idx[valid], cand[valid]]
        accept = valid if d == 0 else valid & (c >= thr)
        acc_level[idx[accept]] = d
    return trunc, acc_level, gt_depth


def level_metrics(T5, trunc, acc_level, lvl_idx):
    lvl = LEVELS[lvl_idx]
    s, _ = config.GLOBAL_INDEX_RANGES[lvl]
    gt = T5[:, lvl_idx]
    v = gt != SENT
    gt_v = gt[v].numpy()
    pr = trunc[v, lvl_idx]
    covered = ((pr >= 0) & (acc_level[v] >= lvl_idx)).numpy()
    pred_local = np.where(covered, (pr - s).numpy(), -1)
    total = len(gt_v); cov = int(covered.sum())
    tp = int(((pred_local == gt_v) & covered).sum())
    mcc = matthews_corrcoef(gt_v[covered], pred_local[covered]) if cov else 0.0
    f1s, rows = [], []
    for c in sorted(np.unique(gt_v)):
        sup = int((gt_v == c).sum())
        tp_c = int(((gt_v == c) & (pred_local == c)).sum())
        fp_c = int(((gt_v != c) & (pred_local == c)).sum())
        rec = tp_c / sup if sup else 0.0
        prec = tp_c / (tp_c + fp_c) if (tp_c + fp_c) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        cov_c = float(covered[gt_v == c].mean())
        f1s.append(f1)
        rows.append(dict(level=LEVEL_NAMES[lvl], class_local=int(c), support=sup, coverage=cov_c,
                         precision=prec, recall=rec, f1=f1))
    summ = dict(level=LEVEL_NAMES[lvl], n=total, coverage=cov / total, accuracy_on_covered=tp / max(1, cov),
                mcc_covered=mcc, macro_f1=float(np.mean(f1s)))
    return summ, rows


def path_consistency(T5, pred, gt_depth, prefixes):
    ok = 0
    for i in range(T5.shape[0]):
        path = tuple(int(x) for x in pred[i, :int(gt_depth[i]) + 1] if x >= 0)
        ok += path in prefixes
    return ok / T5.shape[0]


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{args.device_id}' if torch.cuda.is_available() else 'cpu')
    lst = {'test': config.get_test_list_path(), 'val': config.get_val_list_path(),
           'train': config.get_train_list_path()}[args.split]   # train: no augmentation (test transform)
    ds = InsectDataset(lst, input_transform=build_test_transform(
        image_size=config.PROGRESSIVE_RESIZE_SCHEDULE['final'], aug=config.TEST_AUGMENTATION))
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         num_workers=config.DEFAULT_NUM_WORKERS, pin_memory=True)
    S = TreeLoss(hierarchy=config.HIERARCHY, device=device, run_folder=Path(config.RUN_FOLDER)).stateSpace_unweighted.to(device)
    names = json.load(open(config.get_level_name_maps_path()))
    key = {'pf4': 'parent_folder_4', 'pf3': 'parent_folder_3', 'pf2': 'parent_folder_2',
           'pf1': 'parent_folder_1', 'leaf': 'classification'}
    prefixes = valid_prefixes()
    summary, per_class = [], []
    for spec in args.model:
        name, path = spec.split('=', 1)
        print(f'== {name}: {path}', flush=True)
        net = torch.load(path, map_location=device, weights_only=False).to(device).eval()
        T5, pred, conf = decode(net, loader, device, S)
        gt_depth = 4 - torch.flip((T5 != SENT).int(), dims=[1]).argmax(1)
        cons = path_consistency(T5, pred, gt_depth, prefixes)
        for thr in args.thresholds:
            trunc, acc_level, _ = backoff(T5, pred, conf, thr)
            for li in range(5):
                s, rows = level_metrics(T5, trunc, acc_level, li)
                s.update(model=name, threshold=thr, path_consistency=cons)
                summary.append(s)
                for r in rows:
                    r.update(model=name, threshold=thr,
                             class_name=names[key[LEVELS[li]]][str(r['class_local'])])
                    per_class.append(r)
        print(pd.DataFrame([x for x in summary if x['model'] == name]).round(4).to_string(index=False), flush=True)
    tag = args.split
    pd.DataFrame(summary).to_csv(args.out_dir / f'level_summary_{tag}.csv', index=False)
    pd.DataFrame(per_class).to_csv(args.out_dir / f'per_class_{tag}.csv', index=False)
    print('written to', args.out_dir)


if __name__ == '__main__':
    main()
