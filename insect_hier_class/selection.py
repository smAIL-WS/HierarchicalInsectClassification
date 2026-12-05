"""
Checkpoint selection on the validation split (comparison models and ablation, Section 3.3.4).

After each epoch, the L5 accuracy on the validation split (all validation images with an L5 label;
no confidence threshold) is computed with the decoding that belongs to each model type (MAP over
valid states for the hierarchical model, per-level argmax for the comparison models), and the
checkpoint with the highest value is kept.
"""
import torch

from evaluate_variants import decode


@torch.no_grad()
def val_selection_score(net, val_loader, device, state_space):
    was_training = net.training
    net.eval()
    T5, pred, _ = decode(net, val_loader, device, state_space)
    if was_training:
        net.train()
    gt = T5[:, 4]
    valid = gt >= 0
    from config import GLOBAL_INDEX_RANGES
    start = GLOBAL_INDEX_RANGES['leaf'][0]
    correct = (pred[valid, 4] - start) == gt[valid]
    return 100.0 * correct.float().mean().item()
