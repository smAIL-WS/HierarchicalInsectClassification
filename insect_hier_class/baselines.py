"""
Comparison models (Section 3.3.4 of the paper).

Both share the backbone, input pipeline, augmentations, optimiser, schedule and hyperparameters with
the hierarchical model (HIFD2); only the head and the loss differ. Both predict each level independently.

- MultiHeadClassifier: one softmax classifier per level directly on the pooled backbone features,
  without the level-specific refinement blocks, the coarse-to-fine feature summation and the tree loss.
  Trained with a level-weighted cross-entropy loss in which each image is weighted by the
  class-balanced weight of its class (main.py --model_type multihead).
- FlatClassifier: one sigmoid output per hierarchy class (34 outputs), trained with a class-balanced
  binary cross-entropy loss (Cui et al., 2019) on multi-label targets (deepest labelled class and all
  its ancestors); outputs below the labelled depth of an image are excluded from its loss.
  See train_flat.py.
"""
import torch
import torch.nn as nn

import config


class MultiHeadClassifier(nn.Module):
    """Shared backbone + independent per-level linear heads (softmax at each level)."""

    def __init__(self, model, backbone_name, dataset=None, dropout_rate=None):
        super().__init__()
        num_ftrs = config.BACKBONE_CONFIGS[backbone_name]['num_ftrs']
        dropout_rate = config.DROPOUT_RATE_FC if dropout_rate is None else dropout_rate
        self.backbone = model
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        n = config.NUM_CLASSES_PER_LEVEL
        # Attribute names match HIFD2 so init_classifier_biases_from_counts() works unchanged.
        self.classifier_pf4 = nn.Linear(num_ftrs, n['pf4'])
        self.classifier_pf3 = nn.Linear(num_ftrs, n['pf3'])
        self.classifier_pf2 = nn.Linear(num_ftrs, n['pf2'])
        self.classifier_pf1 = nn.Linear(num_ftrs, n['pf1'])
        self.classifier_leaf = nn.Linear(num_ftrs, n['leaf'])

    def forward(self, x, masks_dict=None):
        f = self.pooling(self.backbone(x)).flatten(1)
        f = self.dropout(f)
        return (self.classifier_pf4(f), self.classifier_pf3(f), self.classifier_pf2(f),
                self.classifier_pf1(f), self.classifier_leaf(f))


def node_relations():
    """Parent map and ancestor sets for all hierarchy nodes (incl. nodes without own label)."""
    parent = {}
    for path in config.HIERARCHY:
        for a, b in zip(path[:-1], path[1:]):
            parent[b] = a
    ancestors = {}
    for n in range(config.TOTAL_NODES):
        chain, cur = [], n
        while cur in parent:
            cur = parent[cur]
            chain.append(cur)
        ancestors[n] = set(chain)
    return parent, ancestors


def multilabel_targets():
    """
    For every label node g (a sample's deepest label) return
      target[g] : multi-hot over all nodes, 1 for g and its ancestors
      mask[g]   : 1 for nodes that enter the loss, 0 for descendants of g
                  (a sample labelled only to order may belong to any of its sub-classes,
                   so these nodes are unknown rather than negative)
    as tensors indexed by global node id.
    """
    _, anc = node_relations()
    N = config.TOTAL_NODES
    target = torch.zeros(N, N)
    mask = torch.ones(N, N)
    for g in range(N):
        target[g, g] = 1.0
        for a in anc[g]:
            target[g, a] = 1.0
        for n in range(N):
            if g in anc[n]:
                mask[g, n] = 0.0
    return target, mask


class FlatClassifier(nn.Module):
    """
    Flat multi-label comparison model: shared backbone + one sigmoid per hierarchy class.
    No hierarchy in the architecture or the loss; per-level predictions are read off by taking the
    class with the highest sigmoid score at each level, which can give paths that contradict the taxonomy.
    """

    def __init__(self, model, backbone_name, dataset=None, dropout_rate=None):
        super().__init__()
        num_ftrs = config.BACKBONE_CONFIGS[backbone_name]['num_ftrs']
        dropout_rate = config.DROPOUT_RATE_FC if dropout_rate is None else dropout_rate
        self.num_nodes = config.TOTAL_NODES
        self.backbone = model
        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(num_ftrs, self.num_nodes)

    def forward(self, x, masks_dict=None):
        f = self.pooling(self.backbone(x)).flatten(1)
        return self.classifier(self.dropout(f))
