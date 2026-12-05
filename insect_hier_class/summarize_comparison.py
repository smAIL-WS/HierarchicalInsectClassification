"""
Merge evaluate_variants.py outputs (one or more out_dirs) into the comparison tables of Section 4.3:
per-level and mean (L1-L5) MCC and macro-F1, path consistency, per-class recall and the rare-class
recall (mean recall of the ten classes with the fewest training images). Coverage and
accuracy-on-covered are printed as well (Table 2 metrics at T = 0.6).

Models are listed in the order in which they appear in the input directories.

Usage:
  python insect_hier_class/summarize_comparison.py data/comparison_eval/part0 data/comparison_eval/part1 ... \
      --out data/comparison_eval
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import config

LEVEL_METRICS = ['mcc_covered', 'macro_f1', 'coverage', 'accuracy_on_covered']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dirs', nargs='+', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    lv = pd.concat([pd.read_csv(d / 'level_summary_test.csv') for d in a.dirs])
    pc = pd.concat([pd.read_csv(d / 'per_class_test.csv') for d in a.dirs])
    order = list(dict.fromkeys(lv['model']))
    lv['model'] = pd.Categorical(lv['model'], order, ordered=True)
    lv = lv.sort_values(['model', 'threshold', 'level'])
    a.out.mkdir(parents=True, exist_ok=True)
    lv.to_csv(a.out / 'level_summary_all.csv', index=False)
    pc.to_csv(a.out / 'per_class_all.csv', index=False)
    pd.set_option('display.width', 250)

    for thr in sorted(lv['threshold'].unique()):
        sub = lv[lv['threshold'] == thr]
        print(f'\n===== T = {thr} =====')
        for metric in LEVEL_METRICS:
            t = sub.pivot(index='model', columns='level', values=metric)
            t['mean'] = t.mean(axis=1)
            print(f'\n-- {metric}'); print(t.round(4).to_string())
    cons = lv.groupby('model', observed=True)['path_consistency'].first()
    print('\n-- path consistency of the predicted paths'); print(cons.round(4).to_string())

    # Rare classes: fewest training images (node sample counts of the active run)
    counts = json.load(open(config.get_node_sample_counts_path()))
    lvl_key = {'L1': 'pf4', 'L2': 'pf3', 'L3': 'pf2', 'L4': 'pf1', 'L5': 'leaf'}
    pc['train_count'] = [counts.get(str(config.GLOBAL_INDEX_RANGES[lvl_key[l]][0] + c), 0)
                         for l, c in zip(pc['level'], pc['class_local'])]
    for thr in sorted(pc['threshold'].unique()):
        t = pc[pc['threshold'] == thr].pivot_table(index=['level', 'class_name', 'train_count'], columns='model',
                                                   values='recall', observed=True)
        t = t[[m for m in order if m in t.columns]].sort_values('train_count')
        t.to_csv(a.out / f'per_class_recall_T{thr}.csv')
        if thr == 0:
            print('\n-- per-class recall, T = 0, sorted by training count'); print(t.round(3).to_string())
            print('\n-- rare-class recall: mean recall of the 10 classes with the fewest training images')
            print(t.head(10).mean().round(4).to_string())


if __name__ == '__main__':
    main()
