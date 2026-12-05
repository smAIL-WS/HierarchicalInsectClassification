"""
Model size and inference cost (Sections 3.3.4 and 4.3 of the paper): number of parameters,
floating-point operations and median CPU inference time.

FLOPs are counted with torch.utils.flop_counter for one 3x128x128 image (the final training
and test resolution). Latency is the median wall-clock time of a forward pass on the CPU,
batch size 1, on one and on four CPU threads, after warm-up.

Usage:
  python insect_hier_class/efficiency.py --model full=data/model_full.pth --model flat=data/model_flat.pth
"""
import argparse
import statistics
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

import config
import baselines  # noqa: F401  (needed to unpickle the comparison models)
import hierarchical_model  # noqa: F401


def latency_ms(net, x, threads, warmup=20, reps=100):
    torch.set_num_threads(threads)
    with torch.inference_mode():
        for _ in range(warmup):
            net(x)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            net(x)
            ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', action='append', required=True, help='name=path.pth')
    p.add_argument('--size', type=int, default=config.PROGRESSIVE_RESIZE_SCHEDULE['final'])
    p.add_argument('--out', default=str(config.DATA_DIR / 'comparison_eval' / 'efficiency.csv'))
    args = p.parse_args()
    rows = []
    x = torch.randn(1, 3, args.size, args.size)
    for spec in args.model:
        name, path = spec.split('=', 1)
        net = torch.load(path, map_location='cpu', weights_only=False).eval()
        n_params = sum(t.numel() for t in net.parameters())
        n_backbone = sum(t.numel() for t in net.backbone.parameters())
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            net(x)
        flops = fc.get_total_flops()
        rows.append(dict(model=name, params_M=n_params / 1e6, backbone_params_M=n_backbone / 1e6,
                         head_params_M=(n_params - n_backbone) / 1e6, GFLOPs=flops / 1e9,
                         cpu_ms_1thread=latency_ms(net, x, 1), cpu_ms_4threads=latency_ms(net, x, 4),
                         size_MB_fp32=n_params * 4 / 2 ** 20))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))
    print('CPU:', open('/proc/cpuinfo').read().split('model name')[1].split('\n')[0].strip(': '))


if __name__ == '__main__':
    main()
