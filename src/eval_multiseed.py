"""
다중 시드 체크포인트에 대해 Test 평가 후 mean ± std 집계.

사용법 (프로젝트 루트):
  python src/eval_multiseed.py --device cuda

디렉터리 규칙:
  checkpoints/ml1m_baseline_seed{seed}
  checkpoints/ml1m_repulsion_seed{seed}
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_processed_data, get_dataloaders
from src.evaluate import evaluate, load_model_from_checkpoint
from src.utils import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 2024])
    p.add_argument('--root', type=str, default='checkpoints')
    p.add_argument('--baseline_fmt', type=str, default='ml1m_baseline_seed{seed}')
    p.add_argument('--repulsion_fmt', type=str, default='ml1m_repulsion_seed{seed}')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--out', type=str, default='checkpoints/eval_multiseed.json')
    return p.parse_args()


def run_one(ckpt_dir, device, batch_size):
    model, cfg, ckpt = load_model_from_checkpoint(ckpt_dir, device)
    set_seed(cfg['train']['seed'])
    cfg['train']['batch_size'] = batch_size
    user_seqs, meta = load_processed_data(cfg['data']['processed_dir'])
    _, _, test_loader = get_dataloaders(user_seqs, meta, cfg)
    ks = cfg['eval']['ks']
    full_ranking = cfg['eval']['full_ranking']
    return evaluate(model, test_loader, ks, device, full_ranking)


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    per_seed = {}
    metric_keys = None

    for seed in args.seeds:
        bdir = os.path.join(args.root, args.baseline_fmt.format(seed=seed))
        rdir = os.path.join(args.root, args.repulsion_fmt.format(seed=seed))
        for d, label in [(bdir, 'baseline'), (rdir, 'repulsion')]:
            if not os.path.isfile(os.path.join(d, 'best_model.pt')):
                print(f'[skip] missing: {d}')
                per_seed[str(seed)] = None
                break
        else:
            print(f'\n=== seed={seed} ===')
            m_base = run_one(bdir, device, args.batch_size)
            m_rep = run_one(rdir, device, args.batch_size)
            metric_keys = sorted(m_base.keys())
            delta = {k: m_rep[k] - m_base[k] for k in metric_keys}
            per_seed[str(seed)] = {
                'baseline': m_base,
                'repulsion': m_rep,
                'delta': delta,
            }
            print(f'  baseline:  {m_base}')
            print(f'  repulsion: {m_rep}')
            print(f'  delta:     {delta}')

    valid = {k: v for k, v in per_seed.items() if v is not None}
    if not valid:
        print('No complete seed pairs found.')
        return

    keys = sorted(next(iter(valid.values()))['baseline'].keys())
    summary = {}
    for name in ['baseline', 'repulsion', 'delta']:
        summary[f'{name}_mean'] = {}
        summary[f'{name}_std'] = {}
        for k in keys:
            arr = np.array([valid[s][name][k] for s in valid])
            summary[f'{name}_mean'][k] = float(arr.mean())
            summary[f'{name}_std'][k] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

    print(f'\n{"="*60}')
    print(f'  Summary over {len(valid)} seeds (mean ± std)')
    print(f'{"="*60}')
    for k in keys:
        bm = summary['baseline_mean'][k]
        bs = summary['baseline_std'][k]
        rm = summary['repulsion_mean'][k]
        rs = summary['repulsion_std'][k]
        dm = summary['delta_mean'][k]
        ds = summary['delta_std'][k]
        print(f'  {k}:')
        print(f'    baseline  {bm:.4f} ± {bs:.4f}')
        print(f'    repulsion {rm:.4f} ± {rs:.4f}')
        print(f'    Δ         {dm:+.4f} ± {ds:.4f}')

    out = {'per_seed': per_seed, 'summary': summary, 'seeds': args.seeds}
    out_path = os.path.abspath(args.out)
    d = os.path.dirname(out_path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nSaved: {out_path}')


if __name__ == '__main__':
    main()
