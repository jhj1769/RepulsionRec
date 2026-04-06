"""
평가 스크립트 (원본과 동일).

참고: 이 환경에서는 체크포인트 디렉토리 권한 문제로 결과 저장이 막힐 수 있어,
원본처럼 checkpoints 쪽에 저장하지 못하면 CWD에 저장하도록 fallback을 포함한다.
"""

import os
import sys
import json
import errno

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import load_config, set_seed, parse_eval_args
from src.data_loader import load_processed_data, get_dataloaders
from src.model import DualChannelSASRec


@torch.no_grad()
def evaluate(model, loader, ks, device, full_ranking=True):
    model.eval()
    metrics = {}
    for k in ks:
        metrics[f'HR@{k}'] = 0.0
        metrics[f'NDCG@{k}'] = 0.0
    total = 0

    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        target = batch['target'].to(device).squeeze(1)
        neg_ch = batch['neg_channel'].to(device)
        histories = batch['history']
        B = input_ids.size(0)

        h = model(input_ids, neg_ch)
        last_h = h[:, -1, :]

        if full_ranking:
            scores = model.predict_all(last_h)
            scores[:, 0] = float('-inf')

            for i in range(B):
                tgt = target[i].item()
                mask_items = [it for it in histories[i] if it != tgt]
                if mask_items:
                    scores[i, mask_items] = float('-inf')

            target_scores = scores.gather(1, target.unsqueeze(1))
            ranks = (scores > target_scores).sum(dim=1) + 1
        else:
            ranks = _sample_rank(model, last_h, target, histories, 100)

        for k in ks:
            hit = (ranks <= k).float()
            ndcg = hit / torch.log2(ranks.float() + 1)
            metrics[f'HR@{k}'] += hit.sum().item()
            metrics[f'NDCG@{k}'] += ndcg.sum().item()
        total += B

    for key in metrics:
        metrics[key] /= total

    model.train()
    return metrics


def _sample_rank(model, last_h, target, histories, n_neg=100):
    B = last_h.size(0)
    device = last_h.device
    num_items = model.num_items
    ranks = torch.zeros(B, device=device)

    for i in range(B):
        hist = set(histories[i])
        tgt = target[i].item()
        negs = []
        while len(negs) < n_neg:
            j = torch.randint(1, num_items + 1, (1,)).item()
            if j not in hist:
                negs.append(j)
        candidates = [tgt] + negs
        cand_t = torch.LongTensor(candidates).to(device)
        cand_emb = model.pos_item_emb(cand_t)
        cand_scores = (last_h[i] * cand_emb).sum(dim=-1)
        rank = (cand_scores > cand_scores[0]).sum().item() + 1
        ranks[i] = rank

    return ranks


def format_metrics(metrics):
    parts = []
    for key in sorted(metrics.keys()):
        parts.append(f'{key}={metrics[key]:.4f}')
    return '  '.join(parts)


def load_model_from_checkpoint(ckpt_dir, device):
    cfg = load_config(os.path.join(ckpt_dir, 'config_resolved.yaml'))
    ckpt = torch.load(
        os.path.join(ckpt_dir, 'best_model.pt'),
        map_location=device,
        weights_only=True,
    )
    model = DualChannelSASRec(ckpt['num_items'], cfg).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model, cfg, ckpt


def main():
    args = parse_eval_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    results = {}

    for ckpt_dir in args.checkpoint:
        name = os.path.basename(ckpt_dir)
        print(f'\n{"="*60}')
        print(f'  Evaluating: {name}')
        print(f'{"="*60}')

        model, cfg, ckpt = load_model_from_checkpoint(ckpt_dir, device)
        rep_on = cfg['model']['repulsion']['enabled']
        print(f'  Repulsion: {"ON" if rep_on else "OFF (baseline)"}')
        print(f'  Best epoch: {ckpt["epoch"]}')
        print(f'  Val metrics: {format_metrics(ckpt["val_metrics"])}')

        set_seed(cfg['train']['seed'])
        cfg['train']['batch_size'] = args.batch_size
        user_seqs, meta = load_processed_data(cfg['data']['processed_dir'])
        _, _, test_loader = get_dataloaders(user_seqs, meta, cfg)

        ks = cfg['eval']['ks']
        full_ranking = cfg['eval']['full_ranking']
        test_metrics = evaluate(model, test_loader, ks, device, full_ranking)

        print(f'\n  Test Results:')
        for k, v in sorted(test_metrics.items()):
            print(f'    {k}: {v:.4f}')

        results[name] = test_metrics

    if len(results) >= 2:
        print(f'\n{"="*60}')
        print(f'  Comparison')
        print(f'{"="*60}')
        names = list(results.keys())
        header = f'{"Metric":<12}' + ''.join(f'{n:>16}' for n in names) + f'{"Δ (diff)":>12}'
        print(header)
        print('-' * len(header))
        base = results[names[0]]
        prop = results[names[1]]
        for k in sorted(base.keys()):
            vals = ''.join(f'{results[n][k]:>16.4f}' for n in names)
            diff = prop[k] - base[k]
            sign = '+' if diff > 0 else ''
            print(f'{k:<12}{vals}{sign}{diff:>11.4f}')

    out_path = os.path.normpath(os.path.join(args.checkpoint[0], '..', 'eval_results.json'))
    fallback_path = os.path.join(os.getcwd(), 'eval_results.json')
    try:
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'\nResults saved to {out_path}')
    except OSError as e:
        if e.errno != errno.EACCES:
            raise
        with open(fallback_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'\n[Warn] Cannot write to {out_path} (permission denied).')
        print(f'Results saved to {fallback_path}')


if __name__ == '__main__':
    main()

