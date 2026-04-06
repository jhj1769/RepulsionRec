"""
학습 스크립트 (실험용 복제본).

변경점:
- multi-negative BCE 지원: target_neg가 [B, L, N]일 때 N개 부정에 대해 평균 BCE로 학습.
"""

import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    load_config, set_seed, get_logger,
    parse_train_args, apply_train_overrides,
    save_experiment, EarlyStopping,
)
from src.data_loader import load_processed_data, get_dataloaders
from src.model import DualChannelSASRec
from src.evaluate import evaluate, format_metrics


def compute_loss(model, batch, device, loss_type='bce'):
    input_ids = batch['input_ids'].to(device)            # [B, L]
    target_pos = batch['target_pos'].to(device)          # [B, L]
    target_neg = batch['target_neg'].to(device)          # [B, L] or [B, L, N]
    neg_ch = batch['neg_channel'].to(device)             # [B, L_neg]

    h = model(input_ids, neg_ch)                         # [B, L, D]
    pos_emb = model.pos_item_emb(target_pos)             # [B, L, D]
    pos_logits = (h * pos_emb).sum(dim=-1)               # [B, L]

    mask = (input_ids != 0).float()                      # [B, L]

    if loss_type == 'bce':
        pos_loss = F.binary_cross_entropy_with_logits(
            pos_logits, torch.ones_like(pos_logits), reduction='none'
        )                                                # [B, L]

        if target_neg.dim() == 2:
            neg_emb = model.pos_item_emb(target_neg)     # [B, L, D]
            neg_logits = (h * neg_emb).sum(dim=-1)       # [B, L]
            neg_loss = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits), reduction='none'
            )                                            # [B, L]
            loss = ((pos_loss + neg_loss) * mask).sum() / mask.sum()
        else:
            # multi-negative: [B, L, N]
            neg_emb = model.pos_item_emb(target_neg)     # [B, L, N, D]
            neg_logits = (h.unsqueeze(2) * neg_emb).sum(dim=-1)  # [B, L, N]
            neg_loss = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits), reduction='none'
            ).mean(dim=-1)                               # [B, L] (N 평균)
            loss = ((pos_loss + neg_loss) * mask).sum() / mask.sum()
    else:
        # bpr는 단일 negative만 지원 (실험에서는 bce 사용 권장)
        if target_neg.dim() != 2:
            target_neg = target_neg[:, :, 0]
        neg_emb = model.pos_item_emb(target_neg)
        neg_logits = (h * neg_emb).sum(dim=-1)
        loss = -torch.log(torch.sigmoid(pos_logits - neg_logits) + 1e-8)
        loss = (loss * mask).sum() / mask.sum()

    return loss


def train_one_epoch(model, loader, optimizer, device, loss_type, logger, log_interval):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for step, batch in enumerate(loader):
        loss = compute_loss(model, batch, device, loss_type)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if (step + 1) % log_interval == 0:
            logger.info(f'  step {step+1}/{len(loader)}  loss={loss.item():.4f}')

    return total_loss / max(n_batches, 1)


def main():
    args = parse_train_args()
    cfg = load_config(args.config)
    cfg = apply_train_overrides(cfg, args)

    set_seed(cfg['train']['seed'])
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    save_dir = cfg['train']['save_dir']
    save_experiment(save_dir, cfg, args.config)
    logger = get_logger('train', save_dir)

    rep_on = cfg['model']['repulsion']['enabled']
    logger.info(f'Repulsion: {"ON" if rep_on else "OFF (baseline)"}')
    logger.info(f'Device: {device}  Save: {save_dir}')

    user_seqs, meta = load_processed_data(cfg['data']['processed_dir'])
    logger.info(f"Users: {len(user_seqs):,}  Items: {meta['num_items']:,}")

    train_loader, valid_loader, _ = get_dataloaders(user_seqs, meta, cfg)
    logger.info(f'Train batches/epoch: {len(train_loader)}')
    logger.info(f'num_neg_samples: {cfg["train"].get("num_neg_samples", 1)}')

    model = DualChannelSASRec(meta['num_items'], cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f'Params: {n_params:,}')

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'],
    )

    ks = cfg['eval']['ks']
    full_ranking = cfg['eval']['full_ranking']
    stopper = EarlyStopping(cfg['train']['patience'])
    best_path = os.path.join(save_dir, 'best_model.pt')

    for epoch in range(1, cfg['train']['epochs'] + 1):
        t0 = time.time()
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            cfg['train']['loss_type'], logger, cfg['train']['log_interval'])
        elapsed = time.time() - t0

        val_metrics = evaluate(model, valid_loader, ks, device, full_ranking)
        logger.info(
            f'Epoch {epoch:3d} | loss={avg_loss:.4f} | '
            f'{format_metrics(val_metrics)} | {elapsed:.1f}s')

        score = val_metrics['NDCG@10']
        if stopper(score, epoch):
            logger.info(f'Early stopping at epoch {epoch} '
                        f'(best epoch {stopper.best_epoch}, '
                        f'best {stopper.metric}={stopper.best_score:.4f})')
            break

        if stopper.counter == 0:
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_metrics': val_metrics,
                'num_items': meta['num_items'],
            }, best_path)

    logger.info(f'Training done. Best model saved at {best_path}')
    logger.info(f'  best epoch={stopper.best_epoch}  '
                f'best {stopper.metric}={stopper.best_score:.4f}')


if __name__ == '__main__':
    main()

