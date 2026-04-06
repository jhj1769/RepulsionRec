import os
import yaml
import random
import shutil
import argparse
import logging
import numpy as np
import torch


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_logger(name, log_dir=None):
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, 'train.log'))
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


# ──────────────────────────────────────────────
# CLI — train.py 용
# ──────────────────────────────────────────────

def parse_train_args():
    p = argparse.ArgumentParser(description='Train DualChannelSASRec')
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--save_dir', type=str, default=None,
                   help='Override train.save_dir in config')
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--repulsion', type=str, default=None,
                   choices=['true', 'false'],
                   help='Enable/disable repulsion (for ablation)')
    return p.parse_args()


def apply_train_overrides(cfg, args):
    if args.seed is not None:
        cfg['train']['seed'] = args.seed
    if args.epochs is not None:
        cfg['train']['epochs'] = args.epochs
    if args.lr is not None:
        cfg['train']['lr'] = args.lr
    if args.batch_size is not None:
        cfg['train']['batch_size'] = args.batch_size
    if args.repulsion is not None:
        cfg['model']['repulsion']['enabled'] = (args.repulsion == 'true')
    if args.save_dir is not None:
        cfg['train']['save_dir'] = args.save_dir
    return cfg


# ──────────────────────────────────────────────
# CLI — evaluate.py 용
# ──────────────────────────────────────────────

def parse_eval_args():
    p = argparse.ArgumentParser(description='Evaluate saved model')
    p.add_argument('--checkpoint', type=str, nargs='+', required=True,
                   help='Checkpoint dir(s). 2개 넘기면 자동 비교.')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--batch_size', type=int, default=512)
    return p.parse_args()


# ──────────────────────────────────────────────
# 실험 저장
# ──────────────────────────────────────────────

def save_experiment(save_dir, cfg, config_path):
    """학습 시작 시 config를 실험 디렉토리에 복사."""
    os.makedirs(save_dir, exist_ok=True)
    shutil.copy2(config_path, os.path.join(save_dir, 'config.yaml'))
    with open(os.path.join(save_dir, 'config_resolved.yaml'), 'w') as f:
        yaml.dump(cfg, f, default_flow_style=False)


class EarlyStopping:
    def __init__(self, patience, metric='NDCG@10', mode='max'):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, score, epoch):
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        improved = (score > self.best_score) if self.mode == 'max' else (score < self.best_score)
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience
