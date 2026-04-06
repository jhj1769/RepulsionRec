import os
import json
import random

import torch
from torch.utils.data import Dataset, DataLoader


def load_processed_data(processed_dir):
    with open(f'{processed_dir}/user_seqs.json') as f:
        raw = json.load(f)
    user_seqs = {int(k): v for k, v in raw.items()}

    with open(f'{processed_dir}/meta.json') as f:
        meta = json.load(f)

    return user_seqs, meta


class TrainDataset(Dataset):
    """
    Leave-one-out 학습 데이터셋.
    각 유저의 긍정 시퀀스에서 마지막 2개(val, test target)를 제외하고,
    매 위치 t에서 다음 아이템을 예측하는 방식.

    변경점(실험용):
    - 위치당 부정 샘플을 여러 개(num_neg_samples) 뽑아 multi-negative BCE로 학습 가능하게 한다.
    """

    def __init__(self, user_seqs, num_items, max_len, neg_max_len, num_neg_samples):
        self.users = list(user_seqs.keys())
        self.user_seqs = user_seqs
        self.num_items = num_items
        self.max_len = max_len
        self.neg_max_len = neg_max_len
        self.num_neg_samples = num_neg_samples

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        uid = self.users[idx]
        seq = self.user_seqs[uid]
        pos_items = seq['pos_items']
        neg_items = seq['neg_items']

        all_items = set(pos_items) | set(neg_items)

        input_ids = pos_items[:-2]
        target_pos = pos_items[1:-1]

        input_ids = input_ids[-self.max_len:]
        target_pos = target_pos[-self.max_len:]

        neg_samples = []
        for _ in range(len(input_ids)):
            per_pos = []
            while len(per_pos) < self.num_neg_samples:
                j = random.randint(1, self.num_items)
                if j in all_items:
                    continue
                per_pos.append(j)
            neg_samples.append(per_pos)

        pad = self.max_len - len(input_ids)
        input_ids = [0] * pad + input_ids
        target_pos = [0] * pad + target_pos
        if pad > 0:
            neg_samples = [[0] * self.num_neg_samples] * pad + neg_samples

        neg_ch = neg_items[-self.neg_max_len:]
        neg_pad = self.neg_max_len - len(neg_ch)
        neg_ch = [0] * neg_pad + neg_ch

        return {
            'input_ids': torch.LongTensor(input_ids),
            'target_pos': torch.LongTensor(target_pos),
            'target_neg': torch.LongTensor(neg_samples),  # [L, N]
            'neg_channel': torch.LongTensor(neg_ch),
        }


class EvalDataset(Dataset):
    """
    Validation/Test 데이터셋.
    마지막 위치에서의 예측만 평가.
    """

    def __init__(self, user_seqs, num_items, max_len, neg_max_len, mode='valid'):
        self.users = list(user_seqs.keys())
        self.user_seqs = user_seqs
        self.num_items = num_items
        self.max_len = max_len
        self.neg_max_len = neg_max_len
        self.mode = mode

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        uid = self.users[idx]
        seq = self.user_seqs[uid]
        pos_items = seq['pos_items']
        neg_items = seq['neg_items']

        if self.mode == 'valid':
            input_ids = pos_items[:-2]
            target = pos_items[-2]
        else:
            input_ids = pos_items[:-1]
            target = pos_items[-1]

        history = set(pos_items) | set(neg_items)

        input_ids = input_ids[-self.max_len:]
        pad = self.max_len - len(input_ids)
        input_ids = [0] * pad + input_ids

        neg_ch = neg_items[-self.neg_max_len:]
        neg_pad = self.neg_max_len - len(neg_ch)
        neg_ch = [0] * neg_pad + neg_ch

        return {
            'input_ids': torch.LongTensor(input_ids),
            'target': torch.LongTensor([target]),
            'neg_channel': torch.LongTensor(neg_ch),
            'history': list(history),
        }


def eval_collate_fn(batch):
    """history는 가변 길이이므로 리스트로 유지."""
    collated = {
        'input_ids': torch.stack([b['input_ids'] for b in batch]),
        'target': torch.stack([b['target'] for b in batch]),
        'neg_channel': torch.stack([b['neg_channel'] for b in batch]),
        'history': [b['history'] for b in batch],
    }
    return collated


def get_dataloaders(user_seqs, meta, cfg):
    num_items = meta['num_items']
    max_len = cfg['data']['max_len']
    neg_max_len = cfg['data']['neg_max_len']
    bs = cfg['train']['batch_size']
    num_neg_samples = int(cfg['train'].get('num_neg_samples', 1))

    train_ds = TrainDataset(
        user_seqs, num_items, max_len, neg_max_len, num_neg_samples=num_neg_samples
    )
    valid_ds = EvalDataset(user_seqs, num_items, max_len, neg_max_len, mode='valid')
    test_ds = EvalDataset(user_seqs, num_items, max_len, neg_max_len, mode='test')

    num_workers = int(os.environ.get('DATALOADER_WORKERS', '0'))
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=bs * 2, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=eval_collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs * 2, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=eval_collate_fn
    )

    return train_loader, valid_loader, test_loader

