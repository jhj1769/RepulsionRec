"""
전처리 스크립트.

사용법:
  # ML-1M
  python src/preprocess.py --dataset ml-1m --input data/ml-1m --output_dir data/processed/ml-1m

  # Amazon JSONL
  python src/preprocess.py --dataset amazon --input data/Movies_and_TV.jsonl --output_dir data/processed/amazon_movies
"""

import os
import json
import argparse
from collections import defaultdict

import pandas as pd
import numpy as np


# ──────────────────────────────────────────────
# 1. 데이터 로드
# ──────────────────────────────────────────────

def load_ml1m(path):
    df = pd.read_csv(
        os.path.join(path, 'ratings.dat'),
        sep='::', header=None, engine='python',
        names=['user_id', 'item_id', 'rating', 'timestamp'],
    )
    print(f"  Raw interactions: {len(df):,}")
    return df


def load_amazon_jsonl(path):
    df = pd.read_json(path, lines=True)
    df = df[['user_id', 'parent_asin', 'rating', 'timestamp']]
    df.columns = ['user_id', 'item_id', 'rating', 'timestamp']
    df['timestamp'] = pd.to_datetime(df['timestamp']).astype('int64') // 10**9
    print(f"  Raw interactions: {len(df):,}")
    return df


# ──────────────────────────────────────────────
# 2. 필터링 & 인코딩
# ──────────────────────────────────────────────

def filter_kcore(df, k=5):
    prev_len = -1
    while len(df) != prev_len:
        prev_len = len(df)
        user_cnt = df['user_id'].value_counts()
        item_cnt = df['item_id'].value_counts()
        df = df[
            df['user_id'].isin(user_cnt[user_cnt >= k].index) &
            df['item_id'].isin(item_cnt[item_cnt >= k].index)
        ]
    print(f"  After {k}-core filtering: {len(df):,}")
    return df


def encode_ids(df):
    user2id = {u: i + 1 for i, u in enumerate(sorted(df['user_id'].unique()))}
    item2id = {it: i + 1 for i, it in enumerate(sorted(df['item_id'].unique()))}
    df = df.copy()
    df['user_id'] = df['user_id'].map(user2id)
    df['item_id'] = df['item_id'].map(item2id)
    return df, user2id, item2id


# ──────────────────────────────────────────────
# 3. 시퀀스 생성
# ──────────────────────────────────────────────

def build_sequences(df, pos_threshold=4.0, neg_threshold=2.0, min_pos=3):
    df = df.sort_values(['user_id', 'timestamp'])
    seqs = defaultdict(lambda: {'pos_items': [], 'pos_ts': [],
                                 'neg_items': [], 'neg_ts': []})
    for row in df.itertuples(index=False):
        u = int(row.user_id)
        it = int(row.item_id)
        ts = int(row.timestamp)
        if row.rating >= pos_threshold:
            seqs[u]['pos_items'].append(it)
            seqs[u]['pos_ts'].append(ts)
        elif row.rating <= neg_threshold:
            seqs[u]['neg_items'].append(it)
            seqs[u]['neg_ts'].append(ts)

    valid = {u: s for u, s in seqs.items() if len(s['pos_items']) >= min_pos}
    print(f"  Valid users (pos>={min_pos}): {len(valid):,}")
    return valid


# ──────────────────────────────────────────────
# 4. 통계 출력 & 저장
# ──────────────────────────────────────────────

def print_stats(user_seqs, num_users, num_items):
    pos_lens = [len(s['pos_items']) for s in user_seqs.values()]
    neg_lens = [len(s['neg_items']) for s in user_seqs.values()]
    neg_nonzero = [n for n in neg_lens if n > 0]

    print(f"\n{'='*50}")
    print(f"  Users(전체): {num_users:,}  Users(유효): {len(user_seqs):,}  Items: {num_items:,}")
    print(f"  Pos seq — mean: {np.mean(pos_lens):.1f}  median: {np.median(pos_lens):.0f}")
    print(f"  Neg 보유 유저: {len(neg_nonzero):,} / {len(user_seqs):,} "
          f"({len(neg_nonzero)/len(user_seqs)*100:.1f}%)")
    if neg_nonzero:
        print(f"  Neg seq (>0) — mean: {np.mean(neg_nonzero):.1f}  "
              f"median: {np.median(neg_nonzero):.0f}  "
              f"P90: {np.percentile(neg_nonzero, 90):.0f}")
    print(f"{'='*50}\n")


def save(user_seqs, user2id, item2id, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, 'user_seqs.json'), 'w') as f:
        json.dump({str(k): v for k, v in user_seqs.items()}, f)

    meta = {
        'num_users': len(user2id),
        'num_items': len(item2id),
    }
    with open(os.path.join(output_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Saved to {output_dir}/")


# ──────────────────────────────────────────────
# 5. main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['ml-1m', 'amazon'])
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--min_count', type=int, default=5)
    args = parser.parse_args()

    print(f"[Preprocess] dataset={args.dataset}  input={args.input}")

    if args.dataset == 'ml-1m':
        df = load_ml1m(args.input)
    else:
        df = load_amazon_jsonl(args.input)

    df = filter_kcore(df, k=args.min_count)
    df, user2id, item2id = encode_ids(df)
    user_seqs = build_sequences(df)
    print_stats(user_seqs, len(user2id), len(item2id))
    save(user_seqs, user2id, item2id, args.output_dir)


if __name__ == '__main__':
    main()
