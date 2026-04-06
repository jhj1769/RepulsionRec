"""
Goodreads Dataset EDA for Repulsion-Aware Sequential Recommendation.

사용법:
  python3 eda/goodreads/run_eda.py
  python3 eda/goodreads/run_eda.py --data_dir data/Goodreads
"""

import os
import sys
import gzip
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import run_eda


def _finalize_goodreads_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """date_added 파싱; pandas ns 범위 밖(예: 1092년)은 errors='coerce' 후 제거."""
    chunk = chunk.copy()
    chunk['datetime'] = pd.to_datetime(
        chunk['date_added'], format='mixed', utc=True, errors='coerce')
    n_bad = int(chunk['datetime'].isna().sum())
    if n_bad:
        print(f'  Warning: dropping {n_bad:,} rows with invalid/out-of-range date_added')
    chunk = chunk.dropna(subset=['datetime'])
    chunk['timestamp'] = (chunk['datetime'].astype('int64') // 10**6).astype(np.int64)
    chunk.drop(columns='date_added', inplace=True)
    return chunk


def load_goodreads(data_dir, chunksize=1_000_000):
    """Goodreads reviews 로드 (gzipped JSONL). rating=0(미평가)은 제외."""
    path = os.path.join(data_dir, 'goodreads_reviews_dedup.json.gz')
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')

    print(f'  Reading {path}...')
    records = []
    chunks = []
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            rating = int(obj['rating'])
            if rating == 0:
                continue
            records.append({
                'user_id': obj['user_id'],
                'item_id': obj['book_id'],
                'rating': float(rating),
                'date_added': obj['date_added'],
            })
            if len(records) >= chunksize:
                chunk = _finalize_goodreads_chunk(pd.DataFrame(records))
                records = []
                if len(chunk) > 0:
                    chunks.append(chunk)
                print(f'  ... {i+1:,} lines scanned')

    if records:
        chunk = _finalize_goodreads_chunk(pd.DataFrame(records))
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        raise ValueError('No valid Goodreads rows after date parsing (all date_added invalid?)')
    df = pd.concat(chunks, ignore_index=True)
    print(f'  Loaded {len(df):,} interactions (excluded rating=0)')
    return df


def main():
    parser = argparse.ArgumentParser(description='Goodreads EDA')
    parser.add_argument('--data_dir', type=str, default='data/Goodreads')
    parser.add_argument('--out_dir', type=str, default='eda/goodreads')
    args = parser.parse_args()

    print('\nLoading Goodreads data...')
    df = load_goodreads(args.data_dir)
    run_eda(df, 'Goodreads', args.out_dir)
    print('\n\nDone!')


if __name__ == '__main__':
    main()
