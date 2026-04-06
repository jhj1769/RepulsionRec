"""
MovieLens Dataset EDA for Repulsion-Aware Sequential Recommendation.

사용법:
  python3 eda/movielens/run_eda.py --version ml-1m
  python3 eda/movielens/run_eda.py --version ml-32m
  python3 eda/movielens/run_eda.py --version all
"""

import os
import sys
import argparse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import run_eda


def load_movielens_1m(data_dir):
    """ML-1M 로드 (::구분자, 헤더 없음)."""
    path = os.path.join(data_dir, 'ml-1m', 'ratings.dat')
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')

    print(f'  Reading {path}...')
    df = pd.read_csv(path, sep='::', header=None,
                     names=['user_id', 'item_id', 'rating', 'timestamp'],
                     engine='python')
    df['rating'] = df['rating'].astype(float)
    df['timestamp'] = df['timestamp'].astype(int) * 1000  # sec → ms
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    print(f'  Loaded {len(df):,} interactions')
    return df


def load_movielens_32m(data_dir, chunksize=2_000_000):
    """ML-32M 로드 (CSV, 청크 단위)."""
    path = os.path.join(data_dir, 'ml-32m', 'ratings.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'File not found: {path}')

    print(f'  Reading {path}...')
    chunks = []
    for i, chunk in enumerate(pd.read_csv(path, chunksize=chunksize)):
        chunk = chunk.rename(columns={'userId': 'user_id', 'movieId': 'item_id'})
        chunk['rating'] = chunk['rating'].astype(float)
        chunk['timestamp'] = chunk['timestamp'].astype(int) * 1000  # sec → ms
        chunk['datetime'] = pd.to_datetime(chunk['timestamp'], unit='ms')
        chunks.append(chunk)
        print(f'  ... {(i+1)*chunksize:,} lines read')

    df = pd.concat(chunks, ignore_index=True)
    print(f'  Loaded {len(df):,} interactions')
    return df


def main():
    parser = argparse.ArgumentParser(description='MovieLens EDA')
    parser.add_argument('--version', type=str, default='all',
                        choices=['ml-1m', 'ml-32m', 'all'])
    parser.add_argument('--data_dir', type=str, default='data/MovieLens')
    parser.add_argument('--out_dir', type=str, default='eda/movielens')
    args = parser.parse_args()

    versions = ['ml-1m', 'ml-32m'] if args.version == 'all' else [args.version]

    for ver in versions:
        print(f'\nLoading MovieLens {ver} data...')
        if ver == 'ml-1m':
            df = load_movielens_1m(args.data_dir)
        else:
            df = load_movielens_32m(args.data_dir)
        run_eda(df, f'MovieLens_{ver}', args.out_dir)
        del df

    print('\n\nDone!')


if __name__ == '__main__':
    main()
