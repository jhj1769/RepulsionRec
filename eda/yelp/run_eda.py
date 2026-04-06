"""
Yelp Dataset EDA for Repulsion-Aware Sequential Recommendation.

사용법:
  python3 eda/yelp/run_eda.py
  python3 eda/yelp/run_eda.py --data_dir data/Yelp
"""

import os
import sys
import json
import tarfile
import argparse

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import run_eda


def load_yelp(data_dir, chunksize=500_000):
    """Yelp review 데이터 로드. tar 안의 review JSON을 직접 읽거나 추출된 파일 사용."""
    json_path = os.path.join(data_dir, 'yelp_academic_dataset_review.json')
    tar_path = os.path.join(data_dir, 'yelp_dataset.tar')

    # tar에서 추출 (아직 없으면)
    if not os.path.exists(json_path):
        if not os.path.exists(tar_path):
            raise FileNotFoundError(f'Neither {json_path} nor {tar_path} found')
        print('  Extracting review JSON from tar...')
        with tarfile.open(tar_path, 'r') as tar:
            tar.extract('yelp_academic_dataset_review.json', path=data_dir)
        print('  Extracted.')

    chunks = []
    for i, chunk in enumerate(pd.read_json(json_path, lines=True, chunksize=chunksize)):
        chunk = chunk[['user_id', 'business_id', 'stars', 'date']].rename(
            columns={'business_id': 'item_id', 'stars': 'rating'})
        chunk['rating'] = chunk['rating'].astype(float)
        chunk['datetime'] = pd.to_datetime(chunk['date'])
        chunk['timestamp'] = (chunk['datetime'].astype('int64') // 10**6).astype(int)  # ns → ms
        chunk.drop(columns='date', inplace=True)
        chunks.append(chunk)
        print(f'  ... {(i+1)*chunksize:,} lines read')

    df = pd.concat(chunks, ignore_index=True)
    print(f'  Loaded {len(df):,} interactions')
    return df


def main():
    parser = argparse.ArgumentParser(description='Yelp EDA')
    parser.add_argument('--data_dir', type=str, default='data/Yelp')
    parser.add_argument('--out_dir', type=str, default='eda/yelp')
    args = parser.parse_args()

    print('\nLoading Yelp data...')
    df = load_yelp(args.data_dir)
    run_eda(df, 'Yelp', args.out_dir)
    print('\n\nDone!')


if __name__ == '__main__':
    main()
