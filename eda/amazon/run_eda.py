"""
Amazon Reviews EDA for Repulsion-Aware Sequential Recommendation.

분석 로직은 eda/common.py 와 동일하게 `run_eda` 한 경로만 사용한다
(다른 데이터셋과 결과·버그픽스 일치).

사용법:
  python3 eda/amazon/run_eda.py --domain Electronics
  python3 eda/amazon/run_eda.py --domain Movies_and_TV
  python3 eda/amazon/run_eda.py --domain all
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import run_eda


def load_amazon_jsonl(path, chunksize=1_000_000):
    """대용량 JSONL 청크 단위 로드. 필요한 컬럼만 추출.

    Amazon JSONL의 timestamp는 초·ms·μs·ns(Unix epoch)로 올 수 있다.
    ~1e18 근처 정수는 나노초인 경우가 많다(ns→ms는 //1_000_000).
    표본 연도 득표가 약하면 양수 timestamp median의 크기로 단위를 보완한다.
    이후 downstream은 항상 밀리초 정수로 통일한다.
    """
    chunks = []
    for i, chunk in enumerate(pd.read_json(path, lines=True, chunksize=chunksize)):
        chunk = chunk[['user_id', 'parent_asin', 'rating', 'timestamp']].rename(
            columns={'parent_asin': 'item_id'})
        chunk['rating'] = chunk['rating'].astype(float)
        chunk['timestamp'] = pd.to_numeric(chunk['timestamp'], errors='coerce')
        chunks.append(chunk)
        print(f'  ... {(i+1)*chunksize:,} lines read')
    df = pd.concat(chunks, ignore_index=True)
    n0 = len(df)
    df = df.dropna(subset=['timestamp'])
    df['timestamp'] = df['timestamp'].astype(np.int64)
    if n0 - len(df) > 0:
        print(f'  Warning: dropped {n0 - len(df):,} rows with non-numeric timestamp')

    ts = df['timestamp']
    YMIN, YMAX = 1990, 2040

    sample = ts.sample(n=min(500_000, len(ts)), random_state=42) if len(ts) > 500_000 else ts

    best_unit = 'ms'
    best_score = -1
    for unit in ('ms', 's', 'us', 'ns'):
        dt_s = pd.to_datetime(sample, unit=unit, errors='coerce')
        ok = dt_s.notna() & (dt_s.dt.year >= YMIN) & (dt_s.dt.year <= YMAX)
        score = int(ok.sum())
        if score > best_score:
            best_score = score
            best_unit = unit

    min_accept = max(10_000, len(sample) // 100)
    if best_score < min_accept and len(ts) > 0:
        nz = ts[ts > 0]
        if len(nz) > 0:
            med = float(nz.median())
            if med < 1e11:
                best_unit = 's'
            elif med < 1e14:
                best_unit = 'ms'
            elif med < 1e17:
                best_unit = 'us'
            else:
                best_unit = 'ns'
            print(
                f'  Timestamp: plausible-year vote weak (best={best_score:,} < {min_accept:,}); '
                f'median={med:.4g} → unit={best_unit}'
            )
        else:
            best_unit = 'ms'
            print('  Timestamp: no positive values; default unit=ms')

    if best_score >= min_accept:
        print(f'  Timestamp: unit={best_unit} (sample in-range years: {best_score:,} / {len(sample):,})')

    if best_unit == 's':
        ts_ms = ts * 1000
    elif best_unit == 'us':
        ts_ms = ts // 1000
    elif best_unit == 'ns':
        ts_ms = ts // 1_000_000
    else:
        ts_ms = ts

    df['timestamp'] = ts_ms
    dt = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
    ok = dt.notna() & (dt.dt.year >= YMIN) & (dt.dt.year <= YMAX)
    bad = ~ok
    if bad.any():
        print(f'  Warning: dropping {int(bad.sum()):,} rows (invalid ts or year outside {YMIN}–{YMAX})')
        df = df.loc[~bad].copy()
        dt = pd.to_datetime(df['timestamp'], unit='ms', errors='coerce')
    df['datetime'] = dt
    print(f'  Loaded {len(df):,} interactions')
    return df


def run_domain_eda(domain, data_dir, out_dir):
    path = os.path.join(data_dir, f'{domain}.jsonl')
    if not os.path.exists(path):
        print(f'[ERROR] File not found: {path}')
        return

    print(f'\n{"="*60}')
    print(f'  Amazon {domain} — EDA')
    print(f'{"="*60}')
    print('\nLoading data...')
    df = load_amazon_jsonl(path)
    if len(df) == 0:
        print('[ERROR] No rows after load/filter; skipping this domain.')
        return

    if len(df) < 10_000:
        print(
            '[WARN] 남은 상호작용이 매우 적습니다. '
            '타임스탬프 단위·연도 필터(1990–2040)를 확인하세요.'
        )

    # 출력: eda/amazon/<domain>/ (Electronics, Movies_and_TV)
    run_eda(df, domain, out_dir)


def main():
    parser = argparse.ArgumentParser(description='Amazon Reviews EDA')
    parser.add_argument('--domain', type=str, default='all',
                        choices=['Electronics', 'Movies_and_TV', 'all'])
    parser.add_argument('--data_dir', type=str, default='data/Amazon')
    parser.add_argument('--out_dir', type=str, default='eda/amazon')
    args = parser.parse_args()

    domains = ['Electronics', 'Movies_and_TV'] if args.domain == 'all' else [args.domain]
    for domain in domains:
        run_domain_eda(domain, args.data_dir, args.out_dir)

    print('\n\nDone!')


if __name__ == '__main__':
    main()
