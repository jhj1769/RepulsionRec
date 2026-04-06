"""
Common EDA analysis functions for Repulsion-Aware Sequential Recommendation.
Shared across Amazon, Yelp, MovieLens, and Goodreads datasets.

모든 데이터셋 로더는 아래 스키마의 DataFrame을 반환해야 함:
  - user_id: str or int
  - item_id: str or int
  - rating: float (1.0 ~ 5.0)
  - timestamp: int (milliseconds)
  - datetime: pd.Timestamp
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from collections import defaultdict, Counter

# ── 공통 스타일 설��� ─────────────────────────
sns.set_theme(style='whitegrid', font_scale=1.15)
plt.rcParams.update({
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'axes.formatter.useoffset': False,
    'axes.formatter.use_mathtext': False,
})


def _fmt_count(ax, axis='y'):
    """y축(또는 x축)을 ��기 쉬운 형식으로: 1,000,000 → 1.0M 등."""
    def _fmt(x, _):
        if x >= 1e6:
            return f'{x/1e6:.1f}M'
        elif x >= 1e3:
            return f'{x/1e3:.0f}K'
        else:
            return f'{x:.0f}'
    if axis == 'y':
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt))
    else:
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_fmt))


def _fmt_pct(ax, axis='y'):
    """축을 퍼센트(0‑100%)로 표시."""
    ax_obj = ax.yaxis if axis == 'y' else ax.xaxis
    ax_obj.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x*100:.0f}%'))


def _annotate_bars(ax, bars, total=None, fontsize=9):
    """막대 위에 값(count 또는 비율) 표기."""
    for bar in bars:
        h = bar.get_height()
        label = f'{h:,.0f}'
        if total:
            label += f'\n({h/total:.1%})'
        ax.text(bar.get_x() + bar.get_width() / 2, h,
                label, ha='center', va='bottom', fontsize=fontsize)


# ──────────────────────────────────────────────
# K-core 필터링
# ────���───────────────────────────────���─────────

def kcore_filter(df, k=5):
    """반복 K-core 필터링."""
    prev = -1
    while len(df) != prev:
        prev = len(df)
        uc = df['user_id'].value_counts()
        ic = df['item_id'].value_counts()
        df = df[
            df['user_id'].isin(uc[uc >= k].index) &
            df['item_id'].isin(ic[ic >= k].index)
        ]
    return df


# ──────────────────────────────────────────────
# 1. Global Level
# ───────���──────────────────────────────────────

def analyze_global(df, out_dir, domain):
    """긍정/부정/중립 피드백 비율 및 rating 분포."""
    print('\n[1] Global Level Analysis')

    total = len(df)
    rating_counts = df['rating'].value_counts().sort_index()

    pos = df[df['rating'] >= 4]
    neg = df[df['rating'] <= 2]
    neu = df[df['rating'] == 3]

    stats = {
        'total_interactions': total,
        'unique_users': df['user_id'].nunique(),
        'unique_items': df['item_id'].nunique(),
        'pos_count': len(pos),
        'neg_count': len(neg),
        'neu_count': len(neu),
        'pos_ratio': len(pos) / total,
        'neg_ratio': len(neg) / total,
        'neu_ratio': len(neu) / total,
        'pos_neg_ratio': len(pos) / max(len(neg), 1),
        'rating_distribution': {str(k): int(v) for k, v in rating_counts.items()},
        'mean_rating': float(df['rating'].mean()),
        'median_rating': float(df['rating'].median()),
    }

    print(f'  Total: {total:,}  Users: {stats["unique_users"]:,}  Items: {stats["unique_items"]:,}')
    print(f'  Positive(>=4): {len(pos):,} ({stats["pos_ratio"]:.1%})')
    print(f'  Negative(<=2): {len(neg):,} ({stats["neg_ratio"]:.1%})')
    print(f'  Neutral(=3):   {len(neu):,} ({stats["neu_ratio"]:.1%})')
    print(f'  Pos:Neg ratio = {stats["pos_neg_ratio"]:.1f}:1')

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    n_ratings = len(rating_counts)
    base_colors = {1.0: '#d32f2f', 2.0: '#e57373', 3.0: '#bdbdbd', 4.0: '#64b5f6', 5.0: '#1976d2'}
    colors = [base_colors.get(r, '#9e9e9e') for r in rating_counts.index]
    bars = axes[0].bar(rating_counts.index, rating_counts.values,
                       color=colors, edgecolor='white', linewidth=0.8)
    _annotate_bars(axes[0], bars, total=total)
    _fmt_count(axes[0])
    axes[0].set_xlabel('Rating')
    axes[0].set_ylabel('Number of Interactions')
    axes[0].set_title(f'{domain} — Rating Distribution')

    sizes = [len(pos), len(neu), len(neg)]
    labels = [
        f'Positive (>=4)\n{len(pos):,}',
        f'Neutral (=3)\n{len(neu):,}',
        f'Negative (<=2)\n{len(neg):,}',
    ]
    axes[1].pie(sizes, labels=labels, colors=['#1976d2', '#bdbdbd', '#d32f2f'],
                autopct='%1.1f%%', startangle=90, textprops={'fontsize': 10})
    axes[1].set_title(f'{domain} — Feedback Type Distribution')

    plt.savefig(os.path.join(out_dir, '1_global_rating_distribution.png'))
    plt.close()
    return stats


# ─────────────────────���────────────────────────
# 2. User Level
# ───────���──────────────────────────────────────

def analyze_user_level(df, out_dir, domain):
    """유��당 상호작용 수, ��퀀스 길이, 부정 피드백 분포."""
    print('\n[2] User Level Analysis')

    user_total = df.groupby('user_id').size()
    user_pos = df[df['rating'] >= 4].groupby('user_id').size()
    user_neg = df[df['rating'] <= 2].groupby('user_id').size()

    all_uids = df['user_id'].unique()
    neg_counts = user_neg.reindex(all_uids, fill_value=0)
    pos_counts = user_pos.reindex(all_uids, fill_value=0)
    total_counts = user_total.reindex(all_uids, fill_value=0)

    users_with_neg = set(user_neg.index)

    stats = {
        'total_users': len(all_uids),
        'seq_len_per_user_mean': float(total_counts.mean()),
        'seq_len_per_user_median': float(total_counts.median()),
        'seq_len_per_user_std': float(total_counts.std()),
        'seq_len_per_user_p90': float(total_counts.quantile(0.9)),
        'seq_len_per_user_p95': float(total_counts.quantile(0.95)),
        'seq_len_per_user_max': int(total_counts.max()),
        'users_with_neg': len(users_with_neg),
        'users_with_neg_ratio': len(users_with_neg) / len(all_uids),
        'neg_per_user_mean': float(neg_counts.mean()),
        'neg_per_user_median': float(neg_counts.median()),
        'neg_per_user_p90': float(neg_counts.quantile(0.9)),
        'neg_per_user_p95': float(neg_counts.quantile(0.95)),
        'neg_per_user_max': int(neg_counts.max()),
        'neg_per_user_mean_having': float(user_neg.mean()) if len(user_neg) > 0 else 0,
        'neg_per_user_median_having': float(user_neg.median()) if len(user_neg) > 0 else 0,
        'neg_per_user_p90_having': float(user_neg.quantile(0.9)) if len(user_neg) > 0 else 0,
    }

    print(f'  Seq length/user: mean={stats["seq_len_per_user_mean"]:.1f}  '
          f'median={stats["seq_len_per_user_median"]:.0f}  '
          f'P90={stats["seq_len_per_user_p90"]:.0f}  P95={stats["seq_len_per_user_p95"]:.0f}')
    print(f'  Users with neg: {len(users_with_neg):,} / {len(all_uids):,} '
          f'({stats["users_with_neg_ratio"]:.1%})')
    print(f'  Neg/user (all): mean={stats["neg_per_user_mean"]:.2f}  '
          f'median={stats["neg_per_user_median"]:.0f}')
    print(f'  Neg/user (having): mean={stats["neg_per_user_mean_having"]:.2f}  '
          f'median={stats["neg_per_user_median_having"]:.0f}  P90={stats["neg_per_user_p90_having"]:.0f}')

    # --- Plot 2A ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    clip_val = max(int(total_counts.quantile(0.95)), 1)
    ax.hist(total_counts.clip(upper=clip_val), bins=min(clip_val, 50),
            color='#5c6bc0', alpha=0.7, edgecolor='white')
    ax.axvline(total_counts.mean(), color='black', linestyle='--',
               label=f'Mean = {total_counts.mean():.1f}')
    ax.axvline(total_counts.median(), color='#d32f2f', linestyle='--',
               label=f'Median = {total_counts.median():.0f}')
    _fmt_count(ax)
    ax.set_xlabel('Total Interactions per User')
    ax.set_ylabel('Number of Users')
    ax.set_title(f'{domain} — User Sequence Length\n(all ratings combined)')
    ax.legend()

    ax = axes[1]
    len_bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, None)]
    len_labels = ['1', '2', '3-5', '6-10', '11-20', '21-50', '51-100', '100+']
    len_user_counts = []
    for lo, hi in len_bins:
        if hi is None:
            len_user_counts.append((total_counts >= lo).sum())
        else:
            len_user_counts.append(((total_counts >= lo) & (total_counts <= hi)).sum())
    bars = ax.bar(len_labels, len_user_counts, color='#5c6bc0', alpha=0.7, edgecolor='white')
    _annotate_bars(ax, bars, total=len(all_uids))
    _fmt_count(ax)
    ax.set_xlabel('Sequence Length (number of interactions)')
    ax.set_ylabel('Number of Users')
    ax.set_title(f'{domain} — User Distribution by Sequence Length')

    ax = axes[2]
    clip_neg = max(int(neg_counts.quantile(0.95)), 5)
    ax.hist(neg_counts.clip(upper=clip_neg), bins=range(0, clip_neg + 2),
            color='#d32f2f', alpha=0.7, edgecolor='white')
    ax.axvline(neg_counts.mean(), color='black', linestyle='--',
               label=f'Mean = {neg_counts.mean():.1f}')
    _fmt_count(ax)
    ax.set_xlabel('Number of Negative Feedbacks per User')
    ax.set_ylabel('Number of Users')
    ax.set_title(f'{domain} — Negative Feedback Count (All Users)')
    ax.legend()

    plt.suptitle(f'{domain} — User Level: Interaction & Sequence Statistics',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '2a_user_interaction_stats.png'))
    plt.close()

    # --- Plot 2B ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    if len(user_neg) > 0:
        clip_h = max(int(user_neg.quantile(0.95)), 5)
        ax.hist(user_neg.clip(upper=clip_h), bins=range(1, clip_h + 2),
                color='#e57373', alpha=0.7, edgecolor='white')
        ax.axvline(user_neg.mean(), color='black', linestyle='--',
                   label=f'Mean = {user_neg.mean():.1f}')
        ax.axvline(user_neg.median(), color='#1976d2', linestyle='--',
                   label=f'Median = {user_neg.median():.0f}')
        ax.legend()
    _fmt_count(ax)
    ax.set_xlabel('Number of Negative Feedbacks')
    ax.set_ylabel('Number of Users')
    ax.set_title(f'{domain} — Neg Count Distribution\n(Users Having >= 1 Neg Only)')

    ax = axes[1]
    neg_ratio_having = neg_counts[neg_counts > 0] / total_counts[neg_counts > 0].clip(lower=1)
    if len(neg_ratio_having) > 0:
        ax.hist(neg_ratio_having, bins=50, color='#ff7043', alpha=0.7, edgecolor='white')
        ax.axvline(neg_ratio_having.mean(), color='black', linestyle='--',
                   label=f'Mean = {neg_ratio_having.mean():.1%}')
    _fmt_pct(ax, 'x')
    _fmt_count(ax)
    ax.set_xlabel('Negative Ratio (neg / total interactions)')
    ax.set_ylabel('Number of Users')
    ax.set_title(f'{domain} — Per-User Negative Ratio\n(Users Having >= 1 Neg Only)')
    ax.legend()

    ax = axes[2]
    sample_n = min(5000, len(all_uids))
    sample_uids = np.random.choice(all_uids, sample_n, replace=False)
    pos_s = pos_counts.reindex(sample_uids, fill_value=0).values
    neg_s = neg_counts.reindex(sample_uids, fill_value=0).values
    ax.scatter(pos_s, neg_s, alpha=0.2, s=10, color='#5c6bc0')
    ax.set_xlabel('Positive Feedback Count')
    ax.set_ylabel('Negative Feedback Count')
    ax.set_title(f'{domain} — Positive vs Negative per User\n(n={sample_n:,} sampled)')
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    plt.suptitle(f'{domain} — User Level: Negative Feedback Distribution',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '2b_user_neg_distribution.png'))
    plt.close()

    return stats


# ──────────────────────────���───────────────────
# 3. Temporal Level
# ──────────────────────────────���───────────────

def analyze_temporal(df, out_dir, domain):
    """시퀀스 내 부정 피드백 발생 시점, 전후 행동 변화, 시간 감��� 근거."""
    print('\n[3] Temporal Level Analysis')

    df_sorted = df.sort_values(['user_id', 'timestamp'])
    df_sorted['seq_pos'] = df_sorted.groupby('user_id').cumcount()
    df_sorted['seq_len'] = df_sorted.groupby('user_id')['user_id'].transform('count')
    df_sorted['relative_pos'] = df_sorted['seq_pos'] / (df_sorted['seq_len'] - 1).clip(lower=1)

    stats = {}

    # ──── 3A. 발생 시점 (시퀀스 >= 10인 유저만) ────
    long_users = df_sorted.groupby('user_id').size()
    long_uids = long_users[long_users >= 10].index
    df_long = df_sorted[df_sorted['user_id'].isin(long_uids)]
    neg_long = df_long[df_long['rating'] <= 2]
    pos_long = df_long[df_long['rating'] >= 4]

    stats['long_seq_users'] = len(long_uids)
    if len(neg_long) > 0:
        stats['neg_relative_pos_mean'] = float(neg_long['relative_pos'].mean())
        stats['neg_relative_pos_median'] = float(neg_long['relative_pos'].median())
    if len(pos_long) > 0:
        stats['pos_relative_pos_mean'] = float(pos_long['relative_pos'].mean())

    bins_decile = np.linspace(0, 1, 11)
    neg_hist, _ = np.histogram(neg_long['relative_pos'], bins=bins_decile)
    all_hist, _ = np.histogram(df_long['relative_pos'], bins=bins_decile)
    neg_ratio_by_decile = neg_hist / np.maximum(all_hist, 1)
    stats['neg_ratio_by_decile'] = neg_ratio_by_decile.tolist()

    print(f'  Users with seq >= 10: {len(long_uids):,}')
    print(f'  Neg position mean: {stats.get("neg_relative_pos_mean", 0):.3f}  '
          f'(pos: {stats.get("pos_relative_pos_mean", 0):.3f})')

    # ──── 3B. 부정 직후 rating & 시간 간격 ────
    neg_users = df_sorted[df_sorted['rating'] <= 2]['user_id'].unique()
    sample_uids = np.random.choice(neg_users, min(15000, len(neg_users)), replace=False)
    sample_df = df_sorted[df_sorted['user_id'].isin(sample_uids)]

    after_gaps = []
    after_ratings = []
    gaps_by_nth = defaultdict(list)
    ratings_by_nth = defaultdict(list)

    for uid, group in sample_df.groupby('user_id'):
        group = group.sort_values('timestamp')
        ts = group['timestamp'].values
        ratings = group['rating'].values
        for i in range(len(ratings)):
            if ratings[i] <= 2:
                if i + 1 < len(ratings):
                    gap = (ts[i + 1] - ts[i]) / (1000 * 86400)
                    after_gaps.append(gap)
                    after_ratings.append(ratings[i + 1])
                for nth in range(1, 6):
                    if i + nth < len(ratings):
                        gaps_by_nth[nth].append((ts[i + nth] - ts[i]) / (1000 * 86400))
                        ratings_by_nth[nth].append(ratings[i + nth])

    after_gaps = np.array(after_gaps)
    after_ratings = np.array(after_ratings)

    if len(after_gaps) > 0:
        stats['gap_after_neg_median_days'] = float(np.median(after_gaps))
        stats['gap_after_neg_p75_days'] = float(np.percentile(after_gaps, 75))
        stats['gap_after_neg_p90_days'] = float(np.percentile(after_gaps, 90))
    if len(after_ratings) > 0:
        stats['next_rating_mean'] = float(after_ratings.mean())
        stats['next_is_pos_ratio'] = float((after_ratings >= 4).mean())
        stats['next_is_neg_ratio'] = float((after_ratings <= 2).mean())

    for nth in range(1, 6):
        if ratings_by_nth[nth]:
            stats[f'gap_{nth}th_median'] = float(np.median(gaps_by_nth[nth]))
            stats[f'rating_{nth}th_neg_ratio'] = float(np.mean(np.array(ratings_by_nth[nth]) <= 2))
            stats[f'rating_{nth}th_pos_ratio'] = float(np.mean(np.array(ratings_by_nth[nth]) >= 4))

    print(f'  Gap after neg (median): {stats.get("gap_after_neg_median_days", 0):.1f} days')
    print(f'  Next is positive: {stats.get("next_is_pos_ratio", 0):.1%}')
    print(f'  Next is negative: {stats.get("next_is_neg_ratio", 0):.1%}')

    # ──── 3C. 부정 전후 활동량 & rating 변화 ────
    window_ms = 30 * 24 * 3600 * 1000
    before_acts, after_acts = [], []
    before_rats, after_rats = [], []
    churn_30d = 0
    total_sampled = 0

    for uid, group in sample_df.groupby('user_id'):
        group = group.sort_values('timestamp')
        ts = group['timestamp'].values
        ratings = group['rating'].values
        neg_idx = np.where(ratings <= 2)[0]
        if len(neg_idx) == 0:
            continue
        first_neg_ts = ts[neg_idx[0]]
        total_sampled += 1
        b_mask = (ts < first_neg_ts) & (ts >= first_neg_ts - window_ms)
        a_mask = (ts > first_neg_ts) & (ts <= first_neg_ts + window_ms)
        before_acts.append(b_mask.sum())
        after_acts.append(a_mask.sum())
        if b_mask.sum() > 0:
            before_rats.append(ratings[b_mask].mean())
        if a_mask.sum() > 0:
            after_rats.append(ratings[a_mask].mean())
        else:
            churn_30d += 1

    stats['activity_before_30d_mean'] = float(np.mean(before_acts)) if before_acts else 0
    stats['activity_after_30d_mean'] = float(np.mean(after_acts)) if after_acts else 0
    stats['churn_30d_ratio'] = churn_30d / max(total_sampled, 1)
    stats['rating_before_mean'] = float(np.mean(before_rats)) if before_rats else 0
    stats['rating_after_mean'] = float(np.mean(after_rats)) if after_rats else 0

    print(f'  Activity (30d): before={stats["activity_before_30d_mean"]:.1f}  '
          f'after={stats["activity_after_30d_mean"]:.1f}')
    print(f'  30d churn rate: {stats["churn_30d_ratio"]:.1%}')
    print(f'  Avg rating: before={stats["rating_before_mean"]:.2f}  '
          f'after={stats["rating_after_mean"]:.2f}')

    # ──── 3D. 부정 보유 vs 미보유 유저 비교 ────
    user_agg = df.groupby('user_id').agg(
        total=('rating', 'count'),
        mean_rating=('rating', 'mean'),
        std_rating=('rating', 'std'),
        neg_count=('rating', lambda x: (x <= 2).sum()),
        span_days=('timestamp', lambda x: (x.max() - x.min()) / (1000 * 86400)),
    )
    user_agg['std_rating'] = user_agg['std_rating'].fillna(0)
    user_agg['has_neg'] = user_agg['neg_count'] > 0
    has = user_agg[user_agg['has_neg']]
    no = user_agg[~user_agg['has_neg']]

    stats['neg_user_avg_interactions'] = float(has['total'].mean())
    stats['noneg_user_avg_interactions'] = float(no['total'].mean())
    stats['neg_user_avg_rating'] = float(has['mean_rating'].mean())
    stats['noneg_user_avg_rating'] = float(no['mean_rating'].mean())
    stats['neg_user_avg_std'] = float(has['std_rating'].mean())
    stats['noneg_user_avg_std'] = float(no['std_rating'].mean())
    stats['neg_user_avg_span_days'] = float(has['span_days'].mean())
    stats['noneg_user_avg_span_days'] = float(no['span_days'].mean())

    print(f'  Neg users: avg interactions={stats["neg_user_avg_interactions"]:.1f}  '
          f'avg rating={stats["neg_user_avg_rating"]:.2f}  '
          f'rating std={stats["neg_user_avg_std"]:.2f}')
    print(f'  No-neg users: avg interactions={stats["noneg_user_avg_interactions"]:.1f}  '
          f'avg rating={stats["noneg_user_avg_rating"]:.2f}  '
          f'rating std={stats["noneg_user_avg_std"]:.2f}')

    # ═══════ PLOTS ═══════

    # --- Fig 3A ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.hist(neg_long['relative_pos'], bins=50, alpha=0.6, color='#d32f2f',
            label='Negative (<=2)', density=True)
    ax.hist(pos_long['relative_pos'], bins=50, alpha=0.4, color='#1976d2',
            label='Positive (>=4)', density=True)
    ax.set_xlabel('Relative Position in Sequence (0=start, 1=end)')
    ax.set_ylabel('Density')
    ax.set_title(f'{domain} — Feedback Position in Sequence\n(Users with >= 10 interactions only)')
    ax.legend()

    ax = axes[1]
    centers = (bins_decile[:-1] + bins_decile[1:]) / 2
    ax.bar(centers, neg_ratio_by_decile, width=0.08, color='#d32f2f', alpha=0.7, edgecolor='white')
    ax.axhline(neg_ratio_by_decile.mean(), color='black', linestyle='--',
               label=f'Overall = {neg_ratio_by_decile.mean():.1%}')
    _fmt_pct(ax)
    ax.set_xlabel('Relative Position in Sequence (Decile)')
    ax.set_ylabel('Negative Feedback Ratio')
    ax.set_title(f'{domain} — Neg Ratio by Sequence Position')
    ax.legend()

    ax = axes[2]
    len_groups = df_sorted.groupby('user_id').size()
    len_bins_edges = [5, 10, 20, 50, 100, 500]
    len_labels = ['5-9', '10-19', '20-49', '50-99', '100+']
    len_neg_ratios = []
    for i in range(len(len_bins_edges) - 1):
        mask = (len_groups >= len_bins_edges[i]) & (len_groups < len_bins_edges[i + 1])
        uids_in = len_groups[mask].index
        sub = df_sorted[df_sorted['user_id'].isin(uids_in)]
        len_neg_ratios.append((sub['rating'] <= 2).mean() if len(sub) > 0 else 0)
    ax.bar(len_labels, len_neg_ratios, color='#ff7043', alpha=0.7, edgecolor='white')
    for i, (lbl, v) in enumerate(zip(len_labels, len_neg_ratios)):
        ax.text(i, v, f'{v:.1%}', ha='center', va='bottom', fontsize=10)
    _fmt_pct(ax)
    ax.set_xlabel('User Sequence Length')
    ax.set_ylabel('Negative Feedback Ratio')
    ax.set_title(f'{domain} — Neg Ratio by Sequence Length')

    plt.suptitle(f'{domain} — Temporal: Where Does Negative Feedback Occur?',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '3a_position_analysis.png'))
    plt.close()

    # --- Fig 3B ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    if len(after_ratings) > 0:
        next_counts = pd.Series(after_ratings).value_counts().sort_index()
        color_map = {1:'#d32f2f', 2:'#e57373', 3:'#bdbdbd', 4:'#64b5f6', 5:'#1976d2'}
        colors_r = [color_map.get(int(r), '#9e9e9e') for r in next_counts.index]
        bars = ax.bar(next_counts.index, next_counts.values, color=colors_r, edgecolor='white')
        _annotate_bars(ax, bars, total=len(after_ratings))
        _fmt_count(ax)
    ax.set_xlabel('Rating of Next Interaction After Negative')
    ax.set_ylabel('Count')
    ax.set_title(f'{domain} — What Happens After Negative?\n(Rating of the very next interaction)')
    ax.set_xticks([1, 2, 3, 4, 5])

    ax = axes[1]
    if len(after_gaps) > 0:
        p95 = np.percentile(after_gaps, 95)
        gaps_clip = after_gaps[after_gaps <= p95]
        ax.hist(gaps_clip, bins=60, color='#ff7043', alpha=0.7, edgecolor='white')
        med = np.median(after_gaps)
        p75 = np.percentile(after_gaps, 75)
        ax.axvline(med, color='black', linestyle='--', label=f'Median = {med:.0f} days')
        ax.axvline(p75, color='#1976d2', linestyle=':', label=f'P75 = {p75:.0f} days')
        ax.legend()
        _fmt_count(ax)
    ax.set_xlabel('Days Until Next Interaction')
    ax.set_ylabel('Count')
    ax.set_title(f'{domain} — Time Gap After Negative Feedback')

    ax = axes[2]
    df_sorted['_year'] = df_sorted['datetime'].dt.year
    yearly = df_sorted.groupby('_year').agg(
        neg_ratio=('rating', lambda x: (x <= 2).mean()),
        pos_ratio=('rating', lambda x: (x >= 4).mean()),
        count=('rating', 'count'),
    )
    df_sorted.drop(columns='_year', inplace=True)
    yearly = yearly[yearly['count'] >= 100]
    if len(yearly) > 0:
        ax.plot(yearly.index, yearly['neg_ratio'], 'o-', color='#d32f2f',
                label='Negative ratio', markersize=4)
        ax.plot(yearly.index, yearly['pos_ratio'], 's-', color='#1976d2',
                label='Positive ratio', markersize=4)
        _fmt_pct(ax)
        ax.set_xlabel('Year')
        ax.set_ylabel('Ratio of Feedbacks')
        ax.set_title(f'{domain} — Yearly Feedback Ratio Trend')
        ax.legend()
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.suptitle(f'{domain} — Temporal: Immediate Impact of Negative Feedback',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '3b_post_neg_behavior.png'))
    plt.close()

    # --- Fig 3C ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    categories = ['Before Neg\n(30 days)', 'After Neg\n(30 days)']
    values = [stats['activity_before_30d_mean'], stats['activity_after_30d_mean']]
    bars = ax.bar(categories, values, color=['#1976d2', '#d32f2f'], alpha=0.7, edgecolor='white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.2f}', ha='center', va='bottom', fontsize=12)
    ax.set_ylabel('Avg Interactions (30-day window)')
    ax.set_title(f'{domain} — Activity Change\nAround First Negative Feedback')

    ax = axes[1]
    categories = ['Before Neg', 'After Neg']
    values = [stats['rating_before_mean'], stats['rating_after_mean']]
    bars = ax.bar(categories, values, color=['#1976d2', '#d32f2f'], alpha=0.7, edgecolor='white')
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.2f}', ha='center', va='bottom', fontsize=12)
    ax.set_ylabel('Mean Rating')
    ax.set_title(f'{domain} — Avg Rating Change\nAround First Negative Feedback')
    ax.set_ylim(0, 5)

    ax = axes[2]
    metrics_compare = {
        'Avg\nInteractions': (stats['neg_user_avg_interactions'], stats['noneg_user_avg_interactions']),
        'Avg\nRating': (stats['neg_user_avg_rating'], stats['noneg_user_avg_rating']),
        'Rating\nStd Dev': (stats['neg_user_avg_std'], stats['noneg_user_avg_std']),
    }
    x_pos = np.arange(len(metrics_compare))
    width = 0.35
    has_vals = [v[0] for v in metrics_compare.values()]
    no_vals = [v[1] for v in metrics_compare.values()]
    b1 = ax.bar(x_pos - width / 2, has_vals, width, label='Has Neg Feedback',
                color='#d32f2f', alpha=0.7, edgecolor='white')
    b2 = ax.bar(x_pos + width / 2, no_vals, width, label='No Neg Feedback',
                color='#1976d2', alpha=0.7, edgecolor='white')
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics_compare.keys())
    ax.set_title(f'{domain} — Users With vs Without\nNegative Feedback')
    ax.legend()

    plt.suptitle(f'{domain} — Temporal: Behavioral Impact & User Comparison',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '3c_activity_impact.png'))
    plt.close()

    # --- Fig 3D ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    nths = range(1, 6)
    medians = [np.median(gaps_by_nth[n]) for n in nths if gaps_by_nth[n]]
    bars = ax.bar(nths[:len(medians)], medians, color='#ff7043', alpha=0.7, edgecolor='white')
    for bar, val in zip(bars, medians):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f'{val:.0f}d', ha='center', va='bottom', fontsize=10)
    ax.set_xlabel('N-th Interaction After Negative')
    ax.set_ylabel('Median Time Gap (Days)')
    ax.set_title(f'{domain} — Time to N-th Interaction\nAfter Negative Feedback')
    ax.set_xticks(list(nths))

    ax = axes[1]
    neg_ratios_nth = [np.mean(np.array(ratings_by_nth[n]) <= 2) for n in nths if ratings_by_nth[n]]
    pos_ratios_nth = [np.mean(np.array(ratings_by_nth[n]) >= 4) for n in nths if ratings_by_nth[n]]
    ax.plot(nths[:len(neg_ratios_nth)], neg_ratios_nth, 'o-', color='#d32f2f',
            label='P(Negative)', linewidth=2, markersize=8)
    ax.plot(nths[:len(pos_ratios_nth)], pos_ratios_nth, 's-', color='#1976d2',
            label='P(Positive)', linewidth=2, markersize=8)
    for i, (nr, pr) in enumerate(zip(neg_ratios_nth, pos_ratios_nth)):
        ax.text(i + 1, nr + 0.02, f'{nr:.0%}', ha='center', fontsize=9, color='#d32f2f')
        ax.text(i + 1, pr - 0.04, f'{pr:.0%}', ha='center', fontsize=9, color='#1976d2')
    _fmt_pct(ax)
    ax.set_xlabel('N-th Interaction After Negative')
    ax.set_ylabel('Probability')
    ax.set_title(f'{domain} — How Quickly Does\nNegative Effect Decay?')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.set_xticks(list(nths))

    ax = axes[2]
    if len(after_gaps) > 0:
        for pct in [25, 50, 75, 90]:
            val = np.percentile(after_gaps, pct)
            ax.axvline(val, label=f'P{pct} = {val:.0f}d')
        gaps_for_hist = after_gaps[after_gaps <= np.percentile(after_gaps, 95)]
        ax.hist(gaps_for_hist, bins=60, color='#e0e0e0', alpha=0.7, edgecolor='white')
        ax.legend()
        _fmt_count(ax)
    ax.set_xlabel('Days After Negative Feedback')
    ax.set_ylabel('Count')
    ax.set_title(f'{domain} — Time Gap Percentiles\n(Guide for decay half-life)')

    plt.suptitle(f'{domain} — Temporal: Time Decay Design Evidence',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '3d_time_decay_design.png'))
    plt.close()

    return stats


# ───��──────────────────────────────────────────
# 4. Item Level
# ──────────────────────────────────────────────

def analyze_item_level(df, out_dir, domain):
    """아이템별 부정 피드백 집중도 분석."""
    print('\n[4] Item Level Analysis')

    item_stats = df.groupby('item_id').agg(
        total=('rating', 'count'),
        neg_count=('rating', lambda x: (x <= 2).sum()),
        pos_count=('rating', lambda x: (x >= 4).sum()),
        mean_rating=('rating', 'mean'),
    )
    item_stats['neg_ratio'] = item_stats['neg_count'] / item_stats['total']

    stats = {
        'items_with_neg': int((item_stats['neg_count'] > 0).sum()),
        'items_with_neg_ratio': float((item_stats['neg_count'] > 0).mean()),
        'item_neg_ratio_mean': float(item_stats['neg_ratio'].mean()),
        'item_neg_ratio_median': float(item_stats['neg_ratio'].median()),
        'items_neg_ratio_gt_30pct': int((item_stats['neg_ratio'] > 0.3).sum()),
        'items_neg_ratio_gt_50pct': int((item_stats['neg_ratio'] > 0.5).sum()),
    }

    print(f'  Items with any neg: {stats["items_with_neg"]:,} / {len(item_stats):,} '
          f'({stats["items_with_neg_ratio"]:.1%})')
    print(f'  Item neg ratio (mean): {stats["item_neg_ratio_mean"]:.2%}')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    neg_ratios_nz = item_stats[item_stats['neg_ratio'] > 0]['neg_ratio']
    if len(neg_ratios_nz) > 0:
        ax.hist(neg_ratios_nz, bins=50, color='#d32f2f', alpha=0.7, edgecolor='white')
        ax.axvline(neg_ratios_nz.mean(), color='black', linestyle='--',
                   label=f'Mean = {neg_ratios_nz.mean():.1%}')
        ax.legend()
    _fmt_pct(ax, 'x')
    _fmt_count(ax)
    ax.set_xlabel('Negative Feedback Ratio (neg reviews / total reviews)')
    ax.set_ylabel('Number of Items')
    ax.set_title(f'{domain} — Item-Level Negative Ratio\n(Items with >= 1 neg review)')

    ax = axes[1]
    sample = item_stats.sample(min(5000, len(item_stats)))
    ax.scatter(sample['total'], sample['neg_ratio'], alpha=0.15, s=8, color='#5c6bc0')
    _fmt_pct(ax)
    ax.set_xlabel('Total Reviews per Item (log scale)')
    ax.set_ylabel('Negative Feedback Ratio')
    ax.set_title(f'{domain} — Item Popularity vs Negative Ratio\n(more reviews = more stable ratio)')
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f'{x:.0f}' if x < 1000 else f'{x/1000:.0f}K'))

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '4_item_level_analysis.png'))
    plt.close()
    return stats


# ───────��──────────────────────────────────────
# 5. Neg Burst
# ──────────────────────────────────────────────

def analyze_neg_burst(df, out_dir, domain):
    """부정 피드백 연속 발생 패턴 및 전이 확률."""
    print('\n[5] Negative Feedback Burst Analysis')

    df_sorted = df.sort_values(['user_id', 'timestamp'])
    neg_users = df_sorted[df_sorted['rating'] <= 2]['user_id'].unique()
    sample_uids = np.random.choice(neg_users, min(20000, len(neg_users)), replace=False)
    sample_df = df_sorted[df_sorted['user_id'].isin(sample_uids)]

    consecutive_neg = []
    neg_then_pos, neg_then_neg, neg_then_neu = 0, 0, 0
    total_neg_with_next = 0

    for uid, group in sample_df.groupby('user_id'):
        ratings = group['rating'].values
        streak = 0
        for i, r in enumerate(ratings):
            if r <= 2:
                streak += 1
                if i + 1 < len(ratings):
                    total_neg_with_next += 1
                    nr = ratings[i + 1]
                    if nr <= 2:
                        neg_then_neg += 1
                    elif nr >= 4:
                        neg_then_pos += 1
                    else:
                        neg_then_neu += 1
            else:
                if streak > 0:
                    consecutive_neg.append(streak)
                streak = 0
        if streak > 0:
            consecutive_neg.append(streak)

    stats = {
        'avg_neg_streak': float(np.mean(consecutive_neg)) if consecutive_neg else 0,
        'max_neg_streak': int(np.max(consecutive_neg)) if consecutive_neg else 0,
        'median_neg_streak': float(np.median(consecutive_neg)) if consecutive_neg else 0,
        'streak_1_ratio': float(np.mean(np.array(consecutive_neg) == 1)) if consecutive_neg else 0,
        'neg_then_pos_ratio': neg_then_pos / max(total_neg_with_next, 1),
        'neg_then_neg_ratio': neg_then_neg / max(total_neg_with_next, 1),
        'neg_then_neu_ratio': neg_then_neu / max(total_neg_with_next, 1),
    }

    print(f'  Avg neg streak: {stats["avg_neg_streak"]:.2f}  '
          f'(single: {stats["streak_1_ratio"]:.1%})')
    print(f'  Transitions: neg->pos={stats["neg_then_pos_ratio"]:.1%}  '
          f'neg->neg={stats["neg_then_neg_ratio"]:.1%}  '
          f'neg->neu={stats["neg_then_neu_ratio"]:.1%}')

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    max_show = 1
    if consecutive_neg:
        streak_counter = Counter(consecutive_neg)
        max_show = min(max(consecutive_neg), 10)
        x = range(1, max_show + 1)
        y = [streak_counter.get(i, 0) for i in x]
        bars = ax.bar(x, y, color='#d32f2f', alpha=0.7, edgecolor='white')
        total_streaks = sum(streak_counter.values())
        for bar, val in zip(bars, y):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f'{val/total_streaks:.0%}', ha='center', va='bottom', fontsize=9)
        _fmt_count(ax)
    ax.set_xlabel('Consecutive Negative Feedback Length')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{domain} — Negative Streak Length\n(How often do negatives cluster?)')
    ax.set_xticks(range(1, max_show + 1))

    ax = axes[1]
    if total_neg_with_next > 0:
        labels = ['Neg -> Pos (>=4)', 'Neg -> Neg (<=2)', 'Neg -> Neu (=3)']
        values = [stats['neg_then_pos_ratio'], stats['neg_then_neg_ratio'],
                  stats['neg_then_neu_ratio']]
        colors = ['#1976d2', '#d32f2f', '#bdbdbd']
        bars = ax.bar(labels, values, color=colors, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{val:.1%}', ha='center', va='bottom', fontsize=12)
        _fmt_pct(ax)
    ax.set_ylabel('Transition Probability')
    ax.set_title(f'{domain} — What Follows a Negative Feedback?\n(Transition probabilities)')
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, '5_neg_burst_analysis.png'))
    plt.close()
    return stats


# ──────────────────────────────────────��───────
# 6. K-core Impact
# ──────────────────────────────────────────────

def analyze_kcore_impact(df, out_dir, domain):
    """K-core 필터링이 부정 피드백에 미치는 영향."""
    print('\n[6] K-core Filtering Impact Analysis')

    results = []
    for k in [3, 5, 10, 15, 20]:
        filtered = kcore_filter(df[['user_id', 'item_id', 'rating', 'timestamp']].copy(), k=k)
        total = len(filtered)
        if total == 0:
            continue
        neg_count = int((filtered['rating'] <= 2).sum())
        pos_count = int((filtered['rating'] >= 4).sum())
        n_users = filtered['user_id'].nunique()
        n_items = filtered['item_id'].nunique()
        user_neg = filtered[filtered['rating'] <= 2].groupby('user_id').size()
        users_with_neg = len(user_neg)

        results.append({
            'k': k,
            'users': n_users,
            'items': n_items,
            'interactions': total,
            'neg_count': neg_count,
            'neg_ratio': neg_count / total,
            'pos_neg_ratio': pos_count / max(neg_count, 1),
            'users_with_neg': users_with_neg,
            'users_with_neg_ratio': users_with_neg / max(n_users, 1),
            'neg_per_user_mean': float(user_neg.mean()) if len(user_neg) > 0 else 0,
        })
        print(f'  k={k:2d}: users={n_users:>8,}  items={n_items:>7,}  '
              f'interactions={total:>10,}  neg_ratio={neg_count/total:.1%}  '
              f'users_with_neg={users_with_neg/max(n_users,1):.1%}')

    if not results:
        return {}

    res_df = pd.DataFrame(results)

    # tight_layout + twinx() 조합이 일부 환경에서 축 위치/bbox를 깨뜨려 PNG가 세로로 과도하게 길어질 수 있음
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)

    # Users(~K) vs Interactions(~M) 스케일이 달라 한 축에 두면 Users 선이 바닥에 붙음 → 이중 y축
    ax = axes[0]
    c_int, c_user = '#ff7043', '#1976d2'
    (ln_i,) = ax.plot(
        res_df['k'], res_df['interactions'], 's-', color=c_int,
        label='Interactions', linewidth=2, markersize=6)
    ax.set_ylabel('Interactions', color=c_int)
    ax.tick_params(axis='y', labelcolor=c_int)
    _fmt_count(ax)

    ax2 = ax.twinx()
    (ln_u,) = ax2.plot(
        res_df['k'], res_df['users'], 'o-', color=c_user,
        label='Users', linewidth=2, markersize=6)
    ax2.set_ylabel('Users', color=c_user)
    ax2.tick_params(axis='y', labelcolor=c_user)
    _fmt_count(ax2)

    ax.set_xlabel('K-core Value')
    ax.set_title(f'{domain} — Data Size After K-core Filtering')
    ax.legend([ln_i, ln_u], ['Interactions', 'Users'], loc='center right')
    ax.set_xticks(res_df['k'].tolist())

    ax = axes[1]
    ax.plot(res_df['k'], res_df['neg_ratio'], 'o-', color='#d32f2f',
            linewidth=2, markersize=6)
    for _, row in res_df.iterrows():
        # 비율이 축 상단에 가깝면 위쪽 offset은 제목과 겹침 → 마커 아래에 표기
        ax.annotate(
            f'{row["neg_ratio"]:.1%}',
            xy=(row['k'], row['neg_ratio']),
            xytext=(0, -9), textcoords='offset points',
            ha='center', va='top', fontsize=9)
    _fmt_pct(ax)
    ax.set_xlabel('K-core Value')
    ax.set_ylabel('Negative Feedback Ratio')
    ax.set_title(f'{domain} — Neg Feedback Ratio vs K-core')
    ax.set_xticks(res_df['k'].tolist())
    ax.set_ylim(bottom=0)
    ax.margins(y=0.08)

    ax = axes[2]
    ax.plot(res_df['k'], res_df['users_with_neg_ratio'], 'o-', color='#ff7043',
            linewidth=2, markersize=6)
    for _, row in res_df.iterrows():
        ax.annotate(
            f'{row["users_with_neg_ratio"]:.0%}',
            xy=(row['k'], row['users_with_neg_ratio']),
            xytext=(0, -9), textcoords='offset points',
            ha='center', va='top', fontsize=9)
    _fmt_pct(ax)
    ax.set_xlabel('K-core Value')
    ax.set_ylabel('Users with >= 1 Negative Feedback')
    ax.set_title(
        f'{domain} — Neg User Coverage vs K-core\n'
        f'(share of users with ≥1 low rating; stricter K may lower this)')
    ax.set_xticks(res_df['k'].tolist())
    ax.set_ylim(0, 1.02)
    ax.margins(y=0.05)

    plt.savefig(os.path.join(out_dir, '6_kcore_impact.png'))
    plt.close()

    return {'kcore_results': results}


# ──────────────��───────────────────────────────
# Runner
# ──────────────────────────────────────────────

def run_eda(df, domain, out_dir):
    """공통 EDA 파이프라인 실행."""
    domain_out = os.path.join(out_dir, domain)
    os.makedirs(domain_out, exist_ok=True)

    print(f'\n{"="*60}')
    print(f'  {domain} — EDA')
    print(f'{"="*60}')

    np.random.seed(42)
    all_stats = {}

    all_stats['global'] = analyze_global(df, domain_out, domain)
    all_stats['user_level'] = analyze_user_level(df, domain_out, domain)
    all_stats['temporal'] = analyze_temporal(df, domain_out, domain)
    all_stats['item_level'] = analyze_item_level(df, domain_out, domain)
    all_stats['neg_burst'] = analyze_neg_burst(df, domain_out, domain)
    all_stats['kcore'] = analyze_kcore_impact(df, domain_out, domain)

    stats_path = os.path.join(domain_out, 'eda_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False, default=str)

    print(f'\n  All results saved to {domain_out}/')
    print(f'  Stats JSON: {stats_path}')
