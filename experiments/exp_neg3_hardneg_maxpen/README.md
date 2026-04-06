## exp_neg3_hardneg_maxpen

목표: 기존 `ml1m_baseline` / `ml1m_repulsion` 대비 성능 개선 폭을 키우기 위한 실험 세트.

- **데이터**: ML-1M
- **핵심 변경점**
  - **부정 정의 확장**: rating \(<= 3\) 을 부정 채널에 포함 (기존: \(<= 2\), rating==3 제외)
  - **학습 신호 강화**: 위치당 랜덤 부정 샘플 수(`num_neg_samples`)를 10으로 증가 (multi-negative BCE)
  - **Repulsion 강화**: `penalty_type=max` + \(\lambda\) 스윕

### 0) (선택) 현재 폴더 확인

이 실험은 원본 코드를 건드리지 않고, 아래 폴더만 사용합니다.

- `experiments/exp_neg3_hardneg_maxpen/src/` (수정된 학습/전처리 코드)
- `experiments/exp_neg3_hardneg_maxpen/configs/` (실험 설정)

### 1) Docker 이미지 빌드

레포 루트(`/home/hjjung/research`)에서 실행:

```bash
docker compose -f docker/docker-compose.yml build
```

### 2) 전처리 (neg<=3) — 한 번만

```bash
docker compose -f docker/docker-compose.yml run --rm \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/src:/research/src" \
  research python src/preprocess.py \
    --dataset ml-1m \
    --input data/ml-1m \
    --output_dir data/processed/ml-1m-neg3
```

### 3) 학습 — Baseline (repulsion off)

```bash
docker compose -f docker/docker-compose.yml run --rm \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/src:/research/src" \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/configs:/research/configs" \
  research python src/train.py \
    --config configs/ml1m_neg3_hardneg.yaml \
    --repulsion false \
    --save_dir checkpoints/exp_neg3_hardneg_maxpen/baseline_seed42
```

### 4) 학습 — Repulsion (max penalty) + lambda sweep

아래 3개를 순서대로 실행하세요.

#### (a) lambda=0.1
```bash
docker compose -f docker/docker-compose.yml run --rm \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/src:/research/src" \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/configs:/research/configs" \
  research python src/train.py \
    --config configs/ml1m_neg3_hardneg_repulsion_max_lam0.1.yaml \
    --repulsion true \
    --save_dir checkpoints/exp_neg3_hardneg_maxpen/repulsion_max_lam0.1_seed42
```

#### (b) lambda=0.2
```bash
docker compose -f docker/docker-compose.yml run --rm \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/src:/research/src" \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/configs:/research/configs" \
  research python src/train.py \
    --config configs/ml1m_neg3_hardneg_repulsion_max_lam0.2.yaml \
    --repulsion true \
    --save_dir checkpoints/exp_neg3_hardneg_maxpen/repulsion_max_lam0.2_seed42
```

#### (c) lambda=0.5
```bash
docker compose -f docker/docker-compose.yml run --rm \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/src:/research/src" \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/configs:/research/configs" \
  research python src/train.py \
    --config configs/ml1m_neg3_hardneg_repulsion_max_lam0.5.yaml \
    --repulsion true \
    --save_dir checkpoints/exp_neg3_hardneg_maxpen/repulsion_max_lam0.5_seed42
```

### 5) 평가/비교

#### Baseline vs Repulsion (각 lambda별)

```bash
docker compose -f docker/docker-compose.yml run --rm \
  -v "$(pwd)/experiments/exp_neg3_hardneg_maxpen/src:/research/src" \
  research python src/evaluate.py --device cuda \
    --checkpoint \
      checkpoints/exp_neg3_hardneg_maxpen/baseline_seed42 \
      checkpoints/exp_neg3_hardneg_maxpen/repulsion_max_lam0.1_seed42
```

lambda=0.2, 0.5도 동일하게 `--checkpoint` 2개 경로만 바꿔서 실행하면 됩니다.

### 6) 결과 해석 팁

- 개선 폭이 커지는지 보려면 **HR/NDCG@5**를 최우선으로 비교하세요.
- neg<=3 전처리는 **부정 채널 밀도 증가**로 repulsion 효과를 크게 만들 가능성이 큽니다.
- `lambda`는 과하면(예: 0.5) 성능이 꺾일 수 있어 스윕이 중요합니다.

