import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepulsionMultiHeadAttention(nn.Module):
    """
    Repulsion-Aware Multi-Head Attention.

    Score(Q, K+, K-) = QK+^T / sqrt(d) - lambda * Penalty(Q, K-)

    penalty_type:
        mean  — 부정 아이템 전체의 평균 유사도를 페널티로 사용
        max   — 가장 유사한 부정 아이템(deal-breaker)의 유사도를 사용

    adaptive_lambda:
        True  → query 의존적으로 lambda를 동적 생성 (gate network)
        False → head별 학습 가능 스칼라 파라미터
    """

    def __init__(self, hidden_size, num_heads, repulsion_cfg):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)
        self.W_o = nn.Linear(hidden_size, hidden_size)

        self.repulsion_enabled = repulsion_cfg.get('enabled', True)
        if self.repulsion_enabled:
            self.W_k_neg = nn.Linear(hidden_size, hidden_size)
            self.penalty_type = repulsion_cfg.get('penalty_type', 'mean')
            self.adaptive_lambda = repulsion_cfg.get('adaptive_lambda', True)

            if self.adaptive_lambda:
                self.lambda_gate = nn.Sequential(
                    nn.Linear(self.head_dim, self.head_dim // 2),
                    nn.ReLU(),
                    nn.Linear(self.head_dim // 2, 1),
                )
            else:
                init_val = math.log(repulsion_cfg.get('lambda_init', 0.1) /
                                    (1.0 - repulsion_cfg.get('lambda_init', 0.1) + 1e-8))
                self.lambda_logit = nn.Parameter(
                    torch.full((num_heads,), init_val))

        self.attn_drop = nn.Dropout(0.0)
        self.scale = math.sqrt(self.head_dim)

    def _reshape(self, x, B):
        return x.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, neg_emb,
                causal_mask, pos_pad_mask, neg_pad_mask):
        """
        Args:
            query, key, value : [B, L, D]   (positive self-attention)
            neg_emb           : [B, L_neg, D]
            causal_mask       : [L, L]       (True = blocked)
            pos_pad_mask      : [B, L]       (True = valid token)
            neg_pad_mask      : [B, L_neg]   (True = valid token)
        Returns:
            output            : [B, L, D]
        """
        B, L, _ = query.shape

        Q = self._reshape(self.W_q(query), B)
        K = self._reshape(self.W_k(key), B)
        V = self._reshape(self.W_v(value), B)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if self.repulsion_enabled and neg_emb is not None:
            penalty = self._compute_penalty(Q, neg_emb, neg_pad_mask, B)
            scores = scores - penalty

        if causal_mask is not None:
            scores = scores.masked_fill(
                causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        key_mask = pos_pad_mask.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~key_mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = attn.masked_fill(torch.isnan(attn), 0.0)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, L, self.hidden_size)
        return self.W_o(out)

    def _compute_penalty(self, Q, neg_emb, neg_pad_mask, B):
        """Repulsion penalty 계산."""
        L_neg = neg_emb.shape[1]
        K_neg = self._reshape(self.W_k_neg(neg_emb), B)

        neg_scores = torch.matmul(Q, K_neg.transpose(-2, -1)) / self.scale

        mask = neg_pad_mask.unsqueeze(1).unsqueeze(2)

        if self.penalty_type == 'mean':
            neg_scores = neg_scores.masked_fill(~mask, 0.0)
            count = mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            raw_penalty = neg_scores.sum(dim=-1, keepdim=True) / count
        else:  # max
            neg_scores = neg_scores.masked_fill(~mask, float('-inf'))
            raw_penalty = neg_scores.max(dim=-1, keepdim=True)[0]
            has_neg = mask.any(dim=-1, keepdim=True)
            raw_penalty = raw_penalty.masked_fill(~has_neg, 0.0)

        raw_penalty = F.relu(raw_penalty)

        if self.adaptive_lambda:
            lam = torch.sigmoid(self.lambda_gate(Q).squeeze(-1)).unsqueeze(-1)
        else:
            lam = torch.sigmoid(self.lambda_logit).view(1, -1, 1, 1)

        return lam * raw_penalty


class PointWiseFFN(nn.Module):
    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class RepulsionTransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout, repulsion_cfg):
        super().__init__()
        self.attn = RepulsionMultiHeadAttention(
            hidden_size, num_heads, repulsion_cfg)
        self.ffn = PointWiseFFN(hidden_size, dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, neg_emb, causal_mask, pos_pad_mask, neg_pad_mask):
        h = self.attn(x, x, x, neg_emb, causal_mask, pos_pad_mask, neg_pad_mask)
        x = self.norm1(x + self.drop1(h))
        h = self.ffn(x)
        x = self.norm2(x + self.drop2(h))
        return x
