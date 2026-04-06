import torch
import torch.nn as nn

from src.modules import RepulsionTransformerBlock


class DualChannelSASRec(nn.Module):
    def __init__(self, num_items, cfg):
        super().__init__()
        d = cfg['model']['hidden_size']
        n_heads = cfg['model']['num_heads']
        n_layers = cfg['model']['num_layers']
        dropout = cfg['model']['dropout']
        max_len = cfg['data']['max_len']
        share = cfg['model']['share_item_emb']
        rep_cfg = cfg['model']['repulsion']

        self.num_items = num_items
        self.max_len = max_len
        self.hidden_size = d

        self.pos_item_emb = nn.Embedding(num_items + 1, d, padding_idx=0)
        if share:
            self.neg_item_emb = self.pos_item_emb
        else:
            self.neg_item_emb = nn.Embedding(num_items + 1, d, padding_idx=0)

        self.position_emb = nn.Embedding(max_len, d)
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            RepulsionTransformerBlock(d, n_heads, dropout, rep_cfg)
            for _ in range(n_layers)
        ])

        self.final_norm = nn.LayerNorm(d)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, pos_seq, neg_seq):
        B, L = pos_seq.shape

        positions = torch.arange(L, device=pos_seq.device).unsqueeze(0)
        pos_emb = self.pos_item_emb(pos_seq) + self.position_emb(positions)
        pos_emb = self.emb_dropout(pos_emb)

        neg_emb = self.neg_item_emb(neg_seq) if neg_seq is not None else None

        causal_mask = torch.triu(
            torch.ones(L, L, device=pos_seq.device, dtype=torch.bool),
            diagonal=1
        )
        pos_pad_mask = pos_seq.ne(0)
        neg_pad_mask = neg_seq.ne(0) if neg_seq is not None else None

        h = pos_emb
        for block in self.blocks:
            h = block(h, neg_emb, causal_mask, pos_pad_mask, neg_pad_mask)

        return self.final_norm(h)

    def predict_all(self, h):
        return h @ self.pos_item_emb.weight.T

    def predict_target(self, h, items):
        emb = self.pos_item_emb(items)
        return (h * emb).sum(dim=-1)

