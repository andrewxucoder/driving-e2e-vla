"""Latent-reasoning backbone.

A small Transformer encoder with a set of learnable *latent reasoning tokens*
prepended to the context sequence. Reasoning happens in continuous space: the
latent tokens attend over the context and absorb the multi-hop integration; the
action heads read out from them. Optional ``reasoning_steps`` re-runs the block
(recurrent-depth) to scale test-time compute without decoding any text.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from driving_e2e_vla.config import VLAConfig


class LatentReasoningBackbone(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.latent = nn.Parameter(torch.randn(cfg.num_latent_tokens, d) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.nhead,
            dim_feedforward=4 * d,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.num_layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, tokens: Tensor, key_padding_mask: Tensor) -> Tensor:
        """tokens [B, T, d], mask [B, T] -> reasoning summary [B, d]."""
        b = tokens.shape[0]
        latent = self.latent.unsqueeze(0).expand(b, -1, -1)          # [B, L, d]
        latent_pad = torch.zeros(
            b, self.cfg.num_latent_tokens, dtype=torch.bool, device=tokens.device
        )
        seq = torch.cat([latent, tokens], dim=1)                     # [B, L+T, d]
        pad = torch.cat([latent_pad, key_padding_mask], dim=1)       # [B, L+T]

        for _ in range(max(1, self.cfg.reasoning_steps)):
            seq = self.encoder(seq, src_key_padding_mask=pad)

        latent_out = seq[:, : self.cfg.num_latent_tokens]            # [B, L, d]
        return self.norm(latent_out.mean(dim=1))                     # [B, d]
