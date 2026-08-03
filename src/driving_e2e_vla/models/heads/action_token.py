"""Discrete action-token head (non-autoregressive / parallel decode).

Tokenizes per-step trajectory deltas into discrete bins and predicts the whole
horizon's tokens in a single forward pass (no autoregression). Discrete tokens
let the model represent multi-modal decisions (turn-left vs turn-right) instead
of averaging them; parallel decode keeps it latency-cheap.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from driving_e2e_vla.config import VLAConfig


class ActionTokenHead(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.cfg = cfg
        self.H = cfg.horizon
        self.D = cfg.traj_dim
        self.V = cfg.action_vocab
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 2 * cfg.d_model),
            nn.GELU(),
            nn.Linear(2 * cfg.d_model, self.H * self.D * self.V),
        )
        self.register_buffer("delta_range", torch.tensor(cfg.action_delta_range))  # [D]

    # --- (de)tokenization ---
    def _deltas(self, traj: Tensor) -> Tensor:
        prev = torch.cat([torch.zeros_like(traj[:, :1]), traj[:, :-1]], dim=1)
        return traj - prev

    def tokenize(self, traj: Tensor) -> Tensor:
        deltas = self._deltas(traj)                                  # [B,H,D]
        u = (deltas / self.delta_range) * 0.5 + 0.5                  # ~[0,1]
        idx = torch.floor(u * self.V).long().clamp_(0, self.V - 1)
        return idx                                                   # [B,H,D]

    def detokenize(self, idx: Tensor) -> Tensor:
        u_center = (idx.float() + 0.5) / self.V
        deltas = (u_center * 2 - 1) * self.delta_range               # [B,H,D]
        return torch.cumsum(deltas, dim=1)

    # --- head API ---
    def _logits(self, cond: Tensor) -> Tensor:
        b = cond.shape[0]
        return self.net(cond).view(b, self.H, self.D, self.V)

    def loss(self, cond: Tensor, target: Tensor) -> Tensor:
        logits = self._logits(cond)                                  # [B,H,D,V]
        tgt = self.tokenize(target)                                  # [B,H,D]
        return F.cross_entropy(logits.reshape(-1, self.V), tgt.reshape(-1))

    @torch.no_grad()
    def predict(self, cond: Tensor) -> Tensor:
        idx = self._logits(cond).argmax(dim=-1)                      # [B,H,D]
        return self.detokenize(idx)
