"""Regression trajectory head (baseline).

Directly regresses the future trajectory from the reasoning summary. Simple and
robust, but averages multi-modal futures (the "骑线" failure) — which is exactly
why we also provide flow / action-token heads.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from driving_e2e_vla.config import VLAConfig


class RegressionHead(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.cfg = cfg
        self.out_dim = cfg.horizon * cfg.traj_dim
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, 2 * cfg.d_model),
            nn.GELU(),
            nn.Linear(2 * cfg.d_model, self.out_dim),
        )

    def predict(self, cond: Tensor) -> Tensor:
        b = cond.shape[0]
        return self.net(cond).view(b, self.cfg.horizon, self.cfg.traj_dim)

    def loss(self, cond: Tensor, target: Tensor) -> Tensor:
        return F.mse_loss(self.predict(cond), target)
