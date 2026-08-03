"""Flow-matching (rectified-flow) trajectory head.

Trains a velocity field v(x_t, t, cond) along the straight path between a
Gaussian prior x0 and the target trajectory x1, then samples by integrating the
ODE with a few Euler steps. Models multi-modal trajectories without averaging.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from driving_e2e_vla.config import VLAConfig


class FlowHead(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.horizon * cfg.traj_dim
        self.net = nn.Sequential(
            nn.Linear(self.dim + 1 + cfg.d_model, 2 * cfg.d_model),
            nn.GELU(),
            nn.Linear(2 * cfg.d_model, 2 * cfg.d_model),
            nn.GELU(),
            nn.Linear(2 * cfg.d_model, self.dim),
        )

    def _velocity(self, x: Tensor, t: Tensor, cond: Tensor) -> Tensor:
        return self.net(torch.cat([x, t, cond], dim=-1))

    def loss(self, cond: Tensor, target: Tensor) -> Tensor:
        b = cond.shape[0]
        x1 = target.reshape(b, self.dim)
        x0 = torch.randn_like(x1)
        t = torch.rand(b, 1, device=cond.device)
        xt = (1 - t) * x0 + t * x1
        v_target = x1 - x0
        v_pred = self._velocity(xt, t, cond)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def predict(self, cond: Tensor) -> Tensor:
        b = cond.shape[0]
        steps = max(1, self.cfg.flow_sample_steps)
        # deterministic readout: integrate the field from the prior mean (zeros)
        x = torch.zeros(b, self.dim, device=cond.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b, 1), i * dt, device=cond.device)
            x = x + dt * self._velocity(x, t, cond)
        return x.view(b, self.cfg.horizon, self.cfg.traj_dim)
