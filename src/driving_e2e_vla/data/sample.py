"""The single data contract shared by synthetic data and the nuPlan adapter.

Everything downstream (encoders, training, eval) consumes ``DrivingSample`` /
the batched dict from ``collate``. Real datasets only need to emit this struct.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class DrivingSample:
    ego_state: Tensor       # [state_dim]
    history: Tensor         # [hist_len, state_dim]
    agents: Tensor          # [N,6]: ego-frame dx,dy,dvx,dvy,sin(rel_h),cos(rel_h)
    agents_mask: Tensor     # [num_agents] bool, True = valid neighbor
    nav_command: int        # high-level command index
    route_intent: Tensor    # [route_intent_dim] unit-ish direction hint
    future_traj: Tensor     # [horizon, traj_dim] ground-truth (x, y, psi), ego frame

    def to(self, device: torch.device) -> "DrivingSample":
        return DrivingSample(
            ego_state=self.ego_state.to(device),
            history=self.history.to(device),
            agents=self.agents.to(device),
            agents_mask=self.agents_mask.to(device),
            nav_command=self.nav_command,
            route_intent=self.route_intent.to(device),
            future_traj=self.future_traj.to(device),
        )


def collate(samples: list[DrivingSample]) -> dict[str, Tensor]:
    """Stack a list of samples into a batched tensor dict."""
    return {
        "ego_state": torch.stack([s.ego_state for s in samples]),
        "history": torch.stack([s.history for s in samples]),
        "agents": torch.stack([s.agents for s in samples]),
        "agents_mask": torch.stack([s.agents_mask for s in samples]),
        "nav_command": torch.tensor([s.nav_command for s in samples], dtype=torch.long),
        "route_intent": torch.stack([s.route_intent for s in samples]),
        "future_traj": torch.stack([s.future_traj for s in samples]),
    }
