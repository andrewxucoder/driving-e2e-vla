"""Batched reactive closed-loop driving environment.

Rolls the ego forward by *re-planning every control step*: the policy observes
the world in the current ego frame, predicts a trajectory, the ego executes the
first waypoint, neighbor agents advance at constant velocity, and a reward is
returned. Compounding dynamics (unlike open-loop imitation) are exactly what the
closed-loop RL stage fine-tunes against.
"""

from __future__ import annotations

import torch
from torch import Tensor

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.tokenizers.nav_command import expected_lateral_sign


def _rot(vec: Tensor, angle: Tensor) -> Tensor:
    """Rotate last-dim-2 vectors by per-batch angle. vec [..., 2], angle [B]."""
    c, s = torch.cos(angle), torch.sin(angle)
    while c.dim() < vec.dim() - 1:
        c, s = c.unsqueeze(-1), s.unsqueeze(-1)
    x, y = vec[..., 0], vec[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y], dim=-1)


class ReactiveDrivingEnv:
    def __init__(self, cfg: VLAConfig):
        self.cfg = cfg

    def reset(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        dev = batch["nav_command"].device
        self.B = batch["nav_command"].shape[0]
        self.ego_xy = torch.zeros(self.B, 2, device=dev)
        self.ego_h = torch.zeros(self.B, device=dev)
        # DrivingSample stores velocity in the current ego frame.  The world
        # frame is initialized to that frame, so these are also the initial
        # global ego-velocity components.
        self.ego_vel = batch["ego_state"][:, :2].clone()
        self.ego_speed = batch["ego_state"][:, 4].clone()
        self.ego_accel = batch["ego_state"][:, 2].clone()
        self.ego_yaw_rate = batch["ego_state"][:, 3].clone()
        # Input agents are (relative position, relative velocity, relative
        # heading) in the ego frame.  Keep world state internally in global
        # coordinates: v_agent_global = v_ego_global + dv_relative_global.
        # At t0 ego heading is zero, so ego-frame and world-frame axes coincide.
        self.agents = batch["agents"][:, :, :4].clone()          # global x,y,vx,vy
        self.agents[:, :, 2:4] += self.ego_vel[:, None, :]
        self.agent_h = torch.atan2(batch["agents"][:, :, 4], batch["agents"][:, :, 5])
        self.mask = batch["agents_mask"].clone()
        self.nav = batch["nav_command"].clone()
        self.route = batch["route_intent"].clone()
        self.hist = batch["history"].clone()
        self.exp_sign = torch.tensor(
            [expected_lateral_sign(c) for c in self.nav.tolist()],
            dtype=torch.float32, device=dev,
        )
        self.t = 0
        return self._obs()

    def _obs(self) -> dict[str, Tensor]:
        ego_vel_local = _rot(self.ego_vel, -self.ego_h)
        ego_state = torch.stack(
            [ego_vel_local[:, 0], ego_vel_local[:, 1], self.ego_accel,
             self.ego_yaw_rate, self.ego_speed], dim=-1,
        )
        rel = _rot(self.agents[:, :, :2] - self.ego_xy[:, None, :], -self.ego_h)
        relv_global = self.agents[:, :, 2:4] - self.ego_vel[:, None, :]
        relv = _rot(relv_global, -self.ego_h)
        relh = self.agent_h - self.ego_h[:, None]
        agents_feat = torch.cat([rel, relv, torch.sin(relh)[..., None],
                                 torch.cos(relh)[..., None]], dim=-1)
        return {
            "ego_state": ego_state,
            "history": self.hist,
            "agents": agents_feat,
            "agents_mask": self.mask,
            "nav_command": self.nav,
            "route_intent": self.route,
        }

    @torch.no_grad()
    def step(self, traj_ego: Tensor) -> tuple[Tensor, bool, dict[str, Tensor]]:
        cfg = self.cfg
        first = traj_ego[:, 0, :2].detach()
        delta_global = _rot(first, self.ego_h)
        new_xy = self.ego_xy + delta_global
        step_dist = torch.norm(delta_global, dim=-1)
        new_h = self.ego_h + traj_ego[:, 0, 2].detach()
        new_vel = delta_global / cfg.dt
        new_speed = torch.norm(new_vel, dim=-1)
        new_accel = (new_speed - self.ego_speed) / cfg.dt
        new_yaw_rate = (new_h - self.ego_h) / cfg.dt

        self.agents[:, :, :2] = self.agents[:, :, :2] + self.agents[:, :, 2:4] * cfg.dt

        d = torch.norm(self.agents[:, :, :2] - new_xy[:, None, :], dim=-1)
        d = d.masked_fill(~self.mask, float("inf"))
        collision = (d.min(dim=1).values < cfg.collision_radius).float()
        jerk = (new_speed - self.ego_speed).abs()
        lat = traj_ego[:, 0, 1].detach()
        cmd_align = torch.where(
            self.exp_sign == 0, (lat.abs() < 0.5).float(), (lat * self.exp_sign > 0).float()
        )
        reward = (cfg.rw_progress * step_dist - cfg.rw_collision * collision
                  - cfg.rw_jerk * jerk + cfg.rw_command * cmd_align)

        self.ego_xy, self.ego_h = new_xy, new_h
        self.ego_vel, self.ego_speed = new_vel, new_speed
        self.ego_accel, self.ego_yaw_rate = new_accel, new_yaw_rate
        self.t += 1
        info = {"collision": collision, "cmd_align": cmd_align, "progress": step_dist}
        return reward, self.t >= cfg.rl_horizon, info
