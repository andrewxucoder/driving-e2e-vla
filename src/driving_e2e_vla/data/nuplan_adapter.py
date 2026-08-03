"""nuPlan / NAVSIM data-接入点 (plug-in point).

This is the *only* file that needs real implementation to train on real logs:
parse a scenario into the same ``DrivingSample`` contract the rest of the
pipeline already consumes. It is intentionally a thin, documented stub so the
prototype runs on synthetic data today and swaps to real data without touching
models, training, or eval.

Mapping (nuPlan -> DrivingSample):
  ego_state     <- ego kinematic state (vx, vy, accel, yaw_rate, speed)
  history       <- past ego states over `hist_len` steps
  agents        <- nearest N tracked agents, ego-frame relative
                   (dx,dy,dvx,dvy,sin(relative_heading),cos(relative_heading))
  agents_mask   <- valid/padded flags
  nav_command   <- derive from mission goal / route (turn/lane-change/exit/follow)
  route_intent  <- unit direction toward next route waypoint (light hint only)
  future_traj   <- expert/human future ego trajectory, ego frame (x, y, psi)
"""

from __future__ import annotations

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data.sample import DrivingSample


class NuPlanAdapter:
    def __init__(self, cfg: VLAConfig, data_root: str):
        self.cfg = cfg
        self.data_root = data_root

    def __len__(self) -> int:  # pragma: no cover - stub
        raise NotImplementedError(
            "Install nuplan-devkit and implement scenario iteration; emit DrivingSample. "
            "Until then, train/eval on SyntheticDrivingDataset."
        )

    def __getitem__(self, idx: int) -> DrivingSample:  # pragma: no cover - stub
        raise NotImplementedError(self.__len__.__doc__ or "nuPlan adapter not implemented")

    @staticmethod
    def derive_nav_command(*args, **kwargs) -> int:  # pragma: no cover - stub
        """Map (route polyline, lane graph, ego lane) -> high-level NavCommand.

        Kept high-level on purpose: no SD<->perception topology alignment, no
        super-horizon strategic lane planning (out of scope; see README roadmap).
        """
        raise NotImplementedError
