"""Inference policy: observation + nav command -> safety-checked trajectory.

Wraps the VLA with the deterministic guardian so that what leaves the policy is
always a validated (or fallback) trajectory — the model's raw output never goes
straight to control.
"""

from __future__ import annotations

import torch
from torch import Tensor

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.models import DrivingVLA
from driving_e2e_vla.safety.guardian import SafetyGuardian, SafetyReport


class DrivingPolicy:
    def __init__(self, model: DrivingVLA, cfg: VLAConfig):
        self.model = model
        self.cfg = cfg
        self.guardian = SafetyGuardian(cfg)

    @torch.no_grad()
    def act(self, batch: dict[str, Tensor]) -> tuple[Tensor, list[SafetyReport]]:
        raw = self.model.predict(batch).cpu()
        return self.guardian.check_batch(
            raw, batch["agents"].cpu(), batch["agents_mask"].cpu()
        )
