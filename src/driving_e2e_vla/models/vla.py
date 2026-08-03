"""DrivingVLA: encoder -> latent-reasoning backbone -> action head.

A single conditional model: observation + nav command in, future trajectory out.
The head is swappable (regression / flow / action_token) via ``cfg.head_type``.
"""

from __future__ import annotations

from torch import Tensor, nn

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.models.backbone import LatentReasoningBackbone
from driving_e2e_vla.models.encoders import ContextEncoder
from driving_e2e_vla.models.heads import build_head


class DrivingVLA(nn.Module):
    def __init__(self, cfg: VLAConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = ContextEncoder(cfg)
        self.backbone = LatentReasoningBackbone(cfg)
        self.head = build_head(cfg)

    def cond(self, batch: dict[str, Tensor]) -> Tensor:
        tokens, mask = self.encoder(batch)
        return self.backbone(tokens, mask)

    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        return self.head.loss(self.cond(batch), batch["future_traj"])

    def predict(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        return self.head.predict(self.cond(batch))
