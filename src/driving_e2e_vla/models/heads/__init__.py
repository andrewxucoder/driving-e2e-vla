from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.models.heads.action_token import ActionTokenHead
from driving_e2e_vla.models.heads.flow import FlowHead
from driving_e2e_vla.models.heads.regression import RegressionHead

_HEADS = {
    "regression": RegressionHead,
    "flow": FlowHead,
    "action_token": ActionTokenHead,
}


def build_head(cfg: VLAConfig):
    if cfg.head_type not in _HEADS:
        raise ValueError(f"unknown head_type={cfg.head_type!r}; choose from {list(_HEADS)}")
    return _HEADS[cfg.head_type](cfg)


__all__ = ["build_head", "RegressionHead", "FlowHead", "ActionTokenHead"]
