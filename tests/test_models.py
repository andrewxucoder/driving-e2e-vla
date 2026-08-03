import pytest
import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset, collate
from driving_e2e_vla.models import DrivingVLA


def _batch(cfg, n=4):
    ds = SyntheticDrivingDataset(cfg, size=n * 2)
    return collate([ds[i] for i in range(n)])


@pytest.mark.parametrize("head", ["regression", "flow", "action_token"])
def test_loss_and_predict(head):
    cfg = VLAConfig(head_type=head)
    b = _batch(cfg)
    m = DrivingVLA(cfg)
    loss = m.compute_loss(b)
    assert loss.requires_grad and torch.isfinite(loss)
    pred = m.predict(b)
    assert pred.shape == (4, cfg.horizon, cfg.traj_dim)


def test_recurrent_depth_runs():
    cfg = VLAConfig(reasoning_steps=3)
    m = DrivingVLA(cfg)
    assert torch.isfinite(m.compute_loss(_batch(cfg)))


def test_all_agents_padded():
    cfg = VLAConfig()
    b = _batch(cfg)
    b["agents_mask"][:] = False  # fixed/latent tokens keep attention well-defined
    m = DrivingVLA(cfg)
    assert torch.isfinite(m.compute_loss(b))


def test_unknown_head_raises():
    with pytest.raises(ValueError):
        DrivingVLA(VLAConfig(head_type="nope"))
