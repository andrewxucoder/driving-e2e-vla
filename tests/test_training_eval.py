import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset, collate
from driving_e2e_vla.evaluation.metrics import ade_fde, command_following_rate
from driving_e2e_vla.training import train_sft


def test_sft_reduces_loss():
    cfg = VLAConfig(head_type="regression", epochs=5, batch_size=64)
    ds = SyntheticDrivingDataset(cfg, size=512)
    _, hist = train_sft(cfg, dataset=ds, device="cpu", verbose=False)
    assert hist[-1] < hist[0] * 0.8


def test_ade_fde_zero_on_identity():
    pred = torch.randn(8, 8, 3)
    ade, fde = ade_fde(pred, pred.clone())
    assert ade < 1e-6 and fde < 1e-6


def test_command_following_on_ground_truth():
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=256)
    b = collate(ds._samples)
    rate = command_following_rate(b["future_traj"], b["nav_command"])
    assert rate > 0.9  # GT trajectories obey their own commands by construction
