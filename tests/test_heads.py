import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.models.heads.action_token import ActionTokenHead


def test_tokenize_shapes_and_finiteness():
    cfg = VLAConfig()
    head = ActionTokenHead(cfg)
    traj = torch.randn(4, cfg.horizon, cfg.traj_dim)
    idx = head.tokenize(traj)
    assert idx.shape == (4, cfg.horizon, cfg.traj_dim)
    assert idx.min() >= 0 and idx.max() < cfg.action_vocab
    assert torch.isfinite(head.detokenize(idx)).all()


def test_left_right_deltas_map_to_different_bins():
    cfg = VLAConfig()
    head = ActionTokenHead(cfg)
    left = torch.zeros(1, cfg.horizon, cfg.traj_dim)
    right = torch.zeros(1, cfg.horizon, cfg.traj_dim)
    left[..., 1] = torch.arange(1, cfg.horizon + 1) * 0.5    # drifting left
    right[..., 1] = -torch.arange(1, cfg.horizon + 1) * 0.5  # drifting right
    assert (head.tokenize(left)[..., 1] != head.tokenize(right)[..., 1]).any()
