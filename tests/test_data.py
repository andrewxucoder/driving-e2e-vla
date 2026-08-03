import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset, collate
from driving_e2e_vla.tokenizers.nav_command import NavCommand


def test_sample_and_batch_shapes():
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=8)
    s = ds[0]
    assert s.ego_state.shape == (cfg.state_dim,)
    assert s.history.shape == (cfg.hist_len, cfg.state_dim)
    assert s.agents.shape == (cfg.num_agents, cfg.agent_dim)
    assert s.future_traj.shape == (cfg.horizon, cfg.traj_dim)

    b = collate([ds[i] for i in range(4)])
    assert b["future_traj"].shape == (4, cfg.horizon, cfg.traj_dim)
    assert b["nav_command"].dtype == torch.long


def test_dataset_is_deterministic():
    cfg = VLAConfig()
    a = SyntheticDrivingDataset(cfg, size=16, seed=7)[3]
    b = SyntheticDrivingDataset(cfg, size=16, seed=7)[3]
    assert torch.allclose(a.future_traj, b.future_traj)


def test_command_conditions_lateral_direction():
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=1024)
    left = [s.future_traj[-1, 1].item() for s in ds._samples
            if s.nav_command == int(NavCommand.TURN_LEFT)]
    right = [s.future_traj[-1, 1].item() for s in ds._samples
             if s.nav_command == int(NavCommand.TURN_RIGHT)]
    assert sum(left) / len(left) > 0.5     # left turns end up on the left
    assert sum(right) / len(right) < -0.5  # right turns end up on the right
