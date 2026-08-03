import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset, collate
from driving_e2e_vla.models import DrivingVLA
from driving_e2e_vla.policy import DrivingPolicy
from driving_e2e_vla.safety import SafetyGuardian


def _straight_traj(cfg):
    traj = torch.zeros(cfg.horizon, cfg.traj_dim)
    traj[:, 0] = torch.arange(1, cfg.horizon + 1).float()
    return traj


def test_guardian_passes_clean_path():
    cfg = VLAConfig()
    traj = _straight_traj(cfg)
    agents = torch.zeros(cfg.num_agents, cfg.agent_dim)
    mask = torch.zeros(cfg.num_agents, dtype=torch.bool)
    safe, rep = SafetyGuardian(cfg).check_sample(traj, agents, mask)
    assert not rep.fallback
    assert torch.allclose(safe, traj)


def test_guardian_triggers_on_collision():
    cfg = VLAConfig()
    traj = _straight_traj(cfg)
    agents = torch.zeros(cfg.num_agents, cfg.agent_dim)
    agents[0, 0], agents[0, 1] = 1.0, 0.0  # static obstacle on the path
    mask = torch.zeros(cfg.num_agents, dtype=torch.bool)
    mask[0] = True
    _, rep = SafetyGuardian(cfg).check_sample(traj, agents, mask)
    assert rep.collision and rep.fallback


def test_guardian_triggers_off_road():
    cfg = VLAConfig()
    traj = torch.zeros(cfg.horizon, cfg.traj_dim)
    traj[:, 1] = 100.0
    agents = torch.zeros(cfg.num_agents, cfg.agent_dim)
    mask = torch.zeros(cfg.num_agents, dtype=torch.bool)
    _, rep = SafetyGuardian(cfg).check_sample(traj, agents, mask)
    assert rep.off_road and rep.fallback


def test_policy_returns_safe_batch():
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=16)
    b = collate([ds[i] for i in range(8)])
    safe, reports = DrivingPolicy(DrivingVLA(cfg), cfg).act(b)
    assert safe.shape == (8, cfg.horizon, cfg.traj_dim)
    assert len(reports) == 8
