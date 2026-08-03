import pytest
import torch

from driving_e2e_vla.config import VLAConfig
from driving_e2e_vla.data import SyntheticDrivingDataset, collate
from driving_e2e_vla.envs import ReactiveDrivingEnv
from driving_e2e_vla.evaluation import closed_loop_eval
from driving_e2e_vla.models import DrivingVLA
from driving_e2e_vla.training.rl import train_rl


def test_env_step_shapes():
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=16)
    batch = collate([ds[i] for i in range(8)])
    env = ReactiveDrivingEnv(cfg)
    obs = env.reset(batch)
    assert obs["agents"].shape == (8, cfg.num_agents, cfg.agent_dim)
    traj = torch.zeros(8, cfg.horizon, cfg.traj_dim)
    traj[:, :, 0] = 1.0  # drive forward
    reward, done, info = env.step(traj)
    assert reward.shape == (8,)
    assert set(info) == {"collision", "cmd_align", "progress"}


def test_env_keeps_relative_velocity_semantics_across_steps():
    """A same-velocity lead car must remain at a fixed relative distance."""
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=1)
    batch = collate([ds[0]])
    batch["ego_state"][0, :2] = torch.tensor([4.0, 0.0])
    batch["ego_state"][0, 4] = 4.0
    batch["agents"].zero_()
    batch["agents"][0, 0] = torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    batch["agents_mask"].zero_()
    batch["agents_mask"][0, 0] = True

    env = ReactiveDrivingEnv(cfg)
    obs0 = env.reset(batch)
    assert torch.allclose(obs0["agents"][0, 0], batch["agents"][0, 0])

    traj = torch.zeros(1, cfg.horizon, cfg.traj_dim)
    traj[:, 0, 0] = 2.0  # ego travels at 4 m/s for one 0.5 s step
    env.step(traj)
    obs1 = env._obs()

    assert torch.allclose(obs1["agents"][0, 0, :2], torch.tensor([10.0, 0.0]))
    assert torch.allclose(obs1["agents"][0, 0, 2:4], torch.tensor([0.0, 0.0]))


def test_env_collision_penalty():
    cfg = VLAConfig()
    ds = SyntheticDrivingDataset(cfg, size=8)
    batch = collate([ds[i] for i in range(4)])
    # drop an obstacle one step ahead on the path for every env
    batch["agents"][:, 0, :4] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    # A stationary world-frame obstacle has relative velocity -v_ego.
    batch["agents"][:, 0, 2:4] = -batch["ego_state"][:, :2]
    batch["agents_mask"][:, 0] = True
    env = ReactiveDrivingEnv(cfg)
    env.reset(batch)
    traj = torch.zeros(4, cfg.horizon, cfg.traj_dim)
    traj[:, :, 0] = 1.0
    _, _, info = env.step(traj)
    assert info["collision"].sum() > 0


def test_rl_runs_and_improves_return():
    cfg = VLAConfig(head_type="action_token", epochs=0, rl_iters=40)
    ds = SyntheticDrivingDataset(cfg, size=256)
    model = DrivingVLA(cfg)
    before = closed_loop_eval(model, ds, cfg, device="cpu")["cl_mean_return"]
    model, hist = train_rl(cfg, model, ds, device="cpu", iters=40, verbose=False)
    after = closed_loop_eval(model, ds, cfg, device="cpu")["cl_mean_return"]
    assert len(hist) == 40
    assert after >= before  # policy gradient should not degrade the optimized return


def test_rl_requires_action_token_head():
    cfg = VLAConfig(head_type="regression")
    ds = SyntheticDrivingDataset(cfg, size=16)
    with pytest.raises(ValueError):
        train_rl(cfg, DrivingVLA(cfg), ds, device="cpu", iters=1)
