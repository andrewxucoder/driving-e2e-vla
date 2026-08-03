"""GRPO reinforcement fine-tuning of the REAL AutoVLA model.

Unifies SFT and RFT on one model (closing the #3 gap): starting from the SFT
AutoVLA policy, for each scene we sample a *group* of action-token trajectories,
score them (-ADE for progress/accuracy, -jerk for comfort — what imitation
under-weights), and update with **group-relative advantage** (GRPO) plus a KL
anchor to the frozen SFT policy. This is exactly the "sample multiple action-token
trajectories per scene" recipe, now on the real model rather than a synthetic head.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
from torch.utils.data import Dataset

from driving_e2e_vla.config import AutoVLAConfig
from driving_e2e_vla.data.nuplan_real import collate_nuplan
from driving_e2e_vla.models.autovla import AutoVLA
from driving_e2e_vla.training.sft import move_batch, pick_device


def _expand(batch: dict[str, torch.Tensor], g: int) -> dict[str, torch.Tensor]:
    return {k: v.repeat_interleave(g, dim=0) for k, v in batch.items()}


def _reward(traj: torch.Tensor, batch: dict, cfg: AutoVLAConfig) -> torch.Tensor:
    gt = batch["future"]
    ade = (traj - gt).norm(dim=-1).mean(dim=1)                     # [B]
    accel = traj[:, 2:] - 2 * traj[:, 1:-1] + traj[:, :-2]         # discrete 2nd diff
    jerk = accel.norm(dim=-1).mean(dim=1)                          # [B] comfort proxy
    r = -(cfg.rw_ade * ade + cfg.rw_jerk * jerk)
    if "agents" in batch:  # safety: penalize colliding with logged NAVSIM agents
        from driving_e2e_vla.evaluation.pdm import _headings, _hits, EGO_L

        hit = _hits(traj, _headings(traj), batch["agents"], batch["agent_mask"], EGO_L)
        r = r - cfg.rw_coll * hit.any(dim=1).float()
    return r


def train_grpo(
    cfg: AutoVLAConfig,
    sft_model: AutoVLA,
    dataset: Dataset,
    device: str | None = None,
    collate_fn: Callable = collate_nuplan,
    verbose: bool = True,
) -> tuple[AutoVLA, list[dict[str, float]]]:
    dev = pick_device(device)
    gen = torch.Generator().manual_seed(cfg.seed)
    policy = sft_model.to(dev)
    ref = copy.deepcopy(sft_model).to(dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.rft_lr)

    g, hist = cfg.rft_group, []
    for it in range(cfg.rft_iters):
        idx = torch.randint(len(dataset), (cfg.rft_batch_scenes,), generator=gen).tolist()
        batch = move_batch(collate_fn([dataset[i] for i in idx]), dev)
        big = _expand(batch, g)

        tokens = policy.sample_actions(big, temperature=cfg.rft_temp)   # [B*g, H]
        traj = policy.tok.detokenize(tokens)
        reward = _reward(traj, big, cfg)                                # [B*g]
        r = reward.view(-1, g)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)).reshape(-1)

        logp = policy.action_logprob(big, tokens)                       # grad
        with torch.no_grad():
            ref_logp = ref.action_logprob(big, tokens)
        kl = (ref_logp - logp).exp() - (ref_logp - logp) - 1            # k3, >=0
        loss = -(adv.detach() * logp).mean() + cfg.rft_kl_coef * kl.mean()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        row = {"reward": reward.mean().item(), "kl": kl.mean().item(),
               "ade": (-reward).mean().item()}
        hist.append(row)
        if verbose and (it % 10 == 0 or it == cfg.rft_iters - 1):
            print(f"  it{it:3d}  reward={row['reward']:+.3f}  kl={row['kl']:.4f}")
    return policy, hist
