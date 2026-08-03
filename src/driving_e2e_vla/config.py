"""Central configuration for the driving-e2e-vla prototype.

All dimensions are kept small so the whole pipeline trains in seconds on CPU/MPS.
Real nuPlan/NAVSIM data plugs in through the same dataclass contract (see
``data/nuplan_adapter.py``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AutoVLAConfig:
    """Config for the AutoVLA-style autoregressive model trained on real nuPlan.

    Matches the nuplan_v2 cache: ego_state(5), history(10,2), future(30,2),
    4-way command + natural-language instruction.
    """

    # --- data shapes (fixed by the nuPlan cache) ---
    state_dim: int = 5
    hist_len: int = 10
    hist_dim: int = 2
    horizon: int = 30
    traj_dim: int = 2
    num_commands: int = 4
    instr_len: int = 16          # max instruction word tokens

    # --- action tokenizer (2D delta grid; ranges from real delta stats) ---
    vx: int = 24
    vy: int = 20
    dx_range: tuple[float, float] = (-0.5, 2.0)
    dy_range: tuple[float, float] = (-1.0, 1.0)

    # --- slow-thinking CoT (AutoVLA-style: emit a maneuver plan before actions) ---
    # off by default so the nuPlan path / existing tests are unchanged.
    use_reasoning: bool = False
    reason_steps: int = 4        # maneuver tokens emitted before the action tokens
    reason_long: int = 4         # longitudinal classes: decel / keep / accel / stop
    reason_lat: int = 3          # lateral classes: left / straight / right
    reason_loss_weight: float = 0.5

    # --- vision (NAVSIM real cameras; off by default so nuPlan path is unchanged) ---
    use_vision: bool = False
    vis_dim: int = 768          # frozen DINOv2 CAM_F0 CLS feature dim
    vis_dropout: float = 0.4    # heavy: frozen scene feature overfits the few mini logs
    vis_bottleneck: int = 16    # low-rank squeeze: keep only coarse, transferable cues

    # --- backbone ---
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    dropout: float = 0.1

    # --- training ---
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 4
    seed: int = 0

    # --- GRPO reinforcement fine-tuning (on THIS model; not the synthetic head) ---
    rft_group: int = 8           # sampled action-token trajectories per scene
    rft_iters: int = 60
    rft_lr: float = 1e-4
    rft_temp: float = 1.0        # sampling temperature
    rft_kl_coef: float = 0.1     # KL anchor to the frozen SFT policy
    rft_batch_scenes: int = 64
    rw_ade: float = 1.0          # reward: -ade (progress/accuracy)
    rw_jerk: float = 8.0         # reward: -jerk (comfort); jerk~0.02 vs ade~1.2, so it
    #                              needs a large weight to actually count in the reward
    rw_coll: float = 0.5         # reward: -collision_rate (safety; NAVSIM agents present)

    @property
    def vocab(self) -> int:
        return self.vx * self.vy

    @property
    def maneuver_vocab(self) -> int:
        return self.reason_long * self.reason_lat


@dataclass
class VLAConfig:
    # --- observation / context dims ---
    state_dim: int = 5          # ego kinematics: vx, vy, accel, yaw_rate, speed
    # neighbor in the current ego frame: relative position, relative velocity,
    # and relative heading encoding
    agent_dim: int = 6          # dx, dy, dvx, dvy, sin(relative_h), cos(relative_h)
    num_agents: int = 8         # padded neighbor slots
    hist_len: int = 4           # short history (kept short on purpose)
    route_intent_dim: int = 2   # light global direction hint (unit vector)

    # --- navigation conditioning ---
    num_nav_commands: int = 7

    # --- trajectory / action ---
    horizon: int = 8            # future steps predicted
    traj_dim: int = 3           # (x, y, psi) in ego frame
    dt: float = 0.5             # seconds per step

    # --- backbone ---
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    num_latent_tokens: int = 4  # learnable latent-reasoning queries
    reasoning_steps: int = 1    # recurrent-depth loops over the latent block
    dropout: float = 0.1

    # --- action head ---
    head_type: str = "regression"   # regression | flow | action_token
    flow_sample_steps: int = 5      # Euler steps for flow-matching sampling
    action_vocab: int = 16          # bins per dim for discrete action tokens
    # per-dim half-range for delta tokenization: (x_fwd, y_lat, psi)
    action_delta_range: tuple[float, float, float] = (12.0, 6.0, 1.0)

    # --- training ---
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 8
    seed: int = 0

    # --- safety guardian ---
    collision_radius: float = 1.5   # m
    max_abs_lateral: float = 30.0   # m: divergence guard (not normal turns/lane-changes)
    max_step_speed: float = 25.0    # m/step hard cap (sanity)

    # --- closed-loop RL fine-tuning (action_token policy) ---
    rl_horizon: int = 6             # control steps per episode (re-plan each step)
    rl_iters: int = 80
    rl_lr: float = 3e-4
    rl_entropy_coef: float = 0.01
    rl_kl_coef: float = 0.3         # KL anchor to the SFT policy (anti reward-hacking)
    # closed-loop reward weights
    rw_progress: float = 0.10
    rw_collision: float = 1.0
    rw_jerk: float = 0.05
    rw_command: float = 0.5
