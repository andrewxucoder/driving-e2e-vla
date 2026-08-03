"""Navigation-conditioned end-to-end driving VLA (local policy prototype).

A single conditional VLA backbone that maps perception + ego state + a *light*
high-level navigation command to a future trajectory. Scope is deliberately
local / within-visual-range: navigation enters as a high-level command token
(follow_lane / turn_* / lane_change_* / take_exit / decelerate), NOT as a
super-horizon topology-alignment subsystem. See README for the design rationale.
"""

from driving_e2e_vla.config import VLAConfig

__all__ = ["VLAConfig"]
