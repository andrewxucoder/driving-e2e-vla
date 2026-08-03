"""High-level navigation command vocabulary.

This is the *entire* navigation interface of the system: a small discrete
command plus an optional direction hint. We deliberately do NOT model
super-horizon route topology here (see README "Scope / Out of scope").
"""

from __future__ import annotations

from enum import IntEnum


class NavCommand(IntEnum):
    FOLLOW_LANE = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
    LANE_CHANGE_LEFT = 3
    LANE_CHANGE_RIGHT = 4
    TAKE_EXIT = 5          # treated as merge-right + slight decel
    DECELERATE = 6


def command_name(idx: int) -> str:
    return NavCommand(idx).name


# Expected net lateral displacement sign for each command, in ego frame where
# +y is left. Used by the command-following metric and the synthetic generator.
# +1 = should end up left, -1 = right, 0 = roughly straight.
_LATERAL_SIGN: dict[NavCommand, int] = {
    NavCommand.FOLLOW_LANE: 0,
    NavCommand.TURN_LEFT: 1,
    NavCommand.TURN_RIGHT: -1,
    NavCommand.LANE_CHANGE_LEFT: 1,
    NavCommand.LANE_CHANGE_RIGHT: -1,
    NavCommand.TAKE_EXIT: -1,
    NavCommand.DECELERATE: 0,
}


def expected_lateral_sign(idx: int) -> int:
    return _LATERAL_SIGN[NavCommand(idx)]
