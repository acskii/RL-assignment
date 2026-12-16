from __future__ import annotations
from typing import Dict
from gridworld import Coord, GridWorld
from solvers.base import Policy, ValueFunction

ACTION_SYMBOLS: Dict[str, str] = {
    "Up": "↑",
    "Down": "↓",
    "Left": "←",
    "Right": "→",
    "Exit": "★",
}


def format_value_grid(env: GridWorld, values: ValueFunction) -> str:
    lines = []
    for r in range(env.rows):
        row_cells = []
        for c in range(env.cols):
            coord: Coord = (r, c)
            val = values[coord]
            if coord == env.r1_pos:
                cell = f"R1({val:5.1f})"
            elif coord == env.r2_pos:
                cell = f"R2({val:5.1f})"
            else:
                cell = f"{val:9.2f}"
            row_cells.append(cell)
        lines.append(" | ".join(row_cells))
    return "\n".join(lines)


def format_policy_grid(env: GridWorld, policy: Policy) -> str:
    lines = []
    for r in range(env.rows):
        row_cells = []
        for c in range(env.cols):
            coord: Coord = (r, c)
            act = policy[coord]
            sym = ACTION_SYMBOLS.get(act, act)
            if coord == env.r1_pos:
                cell = f"R1:{sym:<5}"
            elif coord == env.r2_pos:
                cell = f"R2:{sym:<5}"
            else:
                cell = f"{sym} ({act:<5})"
            row_cells.append(cell)
        lines.append(" | ".join(row_cells))
    return "\n".join(lines)