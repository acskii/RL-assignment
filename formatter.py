from __future__ import annotations

from typing import Callable, Dict, List

from gridworld import Coord, GridWorld
from solvers.base import Policy, ValueFunction

ACTION_SYMBOLS: Dict[str, str] = {
    "Up": "↑",
    "Down": "↓",
    "Left": "←",
    "Right": "→",
    "Exit": "★",
}


def _tag(env: GridWorld, coord: Coord) -> str:
    """Two-character marker for reward cells, blank padding otherwise."""
    if coord == env.r1_pos:
        return "R1"
    if coord == env.r2_pos:
        return "R2"
    return "  "


def _render_table(env: GridWorld, cell_fn: Callable[[Coord], str]) -> str:
    """Draw a boxed grid with column/row indices, using cell_fn for contents."""
    cells: List[List[str]] = [
        [cell_fn((r, c)) for c in range(env.cols)] for r in range(env.rows)
    ]
    width = max(len(cell) for row in cells for cell in row)
    width = max(width, len(str(env.cols - 1)))
    label_w = len(str(env.rows - 1))

    pad = " " * (label_w + 1)
    bar = "─" * (width + 2)

    def border(left: str, mid: str, right: str) -> str:
        return pad + left + mid.join([bar] * env.cols) + right

    header = pad + " " + " ".join(f"{c:^{width + 2}}" for c in range(env.cols))

    out = [header, border("┌", "┬", "┐")]
    for r, row in enumerate(cells):
        body = "│".join(f" {cell:^{width}} " for cell in row)
        out.append(f"{r:>{label_w}} │{body}│")
        out.append(border("├", "┼", "┤") if r < env.rows - 1 else border("└", "┴", "┘"))
    return "\n".join(out)


def format_value_grid(env: GridWorld, values: ValueFunction) -> str:
    def cell(coord: Coord) -> str:
        return f"{_tag(env, coord)} {values[coord]:7.2f}"

    return _render_table(env, cell)


def format_policy_grid(env: GridWorld, policy: Policy) -> str:
    def cell(coord: Coord) -> str:
        act = policy[coord]
        return f"{_tag(env, coord)} {ACTION_SYMBOLS.get(act, act)}"

    legend = "Legend: " + "  ".join(f"{s} {a}" for a, s in ACTION_SYMBOLS.items())
    return _render_table(env, cell) + "\n" + legend