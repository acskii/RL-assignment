from __future__ import annotations
from typing import Dict, List, Tuple

Coord = Tuple[int, int]
Policy = Dict[Coord, str]
ValueFunction = Dict[Coord, float]

DEFAULT_REWARDS = (
            (0.0, 1.0, 0.0, -1.0, 0.0),
            (2.0, 1.0, 0.0, -1.0, -2.0),
            (2.0, 1.0, 0.0, -1.0, -2.0),
            (2.0, 1.0, 0.0, -1.0, -2.0),
            (2.0, 1.0, 0.0, -1.0, -2.0),
        )

class GridWorld:
    # 5x5 stochastic GridWorld MDP with terminal states R1 and R2 and per-state rewards.
    # Rewards are copied from assignment as-is

    ACTIONS = ("Up", "Down", "Left", "Right")
    DELTAS = {
        "Up": (-1, 0),
        "Down": (1, 0),
        "Left": (0, -1),
        "Right": (0, 1),
    }

    def __init__(self, r1_pos: Coord = (0, 0), r2_pos: Coord = (0, 4), r1_reward: float = 100.0, r2_reward: float = 110.0, gamma: float = 0.95,
        rows: int = 5, cols: int = 5, step_rewards = DEFAULT_REWARDS,
    ) -> None:
        # Sets terminal positions/rewards, discount factor, grid size, leaving rewards per cell
        # initializes non-terminal values to 0.0 while fixing V(R1)=R1 and V(R2)=R2.
        self.r1_pos = r1_pos
        self.r2_pos = r2_pos
        self.r1_reward = r1_reward
        self.r2_reward = r2_reward
        self.gamma = gamma
        self.rows = rows
        self.cols = cols
        self.step_rewards = step_rewards
        self.values = self._build_initial_values()

    def _build_initial_values(self) -> ValueFunction:
        # Construct the initial state value function V_0 for every coordinate in the grid
        init_vals: ValueFunction = {}
        for coord in self.all_states():
            if coord == self.r1_pos:
                init_vals[coord] = self.r1_reward
            elif coord == self.r2_pos:
                init_vals[coord] = self.r2_reward
            else:
                init_vals[coord] = 0.0
        return init_vals

    def reset_values(self) -> ValueFunction:
        # Reset and return a fresh copy of the initial state value dictionary.
        # returns a shallow copy.
        self.values = self._build_initial_values()
        return dict(self.values)

    def all_states(self) -> List[Coord]:
        # Return all (row, col) coordinates in the grid in row-major order
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def is_terminal(self, state: Coord) -> bool:
        # Check whether a given state is one of the terminal states
        return state in (self.r1_pos, self.r2_pos)

    def reward_for_state(self, state: Coord) -> float:
        # Return the reward associated with a state
        if state == self.r1_pos: return self.r1_reward
        if state == self.r2_pos: return self.r2_reward
        return float(self.step_rewards[state[0]][state[1]])

    def _is_within_bounds(self, coord: Coord) -> bool:
        # Check whether a cell lies inside the outer boundaries of the grid
        return 0 <= coord[0] < self.rows and 0 <= coord[1] < self.cols

    def possible_actions(self, state: Coord) -> List[str]:
        # Return only valid actions from state, disallowing moves into edges
        # Returns ["Exit"] for terminal states; for non-terminal states, keeps only
        # actions whose target coordinate stays within grid bounds

        if self.is_terminal(state):
            return ["Exit"]

        valid: List[str] = []
        for action in self.ACTIONS:
            dr, dc = self.DELTAS[action]
            candidate = (state[0] + dr, state[1] + dc)
            if self._is_within_bounds(candidate):
                valid.append(action)
        return valid

    def transition_distribution(self, state: Coord, action: str) -> List[Tuple[float, Coord, float]]:
        # Compute (probability, next_state, reward) transitions for a state and action.
        if self.is_terminal(state):
            return [(1.0, state, self.reward_for_state(state))]

        if action not in self.DELTAS:
            raise ValueError(f"Unknown action '{action}' for state {state}.")

        leaving_reward = self.reward_for_state(state)
        outcomes: Dict[Coord, float] = {}

        for candidate_dir in self.ACTIONS:
            prob = 0.70 if candidate_dir == action else 0.10
            dr, dc = self.DELTAS[candidate_dir]
            nxt = (state[0] + dr, state[1] + dc)
            if not self._is_within_bounds(nxt):
                nxt = state
            outcomes[nxt] = outcomes.get(nxt, 0.0) + prob

        return [(prob, nxt, leaving_reward) for nxt, prob in outcomes.items()]