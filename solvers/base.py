from __future__ import annotations
from typing import Dict, Tuple
from gridworld import Coord, GridWorld
from abc import ABC, abstractmethod

# Used for type-casting
Policy = Dict[Coord, str]

ValueFunction = Dict[Coord, float]

class BaseRLSolver(ABC):
    # Base class providing shared Q-value calculation and greedy policy extraction

    def __init__(self, env: GridWorld) -> None:
        # Bind the solver to a GridWorld environment instance
        self.env = env

    def q_value(self, values: ValueFunction, state: Coord, action: str) -> float:
        # Compute expected return Q(s, a) under the current value function.
        total = 0.0
        for prob, nxt, reward in self.env.transition_distribution(state, action):
            total += prob * (reward + self.env.gamma * values[nxt])
        return total

    def extract_greedy_policy(self, values: ValueFunction) -> Policy:
        # Compute the greedy action argmax_a Q(s, a) over possible_actions(s) for each state
        policy: Policy = {}
        for state in self.env.all_states():
            if self.env.is_terminal(state):
                policy[state] = "Exit"
                continue
            policy[state] = max(
                self.env.possible_actions(state),
                key=lambda a: self.q_value(values, state, a),
            )
        return policy

    @abstractmethod
    def solve(self, theta: float = 1e-8, max_iterations: int = 2000) -> Tuple[ValueFunction, ValueFunction, Policy, int]:
        pass
