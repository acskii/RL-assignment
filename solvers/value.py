from __future__ import annotations

from typing import Tuple

from .base import BaseRLSolver, Policy, ValueFunction


class ValueIterationSolver(BaseRLSolver):
    """Solve a GridWorld MDP with synchronous value iteration."""

    def solve(
        self, theta: float = 1e-8, max_iterations: int = 2000
    ) -> Tuple[ValueFunction, ValueFunction, Policy, int]:
        """Return initial values, converged values, greedy policy, and sweeps.

        Each sweep applies the Bellman optimality backup to every non-terminal
        state using only values from the preceding sweep. Terminal values stay
        pinned to their configured rewards.
        """
        if theta < 0:
            raise ValueError("theta must be non-negative")
        if max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")

        env = self.env
        initial_values = env.reset_values()
        values: ValueFunction = dict(initial_values)
        states = env.all_states()
        iterations = 0

        while iterations < max_iterations:
            new_values: ValueFunction = {}
            delta = 0.0

            for state in states:
                if env.is_terminal(state):
                    new_values[state] = env.reward_for_state(state)
                else:
                    new_values[state] = max(
                        self.q_value(values, state, action)
                        for action in env.possible_actions(state)
                    )
                delta = max(delta, abs(new_values[state] - values[state]))

            values = new_values
            iterations += 1
            if delta < theta:
                break

        policy: Policy = self.extract_greedy_policy(values)
        return initial_values, values, policy, iterations
