from .base import BaseRLSolver, Policy, ValueFunction
from typing import Optional, Tuple
import random
from gridworld import GridWorld


class PolicyIterationSolver(BaseRLSolver):
    """Policy Iteration (Bonus 2.1) for the 5x5 stochastic GridWorld.

    Alternates two phases until the policy stops changing:
      1. Policy Evaluation: compute V^pi for the current policy by repeated
         synchronous Bellman-expectation sweeps.
      2. Policy Improvement: act greedily with respect to V^pi.

    The initial policy is random (drawn from ``self.rng``), as the assignment
    requires. The RNG is seeded in ``__init__`` so every run is reproducible.
    """

    # Two actions whose Q-values differ by less than this are treated as tied.
    # It is far above floating-point noise (~1e-12) and far below any real
    # difference between actions in this MDP.
    TIE_TOL = 1e-6

    # Safety cap on evaluation sweeps per policy. With gamma = 0.95 evaluation
    # converges in a few hundred sweeps, so this is never reached in practice.
    MAX_EVAL_SWEEPS = 100_000

    def __init__(self, env: GridWorld, seed: Optional[int] = 42) -> None:
        super().__init__(env)
        self.rng = random.Random(seed)
        # Random starting policy of the most recent solve(); kept for inspection only.
        self.initial_policy: Policy = {}

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _random_policy(self) -> Policy:
        """Build a random *valid* policy.

        Non-terminal states get a uniformly random action from
        ``possible_actions`` (so wall-facing moves are never chosen); terminal
        states (R1, R2) always get "Exit".
        """
        policy: Policy = {}
        for state in self.env.all_states():
            if self.env.is_terminal(state):
                policy[state] = "Exit"
            else:
                policy[state] = self.rng.choice(self.env.possible_actions(state))
        return policy

    def _evaluate_policy(
        self, policy: Policy, values: ValueFunction, eval_tol: float
    ) -> ValueFunction:
        """Iterative Policy Evaluation with synchronous (two-buffer) updates.

        Every sweep reads only from the previous sweep's ``values`` and writes
        into a separate ``new_values``, so the result does not depend on state
        ordering (a true Bellman-expectation backup, not Gauss-Seidel).

        Terminal states are never passed to ``q_value``: their value is pinned
        to the terminal reward (V(R1)=R1, V(R2)=R2), as the assignment states.
        ``values`` is used as a warm start (the previous policy's values); this
        is valid because evaluation is a gamma-contraction and converges from
        any start, and it needs far fewer sweeps than starting from zero.
        """
        env = self.env
        states = env.all_states()
        for _ in range(self.MAX_EVAL_SWEEPS):
            new_values: ValueFunction = {}
            delta = 0.0
            for state in states:
                if env.is_terminal(state):
                    new_values[state] = env.reward_for_state(state)  # fixed guard
                else:
                    new_values[state] = self.q_value(values, state, policy[state])
                delta = max(delta, abs(new_values[state] - values[state]))
            values = new_values  # swap buffers
            if delta < eval_tol:
                break
        return values

    def _improve_policy(
        self, policy: Policy, values: ValueFunction, tie_tol: float
    ) -> bool:
        """Greedy Policy Improvement, in place. Returns True if the policy is stable.

        Tie-breaking: the current action is replaced only if another action's
        Q-value is better by MORE than ``tie_tol``. Without this, floating-point
        residuals could make two truly tied actions swap back and forth forever,
        so the loop would never detect stability.
        """
        stable = True
        for state in self.env.all_states():
            if self.env.is_terminal(state):
                continue  # "Exit" is the only action; never call q_value here
            actions = self.env.possible_actions(state)
            q = {a: self.q_value(values, state, a) for a in actions}
            best_action = max(actions, key=q.__getitem__)
            if q[best_action] > q[policy[state]] + tie_tol:
                policy[state] = best_action
                stable = False
        return stable

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def solve(
        self, theta: float = 1e-8, max_policy_iters: int = 200
    ) -> Tuple[ValueFunction, ValueFunction, Policy, int]:
        """Run Policy Iteration from a random policy.

        Args:
            theta: Convergence threshold for policy evaluation.
            max_policy_iters: Cap on outer (evaluation + improvement) cycles.

        Returns:
            (initial_values, optimal_values, optimal_policy, iterations), where
            ``iterations`` counts outer evaluation + improvement cycles,
            including the final cycle that confirms the policy is stable.
        """
        tie_tol = self.TIE_TOL
        # Evaluation must be tighter than tie_tol: the value error after
        # stopping is at most about gamma/(1-gamma) * delta, so this keeps
        # evaluation noise well below the tie tolerance used in improvement.
        eval_tol = min(theta, tie_tol * 1e-2)

        # V_0 from a fresh reset, so earlier runs on the same env cannot leak.
        # reset_values() returns a copy; we evaluate on a separate copy so the
        # returned initial_values is never mutated.
        initial_values = self.env.reset_values()
        values: ValueFunction = dict(initial_values)

        policy = self._random_policy()
        self.initial_policy = dict(policy)  # quiet copy; no printing

        iterations = 0
        while iterations < max_policy_iters:
            iterations += 1
            values = self._evaluate_policy(policy, values, eval_tol)
            if self._improve_policy(policy, values, tie_tol):
                break  # policy stable => optimal

        return initial_values, values, policy, iterations