from __future__ import annotations
from typing import List, Tuple
from formatter import format_policy_grid, format_value_grid
from gridworld import GridWorld
from solvers.policy import PolicyIterationSolver
from solvers.value import ValueIterationSolver

CASES: List[Tuple[float, float]] = [
    (100.0, 110.0),
    (10.0, 100.0),
    (1.0, 10.0),
    (10.0, 15.0),
]


def run_all_cases():
    gamma = 0.95

    for idx, (r1, r2) in enumerate(CASES, start=1):
        env = GridWorld(r1_reward=r1, r2_reward=r2, gamma=gamma)
        vi_solver = ValueIterationSolver(env)
        pi_solver = PolicyIterationSolver(env, seed=42)

        k0_vals, vi_vals, vi_policy, vi_iter = vi_solver.solve()
        _, pi_vals, pi_policy, pi_iter = pi_solver.solve()

        print(f"Case {idx}: R1={r1}, R2={r2}")
        print("k = 0:")
        print(format_value_grid(env, k0_vals))

        print(f"\nValue Iteration k = {vi_iter}")
        print(format_value_grid(env, vi_vals))
        print(format_policy_grid(env, vi_policy))

        print(f"\nPolicy Iteration k = {pi_iter}")
        print(format_value_grid(env, pi_vals))
        print(format_policy_grid(env, pi_policy))
        print()


if __name__ == "__main__":
    run_all_cases()