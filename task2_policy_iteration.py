"""Task 2: policy iteration with linear-system policy evaluation."""

import numpy as np

from market import (
    GRID,
    NAMES,
    START,
    action_values,
    evaluate,
    known_model,
    policy_matrix,
    plt,
)
from task1_value_iteration import value_iteration

TIE_TOL = 1e-12
AGREEMENT_TOL = 1e-8
TABLE_WEALTH = [35, 40, 50, 60, 65]


def policy_iteration(rewards, transitions):
    greedy = np.zeros(len(GRID), dtype=int)
    policies = []
    history = []

    while True:
        policies.append(greedy.copy())
        values = evaluate(policy_matrix(greedy), rewards, transitions)
        history.append(values[START])

        scores = action_values(rewards, transitions, values)
        improved = scores.argmax(axis=1)

        current_scores = scores[np.arange(len(GRID)), greedy]
        keep = scores.max(axis=1) - current_scores <= TIE_TOL
        improved[keep] = greedy[keep]

        if np.array_equal(improved, greedy):
            return values, policies, history

        greedy = improved


if __name__ == "__main__":
    model = known_model()
    values, policies, history = policy_iteration(*model)

    vi_values, vi_greedy, _ = value_iteration(*model)
    error = np.max(np.abs(values - vi_values))
    assert error < AGREEMENT_TOL, f"Value difference exceeds tolerance: {error:.3g}"

    differences = GRID[vi_greedy != policies[-1]]
    print("Policy round values:", [round(float(value), 12) for value in history])
    print(f"Max value difference: {error:.3g}")
    print(f"Policy differences at: {differences}")

    initial_policy = policies[0]
    first_improved_policy = policies[1] if len(policies) > 1 else initial_policy
    final_policy = policies[-1]

    print(f"\n{'Wealth':>6}  {'Initial':>7}  {'First improvement':>17}  {'Final':>5}")
    for wealth in TABLE_WEALTH:
        index = wealth - GRID[0]
        initial = NAMES[initial_policy[index]]
        first = NAMES[first_improved_policy[index]]
        final = NAMES[final_policy[index]]
        print(f"{wealth:>6}  {initial:>7}  {first:>17}  {final:>5}")

    # Switch from the non-interactive Agg backend before creating the figure.
    plt.switch_backend("TkAgg")

    rounds = range(len(history))
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(rounds, history, "o-", color="#174778")
    ax.set(
        xticks=list(rounds),
        xlabel="Policy round j",
        ylabel=r"$v_{\pi_j}(x_0)$",
    )
    ax.grid(alpha=0.25)

    plt.show()