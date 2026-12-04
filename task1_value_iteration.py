"""Task 1: synchronous value iteration."""

import numpy as np

from market import GRID, NAMES, START, action_values, known_model, plt

ETA = 1e-11


def value_iteration(rewards, transitions):
    values = np.zeros(len(GRID))
    history = [values[START]]

    while True:
        updated = action_values(rewards, transitions, values).max(axis=1)
        change = np.max(np.abs(updated - values))

        values = updated
        history.append(values[START])

        if change <= ETA:
            break

    greedy = action_values(rewards, transitions, values).argmax(axis=1)
    return values, greedy, history


if __name__ == "__main__":
    values, greedy, history = value_iteration(*known_model())

    print(
        f"Sweeps={len(history) - 1}; "
        f"value={values[START]:.12f}; "
        f"portfolio={NAMES[greedy[START]]}"
    )

    # market.py defaults to Agg. Switch to TkAgg before creating the figure.
    plt.switch_backend("TkAgg")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(range(len(history)), history, color="#174778")
    ax.set(xlabel="Sweep k", ylabel=r"$v_k(x_0)$")
    ax.grid(alpha=0.25)

    plt.show()