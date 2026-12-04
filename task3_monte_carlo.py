"""Task 3: first-visit Monte Carlo control and fresh-episode evaluation."""

import numpy as np

from market import (
    BITS,
    FEASIBLE,
    GAMMA,
    GRID,
    HIGH,
    LOW,
    NAMES,
    NEXT,
    PAIRS,
    REWARDS,
    START,
    UP,
    evaluate,
    known_model,
    policy_matrix,
    plt,
)
from task2_policy_iteration import policy_iteration

RUNS = [(None, 68321), (0.05, 68322), (0.20, 68323)]
CHECKPOINTS = [100, 500, 2000, 10000, 30000]
TEST_EPISODES = 10000
TEST_EPSILON = 0.20
TEST_SEEDS = [68324, 68325]
PILOT_SEED = 68320
ACTIONS = [np.flatnonzero(row) for row in FEASIBLE]


def episode(rng, greedy, epsilon, exploring_start=False):
    if exploring_start:
        state, first_action = PAIRS[rng.integers(len(PAIRS))]
    else:
        state, first_action = START, None

    trajectory = []
    while state < LOW:
        if first_action is not None:
            action = first_action
            first_action = None
        elif epsilon and rng.random() < epsilon:
            choices = ACTIONS[state]
            action = choices[rng.integers(len(choices))]
        else:
            action = greedy[state]

        outcome = (rng.random(len(UP)) < UP) @ BITS
        trajectory.append((state, action, REWARDS[state, action, outcome]))
        state = NEXT[state, action, outcome]

    return trajectory, state


def train(epsilon, seed, model, benchmark):
    rng = np.random.default_rng(seed)
    q = np.zeros(FEASIBLE.shape)
    counts = np.zeros(FEASIBLE.shape, dtype=int)
    greedy = np.zeros(len(GRID), dtype=int)
    gaps, choices = [], []

    for n in range(1, CHECKPOINTS[-1] + 1):
        trajectory, _ = episode(
            rng, greedy, epsilon, exploring_start=epsilon is None
        )

        # Traversing backward leaves the return from the first visit to each pair.
        first_returns = {}
        total = 0.0
        for state, action, reward in reversed(trajectory):
            total = reward + GAMMA * total
            first_returns[state, action] = total

        for (state, action), total in first_returns.items():
            counts[state, action] += 1
            q[state, action] += (total - q[state, action]) / counts[state, action]

        for state in {state for state, _ in first_returns}:
            feasible_actions = ACTIONS[state]
            greedy[state] = feasible_actions[q[state, feasible_actions].argmax()]

        if n in CHECKPOINTS:
            policy = policy_matrix(greedy, epsilon or 0.0)
            value = evaluate(policy, *model)[START]
            gaps.append(benchmark - value)
            choices.append(NAMES[greedy[START]])

    return greedy, gaps, choices


def test(greedy, epsilon, seed):
    rng = np.random.default_rng(seed)
    lengths, exits = [], []

    for _ in range(TEST_EPISODES):
        trajectory, terminal = episode(rng, greedy, epsilon)
        lengths.append(len(trajectory))
        exits.append(terminal)

    exits = np.array(exits)
    return np.mean(exits == LOW), np.mean(exits == HIGH), np.mean(lengths)


if __name__ == "__main__":
    pilot = np.random.default_rng(PILOT_SEED)
    initial_greedy = np.zeros(len(GRID), dtype=int)
    lengths = [
        len(episode(pilot, initial_greedy, TEST_EPSILON)[0])
        for _ in range(500)
    ]
    print(f"Pilot mean weeks={np.mean(lengths):.3f}; max={max(lengths)}")

    model = known_model()
    benchmark = policy_iteration(*model)[0][START]
    curves = []

    for epsilon, seed in RUNS:
        name = "Exploring starts" if epsilon is None else f"epsilon={epsilon:.2f}"
        print(f"\nTraining {name} ({CHECKPOINTS[-1]:,} episodes)...", flush=True)

        greedy, gaps, choices = train(epsilon, seed, model, benchmark)
        curves.append((name, gaps))

        print("Gaps:", [round(float(gap), 9) for gap in gaps])
        print("Greedy choices at x0:", [str(choice) for choice in choices])

        if epsilon is None or epsilon == TEST_EPSILON:
            seed_index = int(epsilon is not None)
            low, high, mean_weeks = test(greedy, epsilon, TEST_SEEDS[seed_index])
            print(f"Fresh test: low={low:.4f}, high={high:.4f}, mean weeks={mean_weeks:.2f}")
            print("Final greedy choices:", "".join(NAMES[greedy]))

    # Switch to an interactive backend after the calculations finish.
    plt.switch_backend("TkAgg")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")

    for (name, gaps), marker in zip(curves, ("o", "s", "^")):
        ax.plot(CHECKPOINTS, gaps, marker=marker, label=name, markersize=5)

    ax.set(
        xscale="log",
        xlabel="Training episodes",
        ylabel=r"$v^*(x_0)-v_{\pi_n}(x_0)$",
    )
    ax.legend()
    ax.grid(alpha=0.25)

    plt.show()