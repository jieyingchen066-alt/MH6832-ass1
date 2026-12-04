"""Shared portfolio MDP. Integer cents make the exit and projection exact."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

L, X0, H = 35, 50, 66
ALPHA, GAMMA = 0.02, 0.95
GRID = np.arange(L, H)
START = X0 - L
LOW, HIGH = len(GRID), len(GRID) + 1
UP = np.arange(45, 65, 2) / 100
UP_PERCENT, DOWN_PERCENT = 12, -8
DOLLARS_PER_STOCK = np.array([2, 4, 6])
NAMES = np.array(["A", "B", "C"])
BITS = 2 ** np.arange(len(UP))
OUTCOMES = (np.arange(2 ** len(UP))[:, None] & BITS) != 0
FEASIBLE = GRID[:, None] >= len(UP) * DOLLARS_PER_STOCK
PAIRS = np.argwhere(FEASIBLE)

returns_percent = np.where(OUTCOMES, UP_PERCENT, DOWN_PERCENT)
profit_cents = DOLLARS_PER_STOCK[:, None] * returns_percent.sum(axis=1)
WEALTH_CENTS = 100 * GRID[:, None, None] + profit_cents
REWARDS = -np.expm1(-ALPHA * WEALTH_CENTS / 100)
NEXT = np.where(
    WEALTH_CENTS < 100 * L, LOW,
    np.where(WEALTH_CENTS >= 100 * H, HIGH, WEALTH_CENTS // 100 - L),
)


def known_model():
    """Expected one-week rewards and transitions to nonterminal states."""
    weights = np.prod(np.where(OUTCOMES, UP, 1 - UP), axis=1)
    transitions = np.zeros((*FEASIBLE.shape, len(GRID)))
    for state, action in PAIRS:
        transitions[state, action] = np.bincount(
            NEXT[state, action], weights=weights, minlength=HIGH + 1
        )[:len(GRID)]
    return REWARDS @ weights, transitions


def action_values(rewards, transitions, values):
    return np.where(FEASIBLE, rewards + GAMMA * (transitions @ values), -np.inf)


def evaluate(policy, rewards, transitions):
    """Evaluate a frozen policy matrix with one row per wealth state."""
    reward = (policy * rewards).sum(axis=1)
    transition = np.einsum("sa,sat->st", policy, transitions)
    values = np.linalg.solve(np.eye(len(GRID)) - GAMMA * transition, reward)
    assert np.max(np.abs(values - reward - GAMMA * (transition @ values))) < 1e-12
    return values


def policy_matrix(greedy, epsilon=0.0):
    exploration = FEASIBLE / FEASIBLE.sum(axis=1, keepdims=True)
    return (1 - epsilon) * np.eye(len(NAMES))[greedy] + epsilon * exploration


def save_plot(fig, filename):
    output = Path("results")
    output.mkdir(exist_ok=True)
    fig.savefig(output / filename, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
