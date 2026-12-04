# MH6832 Assignment 1 — Portfolio optimization in a binomial market

This project compares value iteration, policy iteration, and first-visit Monte Carlo control on the same synthetic portfolio optimization problem. The three scripts share the market and wealth model in `market.py`.

## Setup

Use Python 3.12. The numerical results were verified with Python 3.12.16. The dependencies are NumPy and Matplotlib. The scripts display figures using Matplotlib's `TkAgg` backend, which requires Tk support and a graphical desktop.


## Reproduce each task

Run each command from the repository root with the environment activated. Each command can be run on its own. The scripts require no external input data or cached results.

| Task | Command | Figure displayed | Terminal output |
|---|---|---|---|
| 1. Value iteration | `python task1_value_iteration.py` | Figure 1, value at the initial wealth by sweep | Sweep count, final value, and greedy portfolio |
| 2. Policy iteration | `python task2_policy_iteration.py` | Figure 2, value at the initial wealth by policy round | Policy-round values, agreement check against Task 1, and portfolio choices for Table 1 |
| 3. First-visit Monte Carlo control | `python task3_monte_carlo.py` | Figure 3, optimality gap by training checkpoint | Pilot episode lengths, checkpoint gaps and greedy portfolios, and fresh-episode results for Table 2 |

Close the figure window to return to the terminal prompt. Task 3 opens its figure after all three training runs and both fresh-episode tests finish. Figure files are saved manually using the plot window's Save button.

### Expected results

- Task 1: 342 sweeps, final value approximately `12.951604`, and greedy portfolio B at the initial wealth.
- Task 2: Policy-round values approximately `12.857648128821` and `12.951603998748`. The maximum value difference from Task 1 is approximately `1.08e-10`, with identical greedy portfolio choices. Table 1 uses wealth levels 35, 40, 50, 60, and 65.
- Task 3: At 30,000 training episodes, the optimality gaps are approximately `0.008339003` for exploring starts, `0.127807274` for epsilon = 0.05, and `0.427807754` for epsilon = 0.20. The Table 2 fresh-episode results, listed as lower-exit fraction, upper-exit fraction, and mean weeks, are `(0.0000, 1.0000, 96.93)` for the greedy policy learned with exploring starts and `(0.0001, 0.9999, 75.18)` for epsilon = 0.20.

## Market and methods

- `market.py` defines the ten-stock synthetic market, the wealth grid, three portfolios with equal dollar allocations across stocks, and the wealth transition. Integer cents are used for exit checks and downward projection to the dollar grid. Utility uses pre-projection wealth.
- Task 1 applies synchronous Bellman optimality updates with a stopping tolerance of `1e-11` and zero continuation value at terminal states.
- Task 2 starts with portfolio A at every wealth level. It evaluates each policy by solving a linear system, then improves it until the policy is stable. It retains the current action if it is within `1e-12` of the best action value and checks agreement with Task 1 across the wealth grid to `1e-8`.
- Task 3 samples independent stock moves and updates action values using the first visit to each state-action pair in an episode. Each run starts with zero action values and breaks ties in portfolio order A, B, C among feasible actions. Exploring starts samples uniformly from feasible state-action pairs. Both epsilon-greedy runs start at wealth 50 and use fixed exploration rates of 0.05 and 0.20.
- Task 3 settings: Training seeds are `68321`, `68322`, and `68323` for exploring starts, epsilon = 0.05, and epsilon = 0.20, respectively. Checkpoints are 100, 500, 2,000, 10,000, and 30,000 episodes. Frozen policies are evaluated under the exact market model, with exploration retained for the epsilon-greedy policies. Table 2 uses 10,000 fresh episodes for each of the two tested policies, with seeds `68324` and `68325`, respectively. The 500-episode pilot uses seed `68320`.