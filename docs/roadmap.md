# From solver selection to an agent workflow

[Project overview](../README.md)

The current release evaluates local Python functions on scheduling and 0/1 knapsack tasks. The remaining work concerns candidate generation and comparing independent proposers.

## 1. Measure actual work · implemented

The [timing runner](../solverlab/timing.py) measures selection, solver execution, validation and held-out evaluation. It has a cooperative deadline and a configurable reserve. The [recorded example](../results/replay.json) can be checked offline.

**Acceptance test** — A replay can reconstruct both the number of attempts and the elapsed budget for every decision. Repeated timing runs report variation across runs.

## 2. Exchange complete candidates

Add a proposal interface for an offline generator or an explicitly enabled model. Pass the best complete candidate, a concise failure report and the remaining budget. Check the returned structure before execution. When source is too large, split at complete function boundaries and test reassembly.

**Acceptance test** — A deliberately oversized program keeps its entry point during a round trip. A worse or invalid successor cannot erase the last validated solution. An unreviewed generated program never runs directly on the host.

## 3. Check transfer · implemented

The [protocol](protocol.md) defines the seeds, budgets and primary comparison. The [paired results](../results/transfer.json) include wins, ties and losses for both families.

**Acceptance test** — The scheduling policy never sees the holdout inputs, exact references or scores during development. The report distinguishes coverage, quality on covered tasks, compute cost and total performance.

## 4. Compare one planner with several proposers

Only after the earlier checks, compare a single proposal process with several specialized ones under equal cost. Keep a run manifest with version identifiers, settings, failure categories and selection decisions. Use an independent validator for each family.

**Acceptance test** — Another reader can reproduce the selection from the manifest without any account credentials. Report model expenses separately from solver CPU time.
