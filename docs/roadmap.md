# From solver selection to an agent workflow

[Project overview](../README.md)

The current release evaluates predefined Python methods for one synthetic problem family. The scheduler, validator, development trace and holdout experiment are implemented. The following changes are research proposals.

## 1. Measure actual work

Log wall-clock time separately for generating, checking and evaluating a candidate. Compare policies with a time budget as well as a fixed count of trials. Include timeouts, failed trials and the minimum remaining time needed to produce a usable solution.

**Acceptance test** — A replay can reconstruct both the number of attempts and the elapsed budget for every decision. Repeated timing runs report variation across runs.

## 2. Exchange complete candidates

Add a proposal interface for an offline generator or an explicitly enabled model. Pass the best complete candidate, a concise failure report and the remaining budget. Check the returned structure before execution. When source is too large, split at complete function boundaries and test reassembly.

**Acceptance test** — A deliberately oversized program keeps its entry point during a round trip. A worse or invalid successor cannot erase the last validated solution. An unreviewed generated program never runs directly on the host.

## 3. Check transfer

Evaluate on a second independently generated problem family. Specify the test seeds, budget levels and primary metric before running the comparison. Record where a scheduler loses as well as where it wins.

**Acceptance test** — The scheduling policy never sees the holdout inputs, exact references or scores during development. The report distinguishes coverage, quality on covered tasks, compute cost and total performance.

## 4. Compare one planner with several proposers

Only after the earlier checks, compare a single proposal process with several specialized ones under equal cost. Keep a run manifest with version identifiers, settings, failure categories and selection decisions. Use an independent validator for each family.

**Acceptance test** — Another reader can reproduce the selection from the manifest without any account credentials. Report model expenses separately from solver CPU time.
