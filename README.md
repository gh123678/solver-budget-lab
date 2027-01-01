# Solver Budget Lab

[中文说明](README.zh-CN.md) · [Experiment design](docs/experiment.md) · [Transfer protocol](docs/protocol.md) · [Test data](results/)

**[OptiAgent v0.13.0](OptiAgent/)** runs a mixed batch of scheduling, knapsack and traveling salesman problems. A local model learns which task is likely to benefit from another attempt. The learning loop compares alternatives on new batches and keeps each checkpoint for replay. Large routes use local cost patterns to choose and reconnect edges. Under a tight time limit, the solver reserves time for unvisited tasks and tries to shorten a few long edges. Knapsack exchanges use sorted weights to find a partner without storing every pair. To watch it solve nine examples offline, run `cd OptiAgent` and then `python -B -m optiagent demo --trace`. Run the original experiments below from the repository root.

**Ten scheduling tasks, fifteen attempts. Which task should get the next algorithm?**

This offline Python project allocates a fixed number of trials or a wall-clock budget across ten tasks. It tests a candidate, validates its answers and keeps the best method for each task. Separate evaluators measure performance on unseen scheduling and 0/1 knapsack instances.

![Under a trial cap, trying search first leads on knapsack. Under a short time limit, density first leads on this machine.](results/budget.svg)

## Run a comparison

Use Python 3.11+ from the repository root. The core package has no third-party dependencies. All examples run offline.

```bash
python -m solverlab --family knapsack --budget 15 --calibrated
python -m solverlab --family knapsack --trace layered --budget 15
python -m solverlab.timing --family knapsack --budget-us 400 --out runs/clock.json
python -m solverlab.timing --replay runs/clock.json
python -m unittest discover -s tests -v
```

The two columns use different seed ranges. The [order control](results/order.json) uses 100 seeds from 3000. The [timing sweep](results/timing.json) uses five repeats on 40 seeds from 4000. The first three strategies begin in input order. Density first and search first change the initial solver and use round robin. Fixed-trial comparisons reuse deterministic evaluations across policies within a seed. Timed runs execute candidates anew.

The deadline applies to selection, solving and validation on development inputs. A call already running can finish late. Its result is discarded. Shared preparation and held-out scoring are timed separately. Use `--reserve-us` to stop starting attempts near the deadline. Clock replay checks decisions and scores using recorded timestamps. It cannot reproduce machine speed.

### Verify the saved experiments

```bash
python -m solverlab.transfer --check results/transfer.json
python -m solverlab.controls --check results/order.json
python -m solverlab.timing --replay results/replay.json
python -m solverlab.controls --clock-dir runs/sweep --out runs/timing.json
```

The first command checks both families on 200 paired seeds each. The optional calibrated policy uses 600 historical scheduling development trials. The final command runs a new 6,000-run timing sweep and verifies the traces. Use unused output names to preserve earlier runs.

## Original scheduling benchmark

![Adaptive search gained 2.45 percentage points over round robin at 15 trials and lost 0.15 at 20 trials](results/comparison.svg)

At **15 trials**, prioritizing the weakest tasks beat round robin on 79 of 80 fresh seeds. At **20 trials**, the mean advantage disappeared. Some tasks received a third method before others got a second. Enforcing one pass per method eliminated this trade-off at 20 trials by construction.

### Reproduce the original runs

```bash
python -m solverlab --budget 15
python -m solverlab --trace adaptive --budget 20
python -m unittest discover -s tests -v
```

A trial evaluates one scheduling method on four development instances for one task. The command above uses the initial 20 seeds. To reproduce the **80 fresh seeds** in the table and chart, run

```bash
python -m solverlab --start 20 --seeds 80 --check results/replication.json
python -m solverlab.figure
```

The trace shows every attempted method, its development score, whether it replaced the incumbent, and which method survived. In the default trace at step 16, the second method fails to improve task 3. The workflow keeps its first method and tries another one at step 17.

### Results

Each value is the mean of the ratio of optimal to achieved makespan on held-out workloads, multiplied by 100. An unsolved task contributes zero. Higher is better. Computation time and model cost are separate research questions.

| Trials | Serial | Round robin | Adaptive | Layered |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 38.95 | 90.34 | 90.34 | 90.34 |
| 12 | 39.79 | 91.81 | 93.95 | 93.95 |
| 15 | 49.74 | 94.13 | 96.58 | 96.59 |
| 20 | 69.53 | 98.29 | 98.14 | 98.29 |
| 25 | 88.60 | 98.90 | 99.09 | 99.11 |
| 30 | 99.51 | 99.51 | 99.51 | 99.51 |

- **Serial** exhausts all three methods on a task before starting the next one.
- **Round robin** tries one method per task per pass, in a fixed queue order.
- **Adaptive** covers every task once and then prioritizes the weakest current development score.
- **Layered** gives priority to tasks with the fewest attempts, then to weaker scores within each pass.

Coverage explains much of the difference at low budgets. At 10 trials, serial covers 4 of 10 tasks and reaches 97.39 on those four. Round robin covers all ten and scores 90.34. The 15- and 20-trial comparisons between adaptive and round robin are particularly useful because both already cover every task.

## Inspect the decisions

| What to inspect | File |
| --- | --- |
| Which task receives the next attempt and when to keep an incumbent | [workflow.py](solverlab/workflow.py) |
| Three scheduling algorithms, an assignment validator and a small exact reference | [scheduling.py](solverlab/scheduling.py) |
| Independent development and test streams, paired comparisons | [experiment.py](solverlab/experiment.py) |
| Exactness checks, failure handling and selection tests | [tests](tests/) |
| How to extend this experiment into an agent workflow | [Research plan](docs/roadmap.md) |

The supplied candidates are local Python functions. There is no autonomous code generator or live competition integration. All workloads are synthetic. The benchmark measures these task distributions and candidate portfolios only.

The implementation and documentation were developed with AI coding assistance. All reported numbers can be regenerated locally.
