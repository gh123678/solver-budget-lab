# Solver Budget Lab

[中文说明](README.zh-CN.md) · [Experiment design](docs/experiment.md) · [Raw results](results/replication.json)

**Ten scheduling tasks, fifteen attempts. Which task should get the next algorithm?**

This offline Python experiment compares four ways to spend a limited number of solver trials. The scheduler has a simple job. Choose a task, test its next algorithm, validate every assignment, and keep the best method seen for that task. A separate evaluator measures performance on jobs the scheduler never saw.

![Adaptive search gained 2.45 percentage points over round robin at 15 trials and lost 0.15 at 20 trials](results/comparison.svg)

At **15 trials**, prioritizing the weakest tasks beat round robin on 79 of 80 fresh seeds. At **20 trials**, the mean advantage disappeared. Some tasks received a third method before others got a second. Enforcing one pass per method eliminated this trade-off at 20 trials by construction.

## Try it locally

Python 3.11+ with the standard library. Run these commands from the repository root. No credentials, downloads or model calls are needed.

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

## Results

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

This is a deterministic prototype of a scheduling component for an optimization agent. The supplied candidates are ordinary Python functions. There is no autonomous code generator or live competition integration. All data is synthetic. The benchmark measures this task distribution and these three methods only.

The implementation and documentation were developed with AI coding assistance. All reported numbers can be regenerated locally.
