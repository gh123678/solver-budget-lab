# Experiment design

[Project overview](../README.md) · [Detailed results](../results/replication.json)

## Decision under study

An allocator receives ten tasks and a fixed number of method evaluations. It can spend another trial on a task it has tried before, or start a task with no solution. The experiment varies the allocator while holding the task order, input cases, three candidate methods and evaluation budget fixed within each seed.

The experiment counts solver trials. It does not equate their CPU time, token cost or engineering effort.

## Workloads and reference

Each task has a profile specifying a machine count, a job count and an arrival pattern. A job has a positive integer processing time. It runs to completion on one of several identical machines. The objective is to minimize the time when the last machine finishes. All jobs are available for assignment at the start.

The ten profiles use 2–4 machines and 8–14 jobs. They include random job order, increasing durations, decreasing durations, two long jobs at the end, and alternating larger and smaller jobs. Two profiles use each pattern. The seed shuffles the order of the ten profiles. Development and evaluation samples use distinct random streams for the same profile.

Methods are always offered in this order.

1. Assign the next listed job to a least-loaded machine.
2. Sort by descending duration, then assign to a least-loaded machine.
3. Begin with method 2 and search job relocations and pairwise swaps. Accept strict lexicographic decreases in the descending load vector. This can improve the second-largest load when the current maximum is tied.

The evaluation reference finds the smallest feasible integer makespan by binary search. At each proposed capacity it tries to place the remaining jobs in descending duration order. Sorting the residual capacities merges equivalent machine permutations. The reference is intended for the small workloads used here. The tests cross-check it against complete enumeration on 21 smaller instances.

## Selection and scoring

One trial evaluates one method on all four development cases of one task. The validator checks that each job has one legal machine ID and recomputes the makespan from the returned assignment. A method that raises an exception or fails a check consumes its trial. Its previous incumbent survives.

For development, let `L` be the maximum of the longest job duration and the rounded-up average load per machine. The candidate's quality is the mean of `L / makespan` over its four cases. A strict improvement replaces the incumbent. A tie preserves the earlier method. The lower bound may be loose for indivisible jobs, so a low score does not always indicate an improvable solution.

The allocator freezes all choices before test cases are generated. Each method then runs on six test cases for its task. Each test case contributes `optimal makespan / achieved makespan`. A missing solution or an invalid assignment earns zero. The score averages over cases, then tasks, then seeds. The JSON retains scores on the 0–1 scale. The README displays them on a 0–100 scale.

- `covered` counts tasks with a validated development incumbent.
- `quality` includes all ten tasks, including zeros.
- `covered_quality` divides the sum of task scores by the number covered, or returns zero for no coverage.
- `paired_against_round_robin` compares each policy with round robin on exactly the same seeds. Differences within 1e-12 count as ties.

## Two passes through the experiment

Initial seeds 0–19 compared serial, round robin and adaptive. Adaptive beat round robin on 19 of 20 seeds at 15 trials and lost on 16 of 20 seeds at 20 trials. This prompted the layered policy. The saved initial results also contain the retrospective layered run. The original three strategies retained their exact per-seed values.

Fresh seeds 20–99 then tested all four strategies. This is a new sample from the same generator. The task families and candidate algorithms stayed fixed. The files include all seven tested budgets. In the chart, the three omitted budgets (5, 10 and 30) have identical adaptive and round-robin decisions or final method selections by design.

| Trials | Adaptive wins / ties / losses | Mean difference in points | Paired 95% interval |
| ---: | ---: | ---: | ---: |
| 12 | 78 / 2 / 0 | +2.139 | +1.928 to +2.331 |
| 15 | 79 / 0 / 1 | +2.448 | +2.199 to +2.700 |
| 20 | 37 / 3 / 40 | −0.152 | −0.250 to −0.060 |
| 25 | 62 / 1 / 17 | +0.198 | +0.138 to +0.256 |

The chart uses 4,000 bootstrap resamples of the 80 paired seed differences for each budget. Each resample retains groups of ten tasks as a unit. Intervals describe seed variation under this generator. They are pointwise, with no adjustment for comparing multiple budgets.

At 20 trials adaptive tried three candidates for 125 of 800 tasks, two for 550, and one for 125. The layered rule ensures exactly two evaluations per task at this budget. Its equality with round robin follows directly from the common method order. Small gaps between policies should be interpreted in light of these design choices.

## Reproduction

Run the following from the repository root. The checks compare all saved per-seed data, paired counts and summary fields.

```bash
python -m solverlab --check results/discovery.json
python -m solverlab --start 20 --seeds 80 --check results/replication.json
python -m solverlab.figure
python -m unittest discover -s tests -v
```

To inspect different seeds without overwriting the references, use `python -m solverlab --start 100 --seeds 10 --out runs/extra.json`. The command refuses to replace an existing output file. The reference files were generated using CPython 3.13.9.
