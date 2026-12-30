"""Paired experiments with an explicit development/holdout boundary."""

import random
from dataclasses import asdict, dataclass
from statistics import fmean

from .scheduling import SOLVERS, Instance, makespan, optimum
from .workflow import POLICIES, State, run

TASKS = 10
BUDGETS = (5, 10, 12, 15, 20, 25, 30)
DEV_SIZE = 4
TEST_SIZE = 6


@dataclass(frozen=True)
class Profile:
    machines: int
    count: int
    pattern: str


def profiles(seed: int) -> tuple[Profile, ...]:
    """Randomize queue order once per seed and reuse it across every policy."""
    rows = [
        Profile(2 + i % 3, 8 + i % 7, pattern)
        for i, pattern in enumerate(("mixed", "rising", "falling", "spikes", "waves") * 2)
    ]
    random.Random(f"profiles-{seed}").shuffle(rows)
    return tuple(rows)


def cases(seed: int, task: int, profile: Profile, split: str) -> tuple[Instance, ...]:
    """Draw two separate streams from a shared workload distribution."""
    size = {"dev": DEV_SIZE, "test": TEST_SIZE}[split]
    rng = random.Random(f"workloads-{seed}-{task}-{split}")
    batch = []
    for _ in range(size):
        jobs = [rng.randint(1, 35) for _ in range(profile.count)]
        if profile.pattern == "rising":
            jobs.sort()
        elif profile.pattern == "falling":
            jobs.sort(reverse=True)
        elif profile.pattern == "spikes":
            jobs[-2:] = [rng.randint(40, 70) for _ in range(2)]
        elif profile.pattern == "waves":
            jobs = [value + 24 * (i % 2) for i, value in enumerate(jobs)]
        batch.append(Instance(profile.machines, tuple(jobs)))
    return tuple(batch)


def score_holdout(
    states: tuple[State, ...],
    holdout: tuple[tuple[Instance, ...], ...],
    references: tuple[tuple[int, ...], ...],
) -> tuple[float, ...]:
    """A missing or invalid plan scores zero on that case."""
    scores = []
    for state, batch, targets in zip(states, holdout, references, strict=True):
        if not state.winner:
            scores.append(0.0)
            continue
        solver = SOLVERS[state.winner]
        ratios = []
        for case, best in zip(batch, targets, strict=True):
            try:
                actual = makespan(case, solver(case))
            except Exception:
                ratios.append(0.0)
                continue
            if actual < best:
                raise AssertionError("schedule beat the exact reference")
            ratios.append(best / actual)
        scores.append(fmean(ratios))
    return tuple(scores)


def compare(seed: int, budgets: tuple[int, ...] = BUDGETS) -> list[dict]:
    """Freeze every method choice before measuring any holdout performance."""
    specs = profiles(seed)
    dev = tuple(cases(seed, t, p, "dev") for t, p in enumerate(specs))
    frozen = {(b, p): run(dev, b, p)[0] for b in budgets for p in POLICIES}
    test = tuple(cases(seed, t, p, "test") for t, p in enumerate(specs))
    targets = tuple(tuple(map(optimum, batch)) for batch in test)
    rows = []
    for (budget, policy), states in frozen.items():
        scores = score_holdout(states, test, targets)
        count = sum(state.winner is not None for state in states)
        rows.append(
            {
                "seed": seed,
                "budget": budget,
                "policy": policy,
                "covered": count,
                "quality": fmean(scores),
                "covered_quality": sum(scores) / count if count else 0.0,
            }
        )
    return rows


def trace(seed: int, budget: int, policy: str) -> dict:
    specs = profiles(seed)
    dev = tuple(cases(seed, t, p, "dev") for t, p in enumerate(specs))
    states, trials = run(dev, budget, policy)
    return {
        "seed": seed,
        "budget": budget,
        "policy": policy,
        "tasks": [asdict(spec) for spec in specs],
        "trials": [asdict(trial) for trial in trials],
        "selection": [asdict(state) for state in states],
    }


def study(seeds: int, budgets: tuple[int, ...] = BUDGETS, start: int = 0) -> dict:
    """Use paired seed differences to separate policy effects from task order."""
    if seeds <= 0 or start < 0 or not budgets or len(set(budgets)) != len(budgets):
        raise ValueError("provide positive seed count and distinct budgets")
    ids = range(start, start + seeds)
    rows = [row for seed in ids for row in compare(seed, budgets)]
    summary, paired = [], []
    for b in budgets:
        grouped = {}
        for policy in POLICIES:
            subset = [r for r in rows if (r["budget"], r["policy"]) == (b, policy)]
            grouped[policy] = [r["quality"] for r in subset]
            summary.append(
                {
                    "budget": b,
                    "policy": policy,
                    **{
                        k: round(fmean(r[k] for r in subset), 8)
                        for k in ("covered", "quality", "covered_quality")
                    },
                }
            )
        for policy in ("adaptive", "layered"):
            delta = [
                x - y for x, y in zip(grouped[policy], grouped["round_robin"], strict=False)
            ]
            paired.append(
                {
                    "budget": b,
                    "policy": policy,
                    "mean_difference": round(fmean(delta), 8),
                    "wins": sum(d > 1e-12 for d in delta),
                    "ties": sum(abs(d) <= 1e-12 for d in delta),
                    "losses": sum(d < -1e-12 for d in delta),
                }
            )
    for row in rows:
        for key in ("quality", "covered_quality"):
            row[key] = round(row[key], 8)
    return {
        "design": {
            "seeds": list(ids),
            "tasks_per_seed": TASKS,
            "dev_per_task": DEV_SIZE,
            "test_per_task": TEST_SIZE,
            "methods": list(SOLVERS),
            "budgets": list(budgets),
        },
        "summary": summary,
        "paired_against_round_robin": paired,
        "per_seed": rows,
    }
