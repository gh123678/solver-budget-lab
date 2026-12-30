"""Paired experiments with an explicit development/holdout boundary."""

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import cache
from statistics import fmean

from . import knapsack
from .scheduling import SOLVERS, Instance, makespan, optimum
from .workflow import POLICIES, State, selections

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


@dataclass(frozen=True)
class Family:
    name: str
    profiles: Callable
    cases: Callable
    solvers: dict
    validate: Callable
    bound: Callable
    exact: Callable
    maximize: bool

    def ratio(self, target: int, actual: int) -> float:
        if (self.maximize and actual > target) or (not self.maximize and actual < target):
            raise AssertionError("a feasible solution beat the reference bound")
        return actual / target if self.maximize else target / actual

    def draw(self, seed: int, specs: tuple, split: str) -> tuple:
        return tuple(self.cases(seed, t, p, split) for t, p in enumerate(specs))


def family(name: str) -> Family:
    if name == "scheduling":
        return Family(
            name, profiles, cases, SOLVERS, makespan, lambda c: c.lower_bound, optimum, False
        )
    if name == "knapsack":
        return Family(
            name,
            knapsack.profiles,
            knapsack.cases,
            knapsack.SOLVERS,
            knapsack.value,
            lambda c: c.upper_bound,
            knapsack.optimum,
            True,
        )
    raise ValueError(f"unknown family {name}")


def development_score(domain: Family, batch: tuple, method: str) -> float:
    candidate = domain.solvers[method]
    return fmean(
        domain.ratio(domain.bound(case), domain.validate(case, candidate(case)))
        for case in batch
    )


def holdout_score(domain: Family, batch: tuple, targets: tuple, winner: str | None) -> float:
    """An invalid test assignment costs exactly that case's contribution."""
    if winner is None:
        return 0.0
    solver = domain.solvers[winner]
    ratios = []
    for case, best in zip(batch, targets, strict=True):
        try:
            actual = domain.validate(case, solver(case))
        except Exception:
            ratios.append(0.0)
            continue
        ratios.append(domain.ratio(best, actual))
    return fmean(ratios)


def score_holdout(states, holdout, references) -> tuple[float, ...]:
    """Score an uncached scheduling selection directly."""
    domain = family("scheduling")
    return tuple(
        holdout_score(domain, batch, targets, state.winner)
        for state, batch, targets in zip(states, holdout, references, strict=True)
    )


def calibrate() -> tuple[float, ...]:
    """Fit recovery fractions once from 20 historical scheduling development seeds."""
    domain = family("scheduling")
    gains, gaps = [0.0, 0.0], [0.0, 0.0]
    for seed in range(20):
        for batch in domain.draw(seed, domain.profiles(seed), "dev"):
            incumbent = 0.0
            for j, method in enumerate(domain.solvers):
                value = development_score(domain, batch, method)
                if j:
                    gains[j - 1] += max(0.0, value - incumbent)
                    gaps[j - 1] += 1.0 - incumbent
                incumbent = max(incumbent, value)
    return tuple(a / b if b else 0.0 for a, b in zip(gains, gaps, strict=True))


def freeze(domain, dev, budgets, policies, weights):
    """Only built-in deterministic methods share evaluations, within one seed and split."""
    if (
        not budgets
        or len(set(budgets)) != len(budgets)
        or any(
            type(b) is not int or not 0 <= b <= len(dev) * len(domain.solvers) for b in budgets
        )
    ):
        raise ValueError("provide distinct budgets within the task-method grid")

    @cache
    def evaluate(task, method):
        return development_score(domain, dev[task], method)

    frozen = {}
    for policy in policies:
        if 0 in budgets:
            frozen[0, policy] = tuple(State() for _ in dev)
        for states, trial in selections(
            len(dev), tuple(domain.solvers), max(budgets), policy, evaluate, weights
        ):
            if trial.step in budgets:
                frozen[trial.step, policy] = states
    return frozen


def summarize_selection(states, evaluate):
    scores = tuple(evaluate(i, state.winner) for i, state in enumerate(states))
    count = sum(state.winner is not None for state in states)
    return {
        "covered": count,
        "quality": fmean(scores),
        "covered_quality": sum(scores) / count if count else 0.0,
    }


def compare(
    seed: int,
    budgets: tuple[int, ...] = BUDGETS,
    *,
    problem="scheduling",
    policies=POLICIES,
    weights=(),
) -> list[dict]:
    """Freeze every method choice before measuring any holdout performance."""
    domain = family(problem)
    specs = domain.profiles(seed)
    dev = domain.draw(seed, specs, "dev")
    frozen = freeze(domain, dev, budgets, policies, weights)
    test = domain.draw(seed, specs, "test")
    targets = tuple(tuple(map(domain.exact, batch)) for batch in test)

    @cache
    def evaluate(task, winner):
        return holdout_score(domain, test[task], targets[task], winner)

    return [
        {
            "seed": seed,
            "budget": budget,
            "policy": policy,
            **summarize_selection(frozen[budget, policy], evaluate),
        }
        for budget in budgets
        for policy in policies
    ]


def trace(seed: int, budget: int, policy: str, problem="scheduling") -> dict:
    domain = family(problem)
    specs = domain.profiles(seed)
    dev = domain.draw(seed, specs, "dev")
    weights = calibrate() if policy == "calibrated" else ()
    states = tuple(State() for _ in specs)
    trials = []
    for snapshot, event in selections(
        len(dev),
        tuple(domain.solvers),
        budget,
        policy,
        lambda t, m: development_score(domain, dev[t], m),
        weights,
    ):
        states = snapshot
        trials.append(asdict(event))
    return {
        "seed": seed,
        "budget": budget,
        "policy": policy,
        **({"family": problem} if problem != "scheduling" else {}),
        **({"recovery_fractions": list(weights)} if weights else {}),
        "tasks": [asdict(spec) for spec in specs],
        "trials": trials,
        "selection": [asdict(state) for state in states],
    }


def paired_counts(delta: list[float]) -> dict:
    return {
        "mean_difference": round(fmean(delta), 8),
        "wins": sum(d > 1e-12 for d in delta),
        "ties": sum(abs(d) <= 1e-12 for d in delta),
        "losses": sum(d < -1e-12 for d in delta),
    }


def study(
    seeds: int,
    budgets: tuple[int, ...] = BUDGETS,
    start: int = 0,
    *,
    problem="scheduling",
    policies=POLICIES,
) -> dict:
    """Use paired seed differences to separate policy effects from task order."""
    if type(seeds) is not int or seeds <= 0 or type(start) is not int or start < 0:
        raise ValueError("provide a positive seed count and nonnegative start")
    if len(set(policies)) != len(policies) or "round_robin" not in policies:
        raise ValueError("supply distinct policies including round robin")
    domain = family(problem)
    weights = calibrate() if "calibrated" in policies else ()
    ids = range(start, start + seeds)
    rows = [
        row
        for seed in ids
        for row in compare(seed, budgets, problem=problem, policies=policies, weights=weights)
    ]
    summary, paired = [], []
    for b in budgets:
        grouped = {}
        for policy in policies:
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
        for policy in policies:
            if policy in ("serial", "round_robin"):
                continue
            delta = [
                x - y for x, y in zip(grouped[policy], grouped["round_robin"], strict=True)
            ]
            paired.append({"budget": b, "policy": policy, **paired_counts(delta)})
    for row in rows:
        for key in ("quality", "covered_quality"):
            row[key] = round(row[key], 8)
    return {
        "design": {
            "seeds": list(ids),
            "tasks_per_seed": TASKS,
            "dev_per_task": DEV_SIZE,
            "test_per_task": TEST_SIZE,
            "methods": list(domain.solvers),
            "budgets": list(budgets),
            **({"family": problem} if problem != "scheduling" else {}),
            **({"recovery_fractions": list(weights)} if weights else {}),
        },
        "summary": summary,
        "paired_against_round_robin": paired,
        "per_seed": rows,
    }
