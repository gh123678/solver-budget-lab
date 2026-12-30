"""Allocation only sees development outcomes. The caller controls execution and caching."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from statistics import fmean

from .scheduling import SOLVERS, Instance, Solver, makespan

POLICIES = ("serial", "round_robin", "adaptive", "layered")
ALL_POLICIES = (*POLICIES, "calibrated")


@dataclass(frozen=True)
class State:
    attempts: int = 0
    winner: str | None = None
    quality: float = 0.0


@dataclass(frozen=True)
class Trial:
    step: int
    task: int
    candidate: str
    score: float | None
    accepted: bool
    winner: str | None
    error: str | None


def choose(
    states: Sequence[State], limit: int, policy: str, weights: tuple[float, ...] = ()
) -> int | None:
    """Use current incumbents, never an untried method's value or test-set results."""
    if policy not in ALL_POLICIES:
        raise ValueError(f"unknown policy {policy}")
    if policy == "calibrated" and (
        len(weights) != limit - 1 or any(not 0 <= w <= 1 for w in weights)
    ):
        raise ValueError("supply one recovery fraction per retry stage")
    pending = [i for i, state in enumerate(states) if state.attempts < limit]
    if not pending:
        return None
    if policy == "serial":
        return pending[0]
    for i in pending:
        if not states[i].attempts:
            return i
    if policy == "round_robin":
        return min(pending, key=lambda i: (states[i].attempts, i))
    if policy == "layered":
        return min(pending, key=lambda i: (states[i].attempts, states[i].quality, i))
    if policy == "calibrated":

        def priority(i):
            state = states[i]
            gain = (1 - state.quality) * weights[state.attempts - 1]
            return -gain, state.attempts, i

        return min(pending, key=priority)
    return min(pending, key=lambda i: (states[i].quality, states[i].attempts, i))


def update(
    state: State, step: int, task: int, method: str, score: float | None, error: str | None
) -> tuple[State, Trial]:
    """A trial always consumes an attempt, even if it fails or finishes late."""
    if error is not None:
        score = None
    elif score is None or not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("invalid development ratio")
    accepted = score is not None and (state.winner is None or score > state.quality)
    next_state = replace(state, attempts=state.attempts + 1)
    if accepted and score is not None:
        next_state = replace(next_state, winner=method, quality=score)
    return next_state, Trial(step, task, method, score, accepted, next_state.winner, error)


def selections(
    count: int,
    methods: tuple[str, ...],
    budget: int,
    policy: str,
    evaluate: Callable[[int, str], float],
    weights: tuple[float, ...] = (),
) -> Iterator[tuple[tuple[State, ...], Trial]]:
    """Yield immutable prefixes so all requested budgets can share a single run."""
    if count < 1 or not methods or len(set(methods)) != len(methods):
        raise ValueError("provide tasks and distinct methods")
    if policy not in ALL_POLICIES:
        raise ValueError(f"unknown policy {policy}")
    if type(budget) is not int or not 0 <= budget <= len(methods) * count:
        raise ValueError("budget outside the available task-method pairs")
    states = [State() for _ in range(count)]
    for step in range(1, budget + 1):
        i = choose(states, len(methods), policy, weights)
        assert i is not None
        method = methods[states[i].attempts]
        try:
            score, error = evaluate(i, method), None
        except Exception as exc:
            score, error = None, type(exc).__name__
        states[i], event = update(states[i], step, i, method, score, error)
        yield tuple(states), event


def run(
    development: Sequence[Sequence[Instance]],
    budget: int,
    policy: str,
    solvers: Mapping[str, Solver] = SOLVERS,
) -> tuple[tuple[State, ...], list[Trial]]:
    """Run a scheduling portfolio without caching, including user-supplied callables."""
    if not development or any(not cases for cases in development):
        raise ValueError("each task needs development cases")

    def evaluate(i, method):
        candidate = solvers[method]
        return fmean(
            case.lower_bound / makespan(case, candidate(case)) for case in development[i]
        )

    states = tuple(State() for _ in development)
    log = []
    for snapshot, trial in selections(
        len(development), tuple(solvers), budget, policy, evaluate
    ):
        states = snapshot
        log.append(trial)
    return states, log
