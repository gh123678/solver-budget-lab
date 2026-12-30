"""Allocate a fixed number of candidate evaluations. This layer sees development cases only."""

from dataclasses import dataclass, replace
from statistics import fmean
from typing import Mapping, Sequence

from .scheduling import SOLVERS, Instance, Solver, makespan

POLICIES = ("serial", "round_robin", "adaptive", "layered")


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


def choose(states: Sequence[State], limit: int, policy: str) -> int | None:
    """Prioritize coverage, then use only observed scores to allocate retries."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    pending = [i for i, state in enumerate(states) if state.attempts < limit]
    if not pending:
        return None
    if policy == "serial":
        return pending[0]
    if policy == "round_robin":
        return min(pending, key=lambda i: (states[i].attempts, i))
    if policy == "layered":
        return min(pending, key=lambda i: (states[i].attempts, states[i].quality, i))
    return min(
        pending,
        key=lambda i: (
            states[i].attempts > 0,
            states[i].quality,
            states[i].attempts,
            i,
        ),
    )


def run(
    development: Sequence[Sequence[Instance]],
    budget: int,
    policy: str,
    solvers: Mapping[str, Solver] = SOLVERS,
) -> tuple[tuple[State, ...], list[Trial]]:
    """One trial runs a single named method on every development case of one task."""
    if not development or any(not cases for cases in development):
        raise ValueError("each task needs development cases")
    methods = tuple(solvers)
    if not methods or policy not in POLICIES:
        raise ValueError("empty strategy list or invalid policy")
    if type(budget) is not int or not 0 <= budget <= len(methods) * len(development):
        raise ValueError("budget outside the available task-method pairs")
    states = [State() for _ in development]
    log: list[Trial] = []
    for step in range(1, budget + 1):
        i = choose(states, len(methods), policy)
        assert i is not None
        state = states[i]
        method = methods[state.attempts]
        candidate = solvers[method]
        score, error = None, None
        try:
            score = fmean(
                case.lower_bound / makespan(case, candidate(case)) for case in development[i]
            )
        except Exception as exc:
            # An invalid candidate consumes a trial but cannot erase a valid winner.
            error = type(exc).__name__
        accepted = score is not None and score > state.quality
        state = replace(state, attempts=state.attempts + 1)
        if accepted and score is not None:
            state = replace(state, winner=method, quality=score)
        states[i] = state
        log.append(Trial(step, i, method, score, accepted, state.winner, error))
    return tuple(states), log
