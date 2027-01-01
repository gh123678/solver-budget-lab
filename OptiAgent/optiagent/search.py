"""Run one portfolio search. One trial pays for one constructor or one edit."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from time import perf_counter_ns

from . import knapsack
from .agents import Council, Proposal, State
from .domain import Task, better, bound, family, library, measure, signature
from .model import predict

MODES = ("baseline", "A", "B", "C", "D")
STRATEGIES = (*MODES, "static")


@dataclass
class Run:
    states: list[State]
    mode: str
    budget: int
    elapsed_ns: int
    stop: str
    trace: list[dict]
    advisor_stats: dict

    def checked(self):
        for s in self.states:
            if len({s.program is None, s.solution is None, s.best is None}) > 1:
                raise ValueError("Partial incumbent")
            if s.program is not None:
                replay = s.program.replay(s.case)
                if replay != s.solution or measure(s.case, replay) != s.best:
                    raise ValueError(f"Program replay mismatch for {s.task.name}")
        return self

    def record(self):
        self.checked()
        return {
            "mode": self.mode,
            "budget": self.budget,
            "trials": len(self.trace),
            "elapsed_ns": self.elapsed_ns,
            "stop": self.stop,
            "advisor": self.advisor_stats,
            "results": [
                {
                    "name": s.task.name,
                    "family": family(s.case),
                    "input_id": signature(s.case),
                    "bound": bound(s.case),
                    "objective": s.best,
                    "solution": s.solution,
                    "program": asdict(s.program) if s.program else None,
                    "reached_bound": s.best == bound(s.case),
                    "exchange_complete": s.exchange_complete,
                }
                for s in self.states
            ],
            "trace": self.trace,
        }


class Judge:
    """Independently validate a proposal, then commit only strict improvements."""

    def trial(self, s: State, action: Proposal, deadline, clock):
        start = clock()
        if deadline is not None and start >= deadline:
            return None
        old = s.best
        initial_gap = s.gap
        obj = None
        complete = False
        error = ""
        if action.edit:
            s.attempted_edits.add(action.operation)
        else:
            s.tried.add(action.operation)
        try:
            plan = action.program(s.program)
            api = library(s.case)
            if action.edit:
                candidate = api.improve(s.case, s.solution, action.operation, action.step)
            else:
                candidate = api.construct(s.case, action.operation)
            obj = measure(s.case, candidate)
            if better(s.case, obj, s.limit):
                raise ValueError("Result violates a mathematical bound")
            verdict = "accepted" if old is None or better(s.case, obj, old) else "unchanged"
            if action.edit and action.operation == "exchange" and obj >= old:
                complete = knapsack.exchange_is_complete(s.case, s.solution, old)
        except (
            ArithmeticError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            RuntimeError,
        ) as exc:
            verdict = "rejected"
            error = type(exc).__name__
        end = clock()
        if deadline is not None and end > deadline:
            verdict = "late"
        if complete and verdict in ("accepted", "unchanged"):
            s.exchange_complete = True
        if verdict == "accepted":
            s.best, s.program, s.solution = obj, plan, candidate
            s.attempted_edits.clear()
            s.stale = 0
        else:
            s.stale += 1
        note = {
            "operation": action.operation,
            "verdict": verdict,
            "objective": obj,
            "best": s.best,
        }
        s.history.append(note)
        return {
            **note,
            "before": old,
            "gain": initial_gap - s.gap,
            "error": error,
            "solver_check_ns": end - start,
        }


def run(
    tasks: tuple[Task, ...],
    model,
    *,
    mode="D",
    budget=15,
    time_ms=None,
    advisor=None,
    call_limit=3,
    clock=perf_counter_ns,
) -> Run:
    if mode not in STRATEGIES:
        raise ValueError("Invalid strategy")
    if type(budget) is not int or not 1 <= budget <= 10000:
        raise ValueError("Budget must be 1..10000")
    if time_ms is not None and (
        type(time_ms) not in (int, float)
        or not 0 < time_ms <= 3600000
        or not math.isfinite(time_ms)
    ):
        raise ValueError("Invalid time budget")
    if type(call_limit) is not int or not 0 <= call_limit <= 100:
        raise ValueError("Invalid model limit")
    if not tasks or len({task.name for task in tasks}) != len(tasks):
        raise ValueError("Invalid tasks")
    if advisor is not None and mode != "D":
        raise ValueError("Local adviser requires D")
    started = clock()
    deadline = None if time_ms is None else started + int(time_ms * 1_000_000)
    states = [State(task, None) for task in tasks]
    council = Council()
    judge = Judge()
    trace = []
    stop = "budget"
    calls = failures = 0
    token_start = getattr(advisor, "tokens", 0)
    # Only the attempted task's priority can change. Fresh tasks get the
    # first pass in input order. A stable index breaks ties on later rounds.
    queue = [(0, 0.0, 0, i) for i in range(len(states))]
    adaptive = mode in ("B", "C", "D")
    repairs = mode in ("C", "D")
    exhausted = False
    for _ in range(budget):
        if deadline is not None and clock() >= deadline:
            stop = "time"
            break
        while queue:
            _, _, _, index = heappop(queue)
            s = states[index]
            if mode not in ("baseline", "static") and s.estimate is None:
                s.estimate = predict(s.case, model)
            options = council.proposals(s, mode)
            if options:
                break
            # Specialist feedback may reorder options but cannot add any.
            exhausted = True
        else:
            stop = "exhausted" if exhausted else "bound"
            break
        if deadline is not None and clock() >= deadline:
            stop = "time"
            break
        active = advisor if calls < call_limit else None
        if active is not None and deadline is not None:
            from .advisor import LocalAdvisor

            if isinstance(active, LocalAdvisor):
                from copy import copy

                active = copy(active)
                left = (deadline - clock()) / 1.0e9
                if left <= 0:
                    stop = "time"
                    break
                active.timeout = min(active.timeout, left)
        action, source = council.choose(s, options, active)
        if active is not None and active is not advisor:
            advisor.tokens, advisor.calls, advisor.failures = (
                active.tokens,
                active.calls,
                active.failures,
            )
        calls += int(source != "local")
        failures += int(source == "fallback")
        if deadline is not None and clock() >= deadline:
            stop = "time"
            break
        result = judge.trial(s, action, deadline, clock)
        if result is None:
            stop = "time"
            break
        council.specialist.observe(s, action, result["gain"])
        trace.append(
            {
                "task": s.task.name,
                "actor": action.actor,
                "decision": source,
                "offered": [vars(o).copy() for o in options],
                "edit": action.edit,
                "step": action.step,
                **result,
            }
        )
        if result["verdict"] == "late":
            stop = "time"
            break
        if s.best != s.limit and s.exchange_complete:
            exhausted = True
        elif budget > len(states) and len(trace) < budget and s.best != s.limit:
            depth = len(s.history)
            rank = (1, -s.priority(repairs)) if adaptive else (depth, 0.0)
            heappush(queue, (*rank, depth, index))
    token_end = getattr(advisor, "tokens", 0)
    tokens = (
        (None if token_start is None or token_end is None else token_end - token_start)
        if calls
        else 0
    )
    return Run(
        states,
        mode,
        budget,
        clock() - started,
        stop,
        trace,
        {"calls": calls, "fallbacks": failures, "tokens": tokens},
    )
