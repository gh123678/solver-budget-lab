"""Run one portfolio search. One trial pays for one constructor or one edit."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from heapq import heappop, heappush
from time import perf_counter_ns

from . import allocation, capacity, knapsack, pacing, packing, scheduling, structured, tour
from .agents import STATIC, Council, Proposal, State
from .domain import Task, better, family, library, measure, signature
from .model import predict

MODES = ("baseline", "A", "B", "C", "D")
STRATEGIES = (*MODES, "static")
RUN_MODES = (*STRATEGIES, *allocation.ALLOCATORS)


@dataclass
class Run:
    states: list[State]
    mode: str
    budget: int
    elapsed_ns: int
    stop: str
    trace: list[dict]
    advisor_stats: dict
    time_limit_ns: int | None = None
    deferred: int = 0

    def timing(self):
        if self.time_limit_ns is None:
            return {}
        return {
            "limit_ns": self.time_limit_ns,
            "overrun_ns": max(0, self.elapsed_ns - self.time_limit_ns),
            "deferred": self.deferred,
        }

    def checked(self):
        for s in self.states:
            if len({s.program is None, s.solution is None, s.best is None}) > 1:
                raise ValueError("Partial incumbent")
            if s.load_proof is not None and (
                not s.use_counts
                or not isinstance(s.case, scheduling.Instance)
                or s.best is None
                or s.best <= s.initial_limit
                or s.load_proof != capacity.shortfall(s.case, s.best - 1)
            ):
                raise ValueError("Invalid schedule capacity proof")
            if s.program is not None:
                replay = s.program.replay(s.case)
                if (
                    replay != s.solution
                    or measure(s.case, replay) != s.best
                    or better(s.case, s.best, s.full_limit)
                ):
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
            **({"timing": self.timing()} if self.time_limit_ns is not None else {}),
            "results": [
                {
                    "name": s.task.name,
                    "family": family(s.case),
                    "input_id": signature(s.case),
                    "bound": s.full_limit,
                    "objective": s.best,
                    "solution": s.solution,
                    "program": asdict(s.program) if s.program else None,
                    "reached_bound": s.best == s.full_limit,
                    "exchange_complete": s.exchange_complete,
                    "branch_complete": s.branch_complete,
                    "count_complete": s.count_complete,
                    **({"load_proof": asdict(s.load_proof)} if s.load_proof else {}),
                }
                for s in self.states
            ],
            "trace": self.trace,
        }


class Judge:
    """Independently validate a proposal, then commit only strict improvements."""

    def __init__(self, *, feedback=False):
        self.feedback = feedback

    def trial(self, s: State, action: Proposal, deadline, clock):
        start = clock()
        if deadline is not None and start >= deadline:
            return None
        old = s.best
        initial_gap = s.gap
        obj = None
        complete = False
        stats = None
        window = None
        effort = None
        progress = None
        proof = None
        error = ""
        if action.edit:
            s.attempted_edits.add(action.operation)
        else:
            s.tried.add(action.operation)
        try:
            plan = action.program(s.program)
            api = library(s.case)
            if (
                api is tour
                and len(s.case.distances) > 18
                and (
                    action.operation
                    in ("cross_path", "spread_path", "cross_links", "resume_links")
                    or (
                        self.feedback
                        and action.operation in ("savings", "priced_path", "pair_move")
                    )
                )
            ):
                progress = tour.Progress(previous=s.checked_bridge)
                if action.edit:
                    candidate = api.improve(
                        s.case, s.solution, action.operation, action.step, progress=progress
                    )
                else:
                    candidate = api.construct(s.case, action.operation, progress=progress)
            elif action.edit and action.operation in ("wide_exchange", "balanced_exchange"):
                window = packing.Effort()
                candidate = api.improve(
                    s.case, s.solution, action.operation, action.step, effort=window
                )
            elif not action.edit and action.operation == "partition_fit":
                effort = structured.Effort()
                candidate = api.construct(s.case, action.operation, effort=effort)
            elif action.edit and action.operation in (
                "equal_load",
                "item_count",
                "group_swap",
                "three_machines",
            ):
                effort = structured.Effort()
                candidate = api.improve(
                    s.case, s.solution, action.operation, action.step, effort=effort
                )
            elif action.edit:
                candidate = api.improve(s.case, s.solution, action.operation, action.step)
            elif action.operation == "branch" and isinstance(s.case, knapsack.Bag):
                stats = knapsack.BranchStats()
                candidate = api.construct(s.case, action.operation, stats=stats)
            else:
                candidate = api.construct(s.case, action.operation)
            obj = measure(s.case, candidate)
            if effort is not None and action.operation == "item_count":
                if (
                    type(effort.upper) is not int
                    or not max(obj, old) <= effort.upper <= s.limit
                ):
                    raise ValueError("Invalid packing bound")
            if window is not None and window.optimum is not None:
                if type(window.optimum) is not int or window.optimum != obj or obj < old:
                    raise ValueError("Inconsistent window certificate")
                complete = True
            if better(s.case, obj, s.limit):
                raise ValueError("Result violates a mathematical bound")
            verdict = "accepted" if old is None or better(s.case, obj, old) else "unchanged"
            if (
                verdict == "accepted"
                and s.use_counts
                and isinstance(s.case, scheduling.Instance)
                and len(s.case.jobs) >= 16
                and obj > s.limit
            ):
                proof = capacity.shortfall(s.case, obj - 1)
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
        if verdict in ("accepted", "unchanged"):
            if complete:
                s.exchange_complete = True
            if (
                effort is not None
                and action.operation == "item_count"
                and effort.upper == obj
                and obj >= old
            ):
                s.count_complete = True
            if (
                stats is not None
                and stats.complete
                and stats.profit == obj
                and (old is None or obj >= old)
            ):
                s.branch_complete = True
        if verdict == "accepted":
            s.best, s.program, s.solution = obj, plan, candidate
            s.load_proof = proof
            s.checked_bridge = None
            s.attempted_edits.clear()
            if window is not None and window.exhausted:
                s.attempted_edits.add("wide_exchange")
            s.stale = 0
        else:
            s.stale += 1
        note = {
            "operation": action.operation,
            "verdict": verdict,
            "objective": obj,
            "best": s.best,
        }
        if progress is not None and verdict in ("accepted", "unchanged"):
            # A failed bridge check belongs only to this exact incumbent.
            # Late, rejected and discarded candidates cannot install it.
            if progress.bridge_stalled and candidate is s.solution:
                s.checked_bridge = tour.CheckedBridge(s.case, candidate, progress.table)
            # Every deterministic controller must see the same continuation
            # point. Only the ranking policies need the remaining diagnostics.
            if verdict == "accepted" and progress.checked:
                note["checked_groups"] = progress.checked
            if self.feedback:
                note.update(link_moves=progress.links, simple_moves=progress.simple)
                if action.operation in (
                    "cross_path",
                    "spread_path",
                    "cross_links",
                    "resume_links",
                ):
                    note.update(
                        bridge_moves=progress.crossings,
                        bridge_stalled=progress.bridge_stalled,
                        polished=progress.polished,
                        link_misses=progress.misses,
                    )
        if verdict == "accepted" and proof is not None:
            note["load_proof"] = asdict(proof)
        if effort is not None and verdict in ("accepted", "unchanged"):
            if action.operation == "partition_fit":
                note.update(
                    split_selected=effort.split,
                    both_traded=effort.compared,
                    pair_cap_reached=effort.capped,
                    pair_checks=effort.pairs,
                    bundle_swaps=effort.swaps,
                )
            elif action.operation == "three_machines":
                note.update(
                    windows=effort.windows, reassign_nodes=effort.nodes, repacks=effort.changes
                )
        s.history.append(note)
        return {
            **note,
            "before": old,
            "gain": initial_gap - s.gap,
            "error": error,
            "solver_check_ns": end - start,
            **({"branches": stats.expanded} if stats is not None else {}),
            **(
                {
                    "packing_method": window.method,
                    "variable_items": window.variables,
                    "subset_states": window.subsets,
                    "packing_optimum": window.optimum,
                    "same_window": window.exhausted,
                }
                if window is not None
                else {}
            ),
            **(
                {"price_probes": effort.probes, "price_bound": effort.upper}
                if effort is not None and action.operation == "item_count"
                else {}
            ),
            **(
                {"pair_checks": effort.pairs, "bundle_swaps": effort.swaps}
                if effort is not None and action.operation == "group_swap"
                else {}
            ),
            **(
                {"cover_nodes": effort.nodes}
                if effort is not None and action.operation == "equal_load"
                else {}
            ),
        }


def _first_pass_ns(case, fast=False):
    """Conservative planning hints, in ns. Only the clock enforces deadlines.

    Rounded from development timings. Route construction sorts edges, while
    the bounded packing and scheduling probes grow mostly with input length.
    """
    if isinstance(case, tour.Tour):
        n = len(case.distances)
        if n > 18 and not fast:
            # Full path construction indexes neighbors as well as sorting edges.
            return 52_500 + 510 * n * n
        return 35_000 + (90 if fast else 340) * n * n
    if isinstance(case, knapsack.Bag):
        return 20_000 + 550 * len(case.items) if fast else 70_000 + 2_000 * len(case.items)
    return 20_000 + 900 * len(case.jobs) if fast else 65_000 + 3_000 * len(case.jobs)


class _Coverage:
    """Reserve time for tasks that have not yet received their first trial."""

    def __init__(self, states):
        self.remaining = sum(_first_pass_ns(s.case) for s in states)
        self.quick = sum(_first_pass_ns(s.case, fast=True) for s in states)

    def propose(self, s, time_left):
        if not s.history:
            full = _first_pass_ns(s.case)
            tight = time_left < self.remaining
            self.remaining -= full
            self.quick -= _first_pass_ns(s.case, fast=True)
            if tight:
                # Skip prediction on this pass. Keep the strong static method
                # where there is room after reserving coverage for the others.
                if isinstance(s.case, tour.Tour) or time_left < self.quick + full:
                    method = library(s.case).methods(s.case)[0]
                else:
                    method = STATIC[family(s.case)][0]
                return Proposal("coverage", method, False, 0.0)
        elif len(s.history) == 1 and s.program and s.program.base == "nearest":
            # A local repair spends one trial and avoids rebuilding the route.
            return Proposal("refiner", "two_opt", True, 0.0)
        return None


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
    allocator=None,
) -> Run:
    if mode not in RUN_MODES:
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
    ranked = mode in allocation.ALLOCATORS
    if allocator is not None and mode != "learned":
        raise ValueError("Custom allocator requires learned mode")
    if mode == "learned" and allocator is None:
        allocator = allocation.default_allocator()
    started = clock()
    deadline = None if time_ms is None else started + int(time_ms * 1_000_000)
    states = [State(task, None, use_counts=ranked) for task in tasks]
    council = Council()
    trace = []
    stop = "budget"
    calls = failures = 0
    token_start = getattr(advisor, "tokens", 0)
    # Only the attempted task's priority can change. Fresh tasks get the
    # first pass in input order. A stable index breaks ties on later rounds.
    queue = [(0, 0.0, 0, i) for i in range(len(states))]
    adaptive = mode in ("B", "C", "D") or ranked
    repairs = mode in ("C", "D")
    exhausted = False
    pace = (
        pacing.Pace(states[:budget], deadline - started)
        if ranked and deadline is not None
        else None
    )
    # The correction trees and their inputs take time that may be needed
    # for first attempts. Drop them first, then avoid costly features too.
    feedback = (
        mode == "learned"
        and allocation.has_ranking(allocator)
        and (pace is None or pace.counts)
    )
    detailed = feedback and allocation.has_progress(allocator)
    # On the shortest batch deadlines, compute only the inexpensive gap
    # priority for lower-tier work. Rushed tours are still repaired first.
    urgent = pace and pace.multiple and not pace.has_margin and mode == "learned"
    judge = Judge(feedback=feedback)
    coverage = _Coverage(states[:budget]) if mode == "D" and deadline is not None else None
    for _ in range(budget):
        if deadline is not None and clock() >= deadline:
            stop = "time"
            break
        while queue:
            _, _, _, index = heappop(queue)
            s = states[index]
            if pace and pace.blocked and clock() >= deadline:
                stop = "time"
                options = []
                break
            if ranked:
                proposal = (
                    pace.propose(s, deadline, clock) if pace else allocation.next_action(s)
                )
                options = [proposal] if proposal else []
            else:
                if coverage is not None and s.estimate is None:
                    quick = coverage.propose(s, deadline - clock())
                    if quick is not None:
                        options = [quick]
                        break
                if mode not in ("baseline", "static") and s.estimate is None:
                    s.estimate = predict(s.case, model)
                options = council.proposals(s, mode)
            if options:
                break
            # Specialist feedback may reorder options but cannot add any.
            exhausted = True
        else:
            stop = "time" if pace and pace.blocked else "exhausted" if exhausted else "bound"
            break
        if not options:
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
        if pace and len(s.history) == 1:
            pace.observe(result["solver_check_ns"])
        council.specialist.observe(s, action, result["gain"])
        trace.append(
            {
                "task": s.task.name,
                "actor": action.actor,
                "decision": source,
                "offered": [vars(o).copy() for o in options],
                "edit": action.edit,
                "step": action.step,
                **({"bound_used": s.quick_route} if s.quick_route else {}),
                **result,
            }
        )
        if result["verdict"] == "late":
            stop = "time"
            break
        if s.best != s.limit and s.complete:
            exhausted = True
        elif budget > len(states) and len(trace) < budget and s.best != s.limit:
            depth = len(s.history)
            if ranked:
                if pace and s.quick_route and depth == 1:
                    # Rushed routes get one repair before lower priority edits.
                    score = pacing.quick_priority(s)
                elif urgent and s.best is not None:
                    score = s.gap / (depth * depth * (1 + s.stale))
                elif s.best is not None:
                    score = allocation.priority(
                        mode,
                        family(s.case),
                        allocation.features(
                            s, structure=mode == "learned", feedback=feedback, detailed=detailed
                        ),
                        allocator,
                        prior_only=not feedback,
                    )
                else:
                    score = 2.0
                trace[-1]["next_priority"] = score
                rank = (1, -score)
            else:
                rank = (1, -s.priority(repairs)) if adaptive else (depth, 0.0)
            heappush(queue, (*rank, depth, index))
    if pace:
        for state in states:
            state.quick_route = None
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
        None if deadline is None else deadline - started,
        pace.blocked if pace else 0,
    )
