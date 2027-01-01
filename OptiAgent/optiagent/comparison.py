"""On-demand comparison of deterministic task orderings, offline only.

A task's k-th paid action depends on that task's first k-1 actions alone.
The ordinary solver still runs the proposed policy and D independently.
Nothing here is used by a timed solve or by a live policy.
"""

from copy import copy
from dataclasses import dataclass, fields, replace
from heapq import heappop, heappush
from time import perf_counter_ns
from typing import NamedTuple

from . import allocation
from .agents import Program, State
from .domain import Task, family, measure
from .search import Judge


def fresh(tasks):
    """Isolate lazy bounds without walking each immutable distance matrix."""
    batch = []
    for t in tasks:
        # Generated cases contain only integers and nested tuples. Cached
        # properties, if already evaluated, do not belong in the next run.
        case = t.case
        clone = copy(case) if len(vars(case)) == len(fields(case)) else replace(case)
        batch.append(Task(t.name, clone))
    return tuple(batch)


class Event(NamedTuple):
    task: str
    operation: str
    step: int
    verdict: str
    objective: int
    best: int


@dataclass(frozen=True)
class _Entry:
    event: Event
    solution: tuple
    program: Program
    inputs: tuple | None


class _Path:
    """A local cursor. Other orderings receive immutable entries, never this state."""

    def __init__(self, task):
        self.kind = family(task.case)
        self.state = State(task, None, use_counts=True)
        self.entries = []
        self.verified = set()
        self.next = allocation.next_action(self.state)

    def read(self, position, judge):
        if position == len(self.entries):
            s, action = self.state, self.next
            if action is None:
                raise ValueError("Attempt beyond the end of an action stream")
            row = judge.trial(s, action, None, perf_counter_ns)
            if row["verdict"] not in ("accepted", "unchanged") or s.best is None:
                raise ValueError("Invalid verification trial")
            self.next = allocation.next_action(s)
            inputs = (
                allocation.features(s, feedback=True, detailed=True)
                if self.next is not None
                else None
            )
            event = Event(
                s.task.name,
                action.operation,
                action.step,
                row["verdict"],
                row["objective"],
                s.best,
            )
            self.entries.append(_Entry(event, s.solution, s.program, inputs))
        return self.entries[position]

    def verify(self, entry):
        """Replay a distinct final recipe from scratch, including its objective."""
        value = entry.event.best
        key = (entry.program, entry.solution, value)
        if key in self.verified:
            return
        case = self.state.case
        if (
            entry.program.replay(case) != entry.solution
            or measure(case, entry.solution) != value
        ):
            raise ValueError("Invalid comparison recipe")
        self.verified.add(key)


class Comparison:
    """One private pool per batch. Every policy starts with empty cursors."""

    def __init__(self, tasks):
        if not tasks or len({t.name for t in tasks}) != len(tasks):
            raise ValueError("Expected distinct task names")
        self.paths = tuple(_Path(t) for t in fresh(tasks))
        self.judge = Judge(feedback=True)

    @property
    def executed(self):
        return sum(len(p.entries) for p in self.paths)

    def play(self, mode, weights, budget):
        if mode not in allocation.ALLOCATORS or (mode == "learned") != (weights is not None):
            raise ValueError("Expected a deterministic allocation policy")
        n = len(self.paths)
        if type(budget) is not int or not n <= budget <= 10_000:
            raise ValueError("Expected a full first pass")
        width = 6
        if mode == "learned":
            width = len(
                allocation.PROGRESS_FIELDS
                if allocation.has_progress(weights)
                else allocation.FEEDBACK_FIELDS
                if allocation.has_ranking(weights)
                else allocation.FIELDS
            )
        # Untouched tasks run first. Lower depth and earlier input position
        # break exact priority ties in the same order as the live scheduler.
        queue = [(0, 0.0, 0, i) for i in range(n)]
        events = []
        last = [None] * n
        while queue and len(events) < budget:
            _, _, depth, i = heappop(queue)
            path = self.paths[i]
            entry = path.read(depth, self.judge)
            events.append(entry.event)
            last[i] = entry
            if entry.inputs is not None and len(events) < budget:
                score = allocation.priority(mode, path.kind, entry.inputs[:width], weights)
                heappush(queue, (1, -score, depth + 1, i))
        for path, final in zip(self.paths, last, strict=True):
            path.verify(final)
        return events
