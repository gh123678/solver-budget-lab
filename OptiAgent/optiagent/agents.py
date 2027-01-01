"""Local agents exchange typed proposals. Only the judge can change a plan."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from math import sqrt

from . import capacity, scheduling, structured, tour
from .domain import Solution, Task, bound, family, library, quality
from .model import Forecast


@dataclass(frozen=True)
class Program:
    base: str
    edits: tuple[tuple[str, int], ...] = ()

    def replay(self, case):
        api = library(case)
        solution = api.construct(case, self.base)
        for op, k in self.edits:
            solution = api.improve(case, solution, op, k)
        return solution


@dataclass(frozen=True)
class Proposal:
    actor: str
    operation: str
    edit: bool
    expected_gain: float
    step: int = 1

    def program(self, parent: Program | None) -> Program:
        if not self.edit:
            return Program(self.operation)
        if not parent:
            raise ValueError("Edit has no base")
        return Program(parent.base, parent.edits + ((self.operation, self.step),))


@dataclass
class State:
    task: Task
    estimate: Forecast | None
    best: int | None = None
    solution: Solution | None = None
    program: Program | None = None
    tried: set[str] = field(default_factory=set)
    attempted_edits: set[str] = field(default_factory=set)
    history: list[dict] = field(default_factory=list)
    stale: int = 0
    exchange_complete: bool = False
    branch_complete: bool = False
    quick_route: str | None = None
    count_complete: bool = False
    use_counts: bool = False
    use_bridges: bool = True
    load_proof: capacity.Shortfall | None = None
    checked_bridge: tour.CheckedBridge | None = field(default=None, repr=False, compare=False)

    @property
    def complete(self):
        return self.exchange_complete or self.branch_complete or self.count_complete

    @property
    def case(self):
        return self.task.case

    @cached_property
    def specialist(self):
        return structured.suitable(self.case)

    @property
    def full_limit(self):
        if self.load_proof is not None:
            return self.load_proof.target + 1
        return self.initial_limit

    @cached_property
    def initial_limit(self):
        if self.use_counts and isinstance(self.case, scheduling.Instance):
            return self.case.count_bound
        return bound(self.case)

    @property
    def limit(self):
        if self.quick_route:
            if self.quick_route == "unit_edges":
                return len(self.case.distances)
            return self.case.outgoing_bound
        return self.full_limit

    @property
    def gap(self):
        if self.best is None:
            return 1.0
        return max(0.0, 1 - quality(self.case, self.best, self.limit))

    @property
    def untried(self):
        names = self.estimate.ranked if self.estimate else library(self.case).methods(self.case)
        return [m for m in names if m not in self.tried]

    def remaining_edits(self):
        if self.solution is None:
            return []
        names = library(self.case).edits(self.case, self.solution, self.stale + 1)
        return [e for e in names if e not in self.attempted_edits]

    def priority(self, repairs=False):
        """Use previous gains, residual gap and diminishing returns across tasks."""
        if self.best is None:
            return 2.0
        if self.estimate is None:
            return self.gap
        predicted = max(
            (self.estimate.switch[self.program.base, m] for m in self.untried), default=0.0
        )
        if repairs:
            for method, op in self.estimate.repair:
                if method == self.program.base and op not in self.attempted_edits:
                    predicted = max(predicted, self.estimate.repair[method, op])
        # A loose bound alone is weak evidence. Balance it with the best
        # available action, then discount repeated visits and stalled tasks.
        visits = max(1, len(self.history))
        return sqrt(self.gap * (0.0001 + predicted)) / (visits**2 * (1 + self.stale))


class Constructor:
    """Change the starting method when there is a viable alternative."""

    def propose(self, s: State, adaptive=False) -> Proposal | None:
        left = s.untried
        if not left:
            return None
        if s.estimate is None:
            return Proposal("fixed", left[0], False, 0.0)
        if not s.program:
            return Proposal("constructor", left[0], False, 1 - s.estimate.regret[left[0]])

        gap = s.gap

        def expected(m):
            return min(gap, s.estimate.switch[s.program.base, m])

        choice = max(left, key=expected) if adaptive else left[0]
        return Proposal("constructor", choice, False, expected(choice))


class Refiner:
    """Prioritize the bottleneck identified in the latest verified answer."""

    def propose(self, s: State, edits=None) -> Proposal | None:
        if edits is None:
            edits = s.remaining_edits()
        if not edits:
            return None
        op = edits[0]
        gain = s.estimate.repair[s.program.base, op]
        return Proposal("refiner", op, True, min(gain, s.gap), s.stale + 1)


class Specialist:
    """Learn which edits pay off from both training and this batch's feedback."""

    def __init__(self):
        self.memory = {}

    def propose(self, s: State, edits=None) -> Proposal | None:
        if edits is None:
            edits = s.remaining_edits()
        if not edits:
            return None
        gap, kind = s.gap, family(s.case)

        def gain(op):
            seen, total = self.memory.get((kind, op), (0, 0.0))
            prior = s.estimate.repair[s.program.base, op]
            return min(gap, (4 * prior + total) / (4 + seen))

        op = max(edits, key=gain)
        return Proposal("specialist", op, True, gain(op), s.stale + 1)

    def observe(self, state, proposal, improvement):
        if proposal.edit:
            key = (family(state.case), proposal.operation)
            seen, total = self.memory.get(key, (0, 0.0))
            self.memory[key] = (seen + 1, total + improvement)


# Greedy portfolio order calibrated once on 1,024 training cases per family.
STATIC = {
    "schedule": ("subset_fit", "slack", "longest", "dynamic_target", "difference", "best_fit"),
    "knapsack": ("branch", "value", "adjusted", "value_seed", "scarcity", "density"),
    "tour": ("savings", "farthest_insert", "cheapest_insert", "nearest"),
}


class Council:
    """Negotiate one action. Unselected proposals run no solver."""

    def __init__(self):
        self.constructor = Constructor()
        self.refiner = Refiner()
        self.specialist = Specialist()

    def proposals(self, s: State, mode: str) -> list[Proposal]:
        if s.complete:
            return []
        if mode == "static":
            for m in STATIC[family(s.case)]:
                if m not in s.tried:
                    return [Proposal("static", m, False, 0.0)]
            return []
        base = self.constructor.propose(s, adaptive=mode == "D")
        if s.program is None or mode in ("baseline", "A", "B"):
            return [base] if base else []
        edits = s.remaining_edits()
        direct = self.refiner.propose(s, edits)
        if mode == "C":
            choice = direct or base
            return [choice] if choice else []
        expert = self.specialist.propose(s, edits)
        nominees = {}
        for row in (direct, expert, base):
            if row is not None:
                key = row.edit, row.operation
                if key not in nominees or row.actor == "specialist":
                    nominees[key] = row

        def merit(row):
            value = row.expected_gain
            if row == direct:
                value *= 1.1
            if row.edit and s.stale == 0:
                value *= 1.15
            return value

        return sorted(nominees.values(), key=merit, reverse=True)

    @staticmethod
    def choose(state: State, options, advisor):
        if len(options) < 2 or advisor is None:
            return options[0], "local"
        api = library(state.case)
        ctx = {
            "family": family(state.case),
            "features": dict(
                zip(api.feature_names(state.case), api.features(state.case), strict=True)
            ),
            "incumbent": state.best,
            "bound": state.limit,
            "history": state.history[-6:],
            "options": [vars(p).copy() for p in options],
        }
        try:
            choice = advisor.choose(ctx)
            if type(choice) is int and 0 <= choice < len(options):
                return options[choice], "advisor"
        except ValueError:
            pass
        return options[0], "fallback"
