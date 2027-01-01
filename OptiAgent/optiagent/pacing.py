"""Causal estimates for optional timed search. The judge still checks real time."""

from . import allocation, knapsack, tour
from .agents import Proposal


def hints(case):
    """Estimated first trial cost in ns, fast and standard, plus room for a repair."""
    if isinstance(case, tour.Tour):
        n = len(case.distances)
        return (28_000 + 28 * n * n, 95_000 + 10_000 * n + 105 * n * n, 55_000 + 3000 * n)
    if isinstance(case, knapsack.Bag):
        n = len(case.items)
        return (18_000 + 550 * n, 61_000 + 1680 * n, 0)
    n, m = len(case.jobs), case.machines
    extra = max(0, m - 5) if n > m else 0
    return (22_000 + 750 * n, 105_000 + n * (3850 + 1120 * extra), 0)


def repair_ns(case, op):
    if isinstance(case, tour.Tour):
        n = len(case.distances)
        if op in ("savings", "priced_path", "cross_path", "farthest_insert", "cheapest_insert"):
            return 85_000 + 480 * n * n
        if op == "spread_path":
            return 140_000 + 7400 * n + 150 * n * n
        if op == "two_opt":
            return 70_000 + 7900 * n
        if op in ("cross_links", "resume_links"):
            return 295_000 + 7300 * n
        if op == "pair_move":
            return 215_000 + 4800 * n
        return 80_000 + 3400 * n
    if isinstance(case, knapsack.Bag):
        n = len(case.items)
        if op == "wide_exchange":
            return 590_000
        if op == "balanced_exchange":
            return 1_500_000
        if op == "item_count":
            return 90_000 + 3800 * n
        return 110_000 + 2100 * n
    n = len(case.jobs)
    if op == "three_machines":
        return 530_000
    if op == "group_swap":
        return 140_000 + 15100 * n
    if op == "equal_load":
        return 100_000 + 18_000 * n
    if op in ("rebalance", "subset_fit", "bounded_fit", "partition_fit"):
        return 250_000 + 950 * n * min(case.machines, n)
    return 95_000 + 4600 * n


# With a tight deadline, the same few reversal scans tend to help a
# nearest-neighbor walk more than a route that has already had twelve
# scans. These are queue priorities, not predicted objective values.
_QUICK_PRIORITY = {"nearest": 2.75, "quick_turn": 2.5, "quick_path": 2.25, "fast_join": 2.0}


def quick_priority(s):
    if s.quick_route == "unit_edges" and s.program:
        return _QUICK_PRIORITY.get(s.program.base, 2.0)
    return 2.0 + s.gap


class Pace:
    """Reserve fast starts and select one replayable operation at a time.

    The estimates are rounded first-pass and edit costs in nanoseconds,
    calibrated on development batches. A moving ratio adapts to a faster
    or slower processor. We never measure a trial before assigning it.
    """

    def __init__(self, states, limit_ns=None):
        self.fast = self.full = self.polish = 0
        for s in states:
            low, high, spare = hints(s.case)
            self.fast += low
            self.full += high
            self.polish += spare
        # Protect first-pass coverage and a modest allowance for later
        # repairs. In a rushed batch even its last task may otherwise spend
        # the remaining time on an extra proof instead of an earlier repair.
        self.counts = limit_ns is None or limit_ns >= self.full + self.polish + 225_000 * len(
            states
        )
        self.multiple = len(states) > 1
        # Expensive scoring needs room for repairs after the fast starts.
        # A partial edge sort can pay off earlier. Check its own cost and
        # the time still reserved for later tasks again at dispatch.
        self.has_margin = (
            limit_ns is None or limit_ns >= self.fast + 55_000 * len(states) + 0.2 * self.polish
        )
        self.can_join = self.has_margin or (
            self.multiple and limit_ns >= self.fast + 15_000 * len(states)
        )
        self.scale = 1.0
        self.samples = self.hint = self.blocked = 0

    def observe(self, elapsed):
        """Update after a first attempt. A static clock conveys no timing data."""
        if self.hint and elapsed > 0:
            ratio = max(0.72, min(2.5, elapsed / self.hint))
            self.scale = 0.75 * self.scale + 0.25 * ratio
            self.samples += 1
        self.hint = 0

    def _start(self, s, remaining):
        case = s.case
        low, high, spare = hints(case)
        # A deferred task can make room for a task outside the original
        # trial quota. Never reserve a negative amount for such extra tasks.
        self.full = max(0, self.full - high)
        self.fast = max(0, self.fast - low)
        # Limit optimism when the first few tasks happen to be unusually easy.
        free = remaining / max(0.9, self.scale)
        route = isinstance(case, tour.Tour)
        if route and len(case.distances) > 18:
            n = len(case.distances)
            low = 24_000 + (19 if self.multiple else 66) * n * n
        if self.samples and free < 0.64 * low:
            self.polish = max(0, self.polish - spare)
            self.blocked += 1
            return None

        quick = free < self.fast + high + self.polish
        if route:
            quick = quick or free < self.full + high
            # Hold the constructor and repair family fixed across later visits.
            s.use_bridges = not quick and (
                self.counts
                or (self.multiple and free > self.full + high + self.polish + 450_000)
            )
            op = "nearest"
            if not quick:
                self.polish = max(0, self.polish - spare)
            elif len(case.distances) > 18:
                # Every edge in this domain has positive integer length.
                s.quick_route = "unit_edges" if self.multiple else "outgoing"
                n = len(case.distances)
                scans = 20_000 + 1_500 * n
                join = 44_000 + 2750 * n + 21 * n * n
                keep = min(230_000, self.polish)
                if self.multiple:
                    keep = min(keep, 80_000 + 800 * n)
                if self.can_join and free >= self.fast + join + keep:
                    op = "fast_join"
                    low = join
                elif free >= self.fast + low + scans + min(200_000, self.polish):
                    op = "quick_path"
                    low += scans
                elif free >= self.fast + low + scans * 0.5:
                    op = "quick_turn"
                    low += scans // 2
        elif isinstance(case, knapsack.Bag):
            op = "density"
        else:
            # A full subset search may need several fills for every machine.
            # Use a bounded exchange when the simplest schedule leaves room.
            if case.machines >= 5 or not self.has_margin:
                quick = quick or free < self.full + high + self.polish
            # The count proof and the extra exchanges are optional. Make
            # the choice before the first trial and hold it fixed for the
            # rest of this schedule, including offline replay of its recipe.
            extra = 85_000 + 1050 * len(case.jobs)
            if quick or not self.counts or free < self.full + high + self.polish + extra:
                s.use_counts = False
            elif s.use_counts:
                high += extra
            # In between quick and full schedules, keep the bounded pair
            # exchanges and skip the more variable repeated subset fills.
            if not quick and not s.use_counts and len(case.jobs) >= 16:
                self.hint = 80_000 + 3800 * len(case.jobs)
                return Proposal("coverage", "pair_balance", False, 0.0)
            medium = 55_000 + 1920 * len(case.jobs)
            if quick and free > self.fast + medium + min(225_000, self.polish):
                self.hint = medium
                return Proposal("coverage", "quick_balance", False, 0.0)
            op = "longest"
        self.hint = low if quick else high
        if quick:
            return Proposal("coverage", op, False, 0.0)
        return allocation.next_action(s)

    def propose(self, s, deadline, clock):
        if not s.history:
            return self._start(s, deadline - clock())
        if s.quick_route and (len(s.history) > 1 or not self.samples):
            # Defer the spanning tree until the next visit after a quick
            # repair. Final independent validation always uses the full bound.
            cost = 50_000 + 275 * len(s.case.distances) ** 2
            if self.samples and deadline - clock() < cost * self.scale:
                self.blocked += 1
                return None
            s.quick_route = None
            if s.best == s.full_limit:
                return None
        if (
            len(s.history) == 1
            and s.program
            and s.program.base in ("nearest", "quick_path", "quick_turn", "fast_join")
        ):
            proposal = Proposal("refiner", "two_opt", True, 0.0)
        else:
            proposal = allocation.next_action(s)
        if proposal is None or not self.samples:
            return proposal

        available = (deadline - clock()) / self.scale - 33_000
        if proposal.operation == "spread_path" and available < repair_ns(s.case, "spread_path"):
            proposal = allocation.next_action(s, allow_spread=False)
            if proposal is None:
                self.blocked += 1
                return None
        if proposal.operation == "two_opt" and s.quick_route and len(s.history) == 1:
            n = len(s.case.distances)
            self.polish = max(0, self.polish - hints(s.case)[2])
            available -= min(self.polish, max(0, available * 0.52))
            pivots = int((available - 59_000) // (27_000 + n * 325))
            if pivots >= 4 and tour.irregular(s.case, s.solution):
                return Proposal("refiner", "pivot_polish", True, 0.0, min(8, pivots))
            if available >= 110_000 + n * 8700:
                return proposal
            moves = int((available - 42_000) // (3000 + n * 182))
            if moves >= 1:
                return Proposal("refiner", "edge_polish", True, 0.0, min(moves, 8))
        elif available >= repair_ns(s.case, proposal.operation):
            return proposal
        self.blocked += 1
        return None
