"""Identical parallel machines. All job durations are positive integers."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Callable


@dataclass(frozen=True)
class Instance:
    machines: int
    jobs: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.machines) is not int or self.machines <= 0:
            raise ValueError("machines must be a positive integer")
        if not self.jobs or any(type(p) is not int or p <= 0 for p in self.jobs):
            raise ValueError("provide at least one positive integer duration")

    @property
    def lower_bound(self) -> int:
        average = (sum(self.jobs) + self.machines - 1) // self.machines
        return max(max(self.jobs), average)


Assignment = tuple[int, ...]
Solver = Callable[[Instance], Assignment]


def makespan(case: Instance, assignment: Assignment) -> int:
    """Check the complete assignment and recompute the largest machine load."""
    if not isinstance(assignment, tuple) or len(assignment) != len(case.jobs):
        raise ValueError("each job needs one machine")
    loads = [0] * case.machines
    for duration, machine in zip(case.jobs, assignment, strict=False):
        if type(machine) is not int or not 0 <= machine < case.machines:
            raise ValueError("machine index out of range")
        loads[machine] += duration
    return max(loads)


def _list_schedule(case: Instance, order: list[int]) -> Assignment:
    loads = [0] * case.machines
    assignment = [0] * len(case.jobs)
    for job in order:
        machine = loads.index(min(loads))
        assignment[job] = machine
        loads[machine] += case.jobs[job]
    return tuple(assignment)


def in_order(case: Instance) -> Assignment:
    return _list_schedule(case, list(range(len(case.jobs))))


def longest_first(case: Instance) -> Assignment:
    order = sorted(range(len(case.jobs)), key=lambda i: -case.jobs[i])
    return _list_schedule(case, order)


def quick_balance(case: Instance) -> Assignment:
    """Bounded exchanges for a time-constrained first pass.

    Moving net load d from the heaviest machine to another one reduces
    the maximum of this pair by min(d, gap-d). The pair must improve
    even when a third machine keeps the global peak unchanged.
    """
    rounds, limit, peers = 20, 1400, 12
    jobs, m = case.jobs, case.machines
    initial = longest_first(case)
    if m >= len(jobs) or m < 2:
        return initial
    parts = [[] for _ in range(m)]
    load = [0] * m
    for i, dest in enumerate(initial):
        parts[dest].append(i)
        load[dest] += jobs[i]
    target = case.lower_bound
    begin = max(load)
    for _ in range(rounds):
        peak = max(load)
        if peak <= target:
            break
        source = load.index(peak)
        best = 0
        # A peer closer in load cannot beat this reduction.
        for dest in sorted(range(m), key=load.__getitem__)[:peers]:
            gap = peak - load[dest]
            if gap < 2 * (best + 1):
                break
            for a in parts[source]:
                left = jobs[a]
                if left <= best:
                    continue
                if left < gap - best:
                    best = min(left, gap - left)
                    mark = a, None, dest, left
                for b in parts[dest]:
                    amount = left - jobs[b]
                    if best < amount < gap - best:
                        best = min(amount, gap - amount)
                        mark = a, b, dest, amount
                    limit -= 1
                    if not limit:
                        break
                if not limit:
                    break
            if not limit:
                break
        if not best:
            break
        a, b, dest, amount = mark
        parts[source].remove(a)
        parts[dest].append(a)
        if b is not None:
            parts[dest].remove(b)
            parts[source].append(b)
        load[dest] += amount
        load[source] -= amount
        if not limit:
            break
    if max(load) >= begin:
        return initial
    plan = [0] * len(jobs)
    for dst, part in enumerate(parts):
        for i in part:
            plan[i] = dst
    return tuple(plan)


def local_search(case: Instance) -> Assignment:
    """Improve an LPT schedule by single moves and pairwise swaps."""
    answer = list(longest_first(case))
    loads = [0] * case.machines
    for duration, machine in zip(case.jobs, answer, strict=False):
        loads[machine] += duration

    def rank(state: list[int]) -> tuple[int, ...]:
        # Among solutions with tied makespan, reduce the next heaviest load.
        return tuple(sorted(state, reverse=True))

    bound = case.lower_bound
    while (peak := max(loads)) > bound:
        best = rank(loads)
        change = None
        for i, src in enumerate(answer):
            if loads[src] != peak:
                continue
            for dst in range(case.machines):
                # Only a strict decrease of the larger affected load can improve rank.
                # Transferring the entire difference merely exchanges the two loads.
                if peak - loads[dst] <= case.jobs[i]:
                    continue
                moved = loads.copy()
                moved[src] -= case.jobs[i]
                moved[dst] += case.jobs[i]
                score = rank(moved)
                if score < best:
                    best, change = score, (i, dst, None, moved)
        for i, j in combinations(range(len(answer)), 2):
            a, b = answer[i], answer[j]
            if a == b:
                continue
            delta = case.jobs[i] - case.jobs[j]
            gap = loads[a] - loads[b]
            if not (0 < delta < gap or gap < delta < 0):
                continue
            swapped = loads.copy()
            swapped[a] -= delta
            swapped[b] += delta
            score = rank(swapped)
            if score < best:
                best, change = score, (i, b, j, swapped)
        if change is None:
            break
        i, dst, j, loads = change
        if j is not None:
            answer[j] = answer[i]
        answer[i] = dst
    return tuple(answer)


SOLVERS: dict[str, Solver] = {
    "arrival": in_order,
    "longest": longest_first,
    "local": local_search,
}


def optimum(case: Instance) -> int:
    """Small-instance reference for holdout scoring only.

    Binary search the capacity of each machine. At a fixed capacity, sorted
    residual room removes symmetric states for interchangeable machines.
    """
    jobs = sorted(case.jobs, reverse=True)
    lo = case.lower_bound
    hi = makespan(case, longest_first(case))

    @lru_cache(maxsize=None)
    def fits(index: int, room: tuple[int, ...]) -> bool:
        if index == len(jobs):
            return True
        duration = jobs[index]
        for k, available in enumerate(room):
            if available < duration or (k and available == room[k - 1]):
                continue
            remaining = list(room)
            remaining[k] -= duration
            if fits(index + 1, tuple(sorted(remaining))):
                return True
        return False

    while lo < hi:
        target = (lo + hi) // 2
        if fits(0, (target,) * case.machines):
            hi = target
        else:
            lo = target + 1
    fits.cache_clear()
    return lo
