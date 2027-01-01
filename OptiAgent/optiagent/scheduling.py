"""Identical parallel machines. All job durations are positive integers."""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from heapq import heapreplace
from itertools import accumulate, combinations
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

    @cached_property
    def count_bound(self) -> int:
        """Bound the makespan by counting jobs in each descending prefix.

        For a prefix of (q - 1) * m + k jobs, 1 <= k <= m, the k machines
        with the most prefix jobs take at least q*k of them. Otherwise the
        k-th holds at most q-1 and the prefix cannot fit. Their aggregate
        load is at least the sum of the lightest q*k jobs in that prefix.

        Either one machine takes q+1 prefix jobs, or at least k machines
        take exactly q. In the latter case the heaviest of their jobs must
        share a machine with q-1 others. Take the weaker of those two bounds.
        """
        m, n = self.machines, len(self.jobs)
        result = self.lower_bound
        if m == 1 or m >= n:
            return result
        p = sorted(self.jobs, reverse=True)
        sums = list(accumulate(p, initial=0))
        for end in range(m + 1, n + 1):
            blocks, tail = divmod(end - 1, m)
            q, k = blocks + 1, tail + 1
            start = end - q * k
            total = sums[end] - sums[start]
            result = max(result, (total + k - 1) // k)
            if k > 1:
                crowded = sums[end] - sums[end - q - 1]
                shared = p[start] + sums[end] - sums[end - q + 1]
                result = max(result, min(crowded, shared))
        return result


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
    # The tuple order preserves the lowest-index tie break. Initially
    # the queue is already sorted. No more than n machines can be used.
    jobs = case.jobs
    free = [(0, m) for m in range(min(case.machines, len(jobs)))]
    assignment = [0] * len(jobs)
    for job in order:
        load, machine = free[0]
        assignment[job] = machine
        heapreplace(free, (load + jobs[job], machine))
    return tuple(assignment)


def in_order(case: Instance) -> Assignment:
    return _list_schedule(case, list(range(len(case.jobs))))


def longest_first(case: Instance) -> Assignment:
    order = sorted(range(len(case.jobs)), key=case.jobs.__getitem__, reverse=True)
    return _list_schedule(case, order)


def quick_balance(case: Instance) -> Assignment:
    """Single moves and swaps for a time-constrained first pass."""
    return _polish(case, longest_first(case), case.lower_bound, pairs=False)


def _paired(jobs, parts, source, peers, load, limit):
    """After a stall, consider trading two jobs for one in either direction."""
    best, choice = 0, None
    for dest in peers:
        gap = load[source] - load[dest]
        if gap < 2 * (best + 1):
            break
        for first, second in ((source, dest), (dest, source)):
            for a, b in combinations(parts[first], 2):
                pair = jobs[a] + jobs[b]
                for c in parts[second]:
                    delta = pair - jobs[c] if first == source else jobs[c] - pair
                    if best < delta < gap - best:
                        best = min(delta, gap - delta)
                        give, take = ((a, b), (c,)) if first == source else ((c,), (a, b))
                        choice = dest, give, take, delta
                    limit -= 1
                    if not limit:
                        return choice, limit
    return choice, limit


def _polish(case: Instance, initial: Assignment, target: int, *, pairs: bool) -> Assignment:
    """Reduce a pair peak by min(net transfer, load difference - transfer).

    Improving a pair can make progress even when a third machine keeps
    the global peak unchanged. All exchanges share one comparison limit.
    """
    rounds, limit, peers = 20, 1400, 12
    jobs, m = case.jobs, case.machines
    if m >= len(jobs) or m < 2:
        return initial
    parts = [[] for _ in range(m)]
    load = [0] * m
    for i, dest in enumerate(initial):
        parts[dest].append(i)
        load[dest] += jobs[i]
    begin = max(load)
    for _ in range(rounds):
        peak = max(load)
        if peak <= target:
            break
        source = load.index(peak)
        best, choice = 0, None
        pool = sorted(range(m), key=load.__getitem__)[:peers]
        for dest in pool:
            gap = peak - load[dest]
            if gap < 2 * (best + 1):
                break
            for a in parts[source]:
                left = jobs[a]
                if left <= best:
                    continue
                if left < gap - best:
                    best = min(left, gap - left)
                    choice = dest, (a,), (), left
                for b in parts[dest]:
                    amount = left - jobs[b]
                    if best < amount < gap - best:
                        best = min(amount, gap - amount)
                        choice = dest, (a,), (b,), amount
                    limit -= 1
                    if not limit:
                        break
                if not limit:
                    break
            if not limit:
                break
        if choice is None and pairs and limit:
            choice, limit = _paired(jobs, parts, source, pool, load, limit)
        if choice is None:
            break
        dest, give, take, amount = choice
        for a in give:
            parts[source].remove(a)
        for b in take:
            parts[dest].remove(b)
        parts[source].extend(take)
        parts[dest].extend(give)
        load[dest] += amount
        load[source] -= amount
        if not limit:
            break
    if max(load) >= begin:
        return initial
    plan = [0] * len(jobs)
    for k, part in enumerate(parts):
        for i in part:
            plan[i] = k
    return tuple(plan)


def balanced_start(case: Instance) -> Assignment:
    """A tighter starting peak for the subset probes."""
    return _polish(case, longest_first(case), case.count_bound, pairs=True)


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
