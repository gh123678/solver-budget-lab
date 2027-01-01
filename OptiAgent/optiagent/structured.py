"""Bounded, paid repairs for recognizable scheduling and packing cases."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

from . import knapsack, scheduling


@dataclass
class Effort:
    pairs: int = 0
    swaps: int = 0
    nodes: int = 0
    probes: int = 0
    upper: int | None = None
    windows: int = 0
    changes: int = 0
    split: bool = False
    compared: bool = False
    capped: bool = False


def suitable(case):
    """Cheap preconditions only. Choosing a repair never runs one."""
    repair = _specialist(case)
    if repair is None and isinstance(case, scheduling.Instance):
        n, m = len(case.jobs), case.machines
        if n >= 16 and m >= 4 and 2 * m <= n <= 5 * m:
            return "group_swap"
    return repair


def _specialist(case):
    if isinstance(case, scheduling.Instance):
        n, m = len(case.jobs), case.machines
        if n not in (3 * m, 4 * m) or not 12 <= n <= 60:
            return None
        target = case.lower_bound
        count = n // m
        if (
            sum(case.jobs) == m * target
            and max(case.jobs) + (count - 1) * min(case.jobs) <= target
            and min(case.jobs) + (count - 1) * max(case.jobs) >= target
        ):
            return "equal_load"
    elif isinstance(case, knapsack.Bag) and len(case.items) >= 20:
        weights = [w for w, _ in case.items]
        w0, v0 = case.items[0]
        if 4 * max(weights) <= 5 * min(weights) or (
            v0 >= w0 and all(v - w == v0 - w0 for w, v in case.items)
        ):
            return "item_count"
    return None


def _groups(jobs, count, target):
    """Enumerate a bounded number of disjoint-index triples or quadruples."""
    pairs = defaultdict(list)
    for j, b in enumerate(jobs):
        for i in range(j):
            total = jobs[i] + b
            if total < target:
                pairs[total].append((i, j))
    if count == 3:
        for i, a in enumerate(jobs):
            for j, k in pairs.get(target - a, ()):
                if j > i:
                    yield i, j, k
    else:
        remaining = 16_000
        for total, left in pairs.items():
            right = pairs.get(target - total, ())
            remaining -= len(left) * len(right)
            if remaining < 0:
                return
            for i, j in left:
                for k, z in right:
                    if j < k:
                        yield i, j, k, z


def equal_load(case, incumbent, stats=None):
    """Try a bounded exact cover. A failed probe cannot certify infeasibility."""
    peak = scheduling.makespan(case, incumbent)
    if suitable(case) != "equal_load" or peak <= case.lower_bound:
        return incumbent
    jobs = case.jobs
    n = len(jobs)
    by_job = [[] for _ in jobs]
    for j, row in enumerate(_groups(jobs, n // case.machines, case.lower_bound)):
        if j == 1200:
            break
        mask = sum(1 << i for i in row)
        for i in row:
            by_job[i].append(mask)
    if not all(by_job):
        return incumbent
    order = sorted(range(n), key=lambda i: len(by_job[i]))
    selection = []
    left = 60

    def cover(pending):
        nonlocal left
        if not pending:
            return True
        if not left:
            return False
        left -= 1
        options = None
        for i in order:
            if pending >> i & 1:
                rows = [row for row in by_job[i] if row & pending == row]
                if not rows:
                    return False
                if options is None or len(rows) < len(options):
                    options = rows
                    if len(rows) == 1:
                        break
        for row in options:
            selection.append(row)
            if cover(pending ^ row):
                return True
            selection.pop()
        return False

    solved = cover((1 << n) - 1)
    if stats is not None:
        stats.nodes = 60 - left
    if not solved:
        return incumbent
    return tuple(next(k for k, mask in enumerate(selection) if mask >> i & 1) for i in range(n))


def _options(durations, group):
    """Enumerate one or two jobs by index. The empty bundle allows a direct move."""
    pairs = 2 < len(group) <= 8
    choices = [(0, ())]
    for pos, i in enumerate(group):
        choices.append((durations[i], (i,)))
        if pairs:
            choices.extend((durations[i] + durations[j], (i, j)) for j in group[:pos])
    choices.sort()
    return choices, [v for v, _ in choices]


def _nearest(weights, removed, difference):
    """Choose the return weight nearest to removed - difference/2 using integers."""
    i = bisect_left(weights, removed - difference // 2)
    if i == len(weights) or (i and 2 * removed - difference <= weights[i - 1] + weights[i]):
        i -= 1
    return i


def group_swap(case, incumbent, stats=None):
    """Descend by trading bundles between one heavy machine and a lighter one.

    For a net transfer t from the heavier machine, its pair peak decreases
    by min(t, difference - t). A strict pair improvement reduces the sum
    of squared loads even if another machine still sets the global peak.
    Only a lower global peak is submitted to the judge.
    """
    initial = scheduling.makespan(case, incumbent)
    jobs, m = case.jobs, case.machines
    target = case.lower_bound
    if initial <= target or m < 2:
        return incumbent
    loads = [0] * m
    parts = [[] for _ in loads]
    for i, dest in enumerate(incumbent):
        loads[dest] += jobs[i]
        parts[dest].append(i)
    cache = {}

    def choices(k):
        if k not in cache:
            cache[k] = _options(jobs, parts[k])
        return cache[k]

    quiet = set()
    for _ in range(32):
        order = sorted(range(m), key=loads.__getitem__)
        src = next((k for k in reversed(order) if k not in quiet), None)
        if src is None or loads[src] <= target:
            break
        best = 0
        leaving, _ = choices(src)
        for dest in order[:12]:
            delta = loads[src] - loads[dest]
            half = delta // 2
            if half <= best:
                break
            active, weights = choices(dest)
            if stats is not None:
                stats.pairs += 1
            for w, out in leaving[1:]:
                if w <= best:
                    continue
                v, take = active[_nearest(weights, w, delta)]
                net = w - v
                if best < net < delta - best:
                    best = net if net <= half else delta - net
                    winner = dest, out, take, net
                    if best == half:
                        break
        if not best:
            quiet.add(src)
            if len(quiet) >= 6:
                break
            continue
        dest, out, take, shift = winner
        loads[src] -= shift
        loads[dest] += shift
        for pick, left, right in ((out, src, dest), (take, dest, src)):
            for i in pick:
                parts[left].remove(i)
                parts[right].append(i)
        quiet.clear()
        del cache[dest], cache[src]
        if stats is not None:
            stats.swaps += 1
    else:
        if stats is not None and max(loads) < initial:
            stats.capped = True
    if max(loads) >= initial:
        return incumbent
    answer = [0] * len(jobs)
    for k, group in enumerate(parts):
        for i in group:
            answer[i] = k
    return tuple(answer)


def _one_swap(items, light, cap, row, best):
    """Best feasible one-for-one exchange, even from a slightly overweight prefix."""
    load, profit, chosen = row
    if load <= cap and profit > best[0]:
        best = (profit, chosen)
    active = set(chosen)
    weights = []
    gains = []
    for i in light:
        if i not in active:
            w, v = items[i]
            if not gains or v > gains[-1][0]:
                weights.append(w)
                gains.append((v, i))
    gain = best[0]
    for i in chosen:
        w, v = items[i]
        j = bisect_right(weights, cap - load + w) - 1
        if j >= 0 and profit - v + gains[j][0] > gain:
            gain = profit - v + gains[j][0]
            drop, take = i, gains[j][1]
    if gain > best[0]:
        return gain, tuple(i for i in chosen if i != drop) + (take,)
    return best


def item_count(case, incumbent, stats=None):
    """Price a fixed item count, then test one smaller count if still promising.

    For price p/q >= 0, any feasible k items earn at most
    (p * capacity + sum of the k largest q*value - p*weight) // q.
    For *at most* k items, negative contributions are replaced by zero.
    Keep a separate bound for each processed count and for the remaining tail.
    """
    items, cap = case.items, case.capacity
    n = len(items)
    best = knapsack.value(case, incumbent), incumbent
    light = sorted(range(n), key=lambda i: (items[i][0], -items[i][1]))
    weight = 0
    max_count = 0
    for i in light:
        if weight + items[i][0] > cap:
            break
        weight += items[i][0]
        max_count += 1

    def totals(choice):
        return sum(items[i][0] for i in choice), sum(items[i][1] for i in choice), tuple(choice)

    top = sorted(light, key=lambda i: items[i][1], reverse=True)
    previous = 0
    remaining = case.upper_bound
    probes = 0
    for k in range(max_count, max(0, max_count - 2), -1):
        high = totals(top[:k])
        remaining = min(remaining, high[1])
        if remaining <= best[0]:
            break
        if high[0] <= cap:
            best = high[1], high[2]
            break
        low = totals(light[:k])
        upper = remaining
        for _ in range(8):
            probes += 1
            p = high[1] - low[1]
            q = high[0] - low[0]
            if p < 0 or q <= 0:
                raise ValueError("Price bracket invalid")
            scores = [q * v - p * w for w, v in items]
            choice = sorted(light, key=scores.__getitem__, reverse=True)[:k]
            current = totals(choice)
            score = q * current[1] - p * current[0]
            upper = min(upper, (p * cap + score) // q)
            remaining = min(
                remaining, (p * cap + sum(max(0, scores[i]) for i in choice[:-1])) // q
            )
            if current[0] <= cap and current[1] > best[0]:
                best = current[1], current[2]
            if upper <= best[0] or score <= q * low[1] - p * low[0]:
                break
            if current[0] <= cap:
                low = current
            else:
                high = current
        if upper > best[0]:
            best = _one_swap(items, light, cap, high, best)
        if upper > best[0]:
            best = _one_swap(items, light, cap, low, best)
        previous = max(previous, upper)
        if remaining <= best[0]:
            break
    if stats is not None:
        stats.probes = probes
        stats.upper = max(previous, remaining)
    return best[1]
