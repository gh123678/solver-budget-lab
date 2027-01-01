"""A bounded local 0/1 packing search with exact shortcuts for one or two densities."""

from bisect import bisect_right
from dataclasses import dataclass
from math import gcd

from . import knapsack

WINDOW = 18
FULL_WINDOW = 20
MAX_UNITS = 500_000
MAX_BITS = 32_000_000
TWO_GROUP_UNITS = 1024


@dataclass
class Effort:
    method: str = "window"
    variables: int = 0
    subsets: int = 0
    optimum: int | None = None
    exhausted: bool = False


def _profile(items, ids, cap):
    """Reachable weight units. One common density makes profit a function of weight."""
    scale = gcd(*(items[i][0] for i in ids))
    size = min(cap // scale, sum(items[i][0] for i in ids) // scale)
    if size > MAX_UNITS or (size + 1) * len(ids) > MAX_BITS:
        return None
    mask = (1 << (size + 1)) - 1
    history = []
    bits = 1
    for i in sorted(ids, key=lambda i: items[i][0]):
        w = items[i][0] // scale
        new = (bits << w) & mask
        if new & ~bits:
            history.append((i, bits))
            bits |= new
        # With two groups, an intermediate weight can be better than the
        # largest one. Stop only after every reachable slot is present.
        if bits == mask:
            break

    def pick(target):
        answer = []
        for i, previous in reversed(history):
            if not previous >> target & 1:
                answer.append(i)
                target -= items[i][0] // scale
        if target != 0:
            raise ValueError("Unreachable profile weight")
        return tuple(answer)

    return bits, scale, pick


def _proportional(case):
    items, cap = case.items, case.capacity
    groups = {}
    for i, (w, v) in enumerate(items):
        unit = gcd(w, v)
        groups.setdefault((w // unit, v // unit), []).append(i)
        if len(groups) > 2:
            return None
    if len(groups) == 1:
        result = _profile(items, list(range(len(items))), cap)
        if result is None:
            return None
        bits, scale, pick = result
        top = bits.bit_length() - 1
        w, v = items[0]
        return pick(top), top * scale * v // w, 1, bits.bit_count()

    # Avoid building an oversized table even if just one group is too wide.
    for ids in groups.values():
        scale = gcd(*(items[i][0] for i in ids))
        if min(cap, sum(items[i][0] for i in ids)) // scale > TWO_GROUP_UNITS:
            return None
    left, right = groups.values()
    first = _profile(items, left, cap)
    second = _profile(items, right, cap)
    if first is None or second is None:
        return None
    a, wa, pick_left = first
    b, wb, pick_right = second
    # Each reduced denominator divides the gcd of the group's weights.
    va = wa * items[left[0]][1] // items[left[0]][0]
    vb = wb * items[right[0]][1] // items[right[0]][0]
    total = a.bit_count() + b.bit_count()
    best = -1
    while a:
        i = a.bit_length() - 1
        a ^= 1 << i
        top = min(b.bit_length(), 1 + (cap - i * wa) // wb)
        j = (b & ((1 << top) - 1)).bit_length() - 1
        profit = i * va + j * vb
        if profit > best:
            best = profit
            pair = i, j
    return pick_left(pair[0]) + pick_right(pair[1]), best, 2, total


def _join(items, free, room, threshold):
    """Combine two lists of feasible half-subsets in at most 1024 entries each.

    Each nonnegative integer stores weight, profit and a selection mask, in
    decreasing significance. The two masks are disjoint. The profit field
    holds the sum of ALL free values. Hence adding the halves cannot carry
    into the next field, and ordinary integer ordering sorts by weight.
    """
    n = len(free)
    bits = n + sum(items[i][1] for i in free).bit_length()
    tail = (1 << bits) - 1
    limit = ((room + 1) << bits) - 1

    def enumerate_half(start, end):
        seen = [0]
        for index in range(start, end):
            w, v = items[free[index]]
            entry = (w << bits) + (v << n) + (1 << index)
            stop = limit - entry
            if stop >= 0:
                seen.extend([x + entry for x in seen if x <= stop])
        return seen

    left = enumerate_half(0, n // 2)
    right = enumerate_half(n // 2, n)
    keys = []
    gains = []
    for code in sorted(left):
        value = code & tail
        if not gains or value > gains[-1]:
            keys.append(code)
            gains.append(value)

    # Equal profit must not replace the incumbent, even with a larger mask.
    best = ((threshold + 1) << n) - 1
    for code in right:
        score = (code & tail) + gains[bisect_right(keys, limit - code) - 1]
        if score > best:
            best = score
    return best >> n, best & ((1 << n) - 1), len(left) + len(right)


def exchange(case, incumbent, stats=None):
    """Reconsider an affordable window, preserving the validated incumbent."""
    current = knapsack.value(case, incumbent)
    stats = Effort() if stats is None else stats
    stats.method, stats.variables, stats.subsets, stats.optimum = "window", 0, 0, None
    stats.exhausted = False
    if case.upper_bound <= current:
        stats.method = "fractional"
        stats.optimum = current
        return incumbent
    items = case.items
    if case._fractional[2] == 0:
        stats.method = "all"
        stats.optimum = sum(v for w, v in items)
        return tuple(range(len(items)))

    result = _proportional(case)
    if result is not None:
        answer, best, groups, work = result
        stats.method = "one_density" if groups == 1 else "two_densities"
        stats.variables = len(items)
        stats.subsets = work
        stats.optimum = best
        return answer if best > current else incumbent

    # Larger windows are reserved for cases where the extra work covers
    # all potentially improving decisions, so no further edit is needed.
    flips = knapsack._flips(case, incumbent, current)
    width = FULL_WINDOW if len(flips) <= FULL_WINDOW else WINDOW
    free = [i for _, i in sorted(flips)[:width]]
    stats.variables = len(free)
    if not free:
        stats.optimum = current
        return incumbent
    variable = set(free)
    fixed = tuple(i for i in incumbent if i not in variable)
    base = sum(items[i][1] for i in fixed)
    room = case.capacity - sum(items[i][0] for i in fixed)
    gain, mask, stats.subsets = _join(items, free, room, current - base)
    if len(free) == len(flips):
        stats.optimum = base + gain
    if base + gain <= current:
        return incumbent
    answer = fixed + tuple(i for j, i in enumerate(free) if mask >> j & 1)
    if stats.optimum is None:
        # Recomputing affordable indices only inspects the bound. When the
        # next search window is contained in the one just solved, another
        # call from this state cannot improve. A different successful edit
        # changes the fixed items and enables this action again.
        remaining = knapsack._flips(case, answer, base + gain)
        if all(i in variable for _, i in remaining):
            stats.optimum = base + gain
        else:
            width = FULL_WINDOW if len(remaining) <= FULL_WINDOW else WINDOW
            stats.exhausted = all(i in variable for _, i in sorted(remaining)[:width])
    return answer
