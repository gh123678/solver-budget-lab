"""Small 0/1 knapsacks. The exact dynamic program is reserved for evaluation."""

import random
from bisect import bisect_right
from dataclasses import dataclass
from functools import cached_property
from math import gcd


@dataclass(frozen=True)
class Bag:
    capacity: int
    items: tuple[tuple[int, int], ...]  # (weight, value)

    def __post_init__(self):
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("positive integer capacity required")
        if not self.items or any(
            type(w) is not int or type(v) is not int or not 0 < w <= self.capacity or v <= 0
            for w, v in self.items
        ):
            raise ValueError("each positive integer item must fit on its own")

    @cached_property
    def _order(self) -> tuple[int, ...]:
        return tuple(_density_order(self.items))

    @cached_property
    def _fractional(self) -> tuple[int, int, int]:
        """Return scaled upper value, denominator and marginal price numerator."""
        room, total = self.capacity, 0
        for i in self._order:
            w, v = self.items[i]
            if w > room:
                return total * w + v * room, w, v
            total += v
            room -= w
        return total, 1, 0

    @cached_property
    def upper_bound(self) -> int:
        upper, scale, _ = self._fractional
        return upper // scale


def value(case: Bag, choice: tuple[int, ...]) -> int:
    """Validate item IDs independently of how a candidate was constructed."""
    if not isinstance(choice, tuple):
        raise ValueError("invalid item index")
    weight = profit = 0
    seen = set()
    for i in choice:
        if type(i) is not int or not 0 <= i < len(case.items):
            raise ValueError("invalid item index")
        if i in seen:
            raise ValueError("repeated item")
        seen.add(i)
        w, p = case.items[i]
        weight += w
        profit += p
    if weight > case.capacity:
        raise ValueError("capacity exceeded")
    return profit


def _density_order(items, *, reverse=True) -> list[int]:
    """Sort exactly by value / weight, without creating a Fraction per item.

    If W is the largest weight, unequal densities differ by at least 1/W²
    because their cross-product difference is a nonzero integer. Multiplying
    by W² and flooring therefore preserves both strict order and exact ties.
    """
    scale = max(w for w, _ in items) ** 2
    return sorted(
        range(len(items)),
        key=lambda i: (items[i][1] * scale) // items[i][0],
        reverse=reverse,
    )


def by_density(case: Bag) -> list[int]:
    # Some constructors reorder their own list. Keep the shared order immutable.
    return list(case._order)


def _fill(case: Bag, order, first: int | None = None) -> tuple[int, tuple[int, ...]]:
    """Track internal profit while packing. The public validator recomputes it."""
    choice = [] if first is None else [first]
    room = case.capacity if first is None else case.capacity - case.items[first][0]
    total = 0 if first is None else case.items[first][1]
    for i in order:
        weight, profit = case.items[i]
        if i != first and weight <= room:
            choice.append(i)
            room -= weight
            total += profit
            if room == 0:
                break
    return total, tuple(choice)


def in_order(case: Bag) -> tuple[int, ...]:
    return _fill(case, range(len(case.items)))[1]


def density(case: Bag) -> tuple[int, ...]:
    total, greedy = _fill(case, by_density(case))
    single = max(range(len(case.items)), key=lambda i: case.items[i][1])
    return greedy if total >= case.items[single][1] else (single,)


def multi_start(case: Bag) -> tuple[int, ...]:
    """Reproduce the best forced start, including first-in-order tie breaking.

    At the first item that does not fit, let its density be p / w. A fractional
    packing takes all denser items and pays that rate for the residual room.
    Forcing a later item (a, b) into a packing reduces that upper bound by at
    least a * p / w - b. Compare scaled integers to avoid rounding near ties.
    """
    order = by_density(case)
    best, winner = _fill(case, order)
    room, prefix = case.capacity, 0
    for k in range(len(order)):
        w, p = case.items[order[k]]
        if w > room:
            break
        prefix += p
        room -= w
    else:
        return winner
    upper = prefix * w + room * p
    if upper < (best + 1) * w:
        return winner

    # Moving a selected item to the front preserves the original greedy set.
    # Already skipped items have no more room, and selected ones still fit.
    original = winner
    for i in order[k:]:
        a, b = case.items[i]
        if upper + b * w - a * p < (best + 1) * w or i in original:
            continue
        total, choice = _fill(case, order, i)
        if total > best:
            best, winner = total, choice
            if upper < (best + 1) * w:
                break
    return winner


BRANCH_LIMIT = 64


@dataclass
class BranchStats:
    expanded: int = 0
    complete: bool = False
    profit: int = 0


def branch(case: Bag, stats: BranchStats | None = None) -> tuple[int, ...]:
    """Explore at most 64 alternative density prefixes with integer bounds."""
    order = case._order
    upper, scale, price = case._fractional
    best, winner = _fill(case, order)
    slack = upper - (best + 1) * scale
    expanded = 0
    stack = []
    if slack >= 0:
        fields = []
        for i in order:
            w, v = case.items[i]
            fields.append((i, w, v, v * scale - w * price))
        # A node stores the next item, free capacity, profit, cumulative
        # loss against the fractional relaxation, and the selected bits.
        stack.append((0, case.capacity, 0, 0, 0))
        best_mask = 0
        while stack and expanded < BRANCH_LIMIT:
            pos, room, total, loss, mask = stack.pop()
            if loss > slack:
                continue
            expanded += 1
            while pos < len(fields):
                i, w, v, margin = fields[pos]
                pos += 1
                # The remaining items have density at most v/w.
                if (best + 1 - total) * w > room * v:
                    break
                # Including a negative margin, or skipping a positive one,
                # spends part of the gap to the next integer improvement.
                if w <= room and loss - margin <= slack:
                    if loss + margin <= slack:
                        stack.append((pos, room, total, loss + max(0, margin), mask))
                    room -= w
                    total += v
                    mask |= 1 << i
                    if margin < 0:
                        loss -= margin
                elif margin > 0:
                    loss += margin
                    if loss > slack:
                        break
            if total > best:
                best, best_mask = total, mask
                slack = upper - (best + 1) * scale
                if slack < 0:
                    break
        if best_mask:
            winner = tuple(i for i in order if best_mask >> i & 1)
    if stats is not None:
        stats.expanded = expanded
        stats.profit = best
        stats.complete = slack < 0 or not stack
    return winner


def _bundles(items, indices, room):
    """Enumerate one half of a bounded exchange, at most 64 subsets."""
    rows = [(0, 0, ())]
    for i in indices:
        w, v = items[i]
        rows += [(a + w, b + v, taken + (i,)) for a, b, taken in rows if a + w <= room]
    return rows


_EXCHANGE_WIDTH = 12


def _flips(case, current, best):
    upper, weight, price = case._fractional
    # Measured in units of 1/weight. Each flip against density order
    # consumes its margin from the fractional bound. Fix unaffordable
    # flips, then prioritize decisions already going against that order.
    slack = upper - (best + 1) * weight
    if slack < 0:
        return []
    chosen = set(current)
    flips = []
    for i, (a, b) in enumerate(case.items):
        margin = b * weight - a * price
        cost = margin if i in chosen else -margin
        if cost <= slack:
            flips.append((cost, i))
    return flips


def exchange_is_complete(case: Bag, current: tuple[int, ...], best: int) -> bool:
    """Check coverage using the BEFORE state. No subsets are evaluated here."""
    # A strict improvement cannot differ at any excluded index. If all
    # remaining indices fit in the window, exchange considers every possible
    # improvement. A smaller window provides no such guarantee.
    return (
        len(case.items) <= _EXCHANGE_WIDTH
        or case._fractional[2] == 0
        or len(_flips(case, current, best)) <= _EXCHANGE_WIDTH
    )


def exchange(case: Bag, current: tuple[int, ...]) -> tuple[int, ...]:
    """Repack up to 12 items around the cutoff, or take all if all fit."""
    best = value(case, current)
    items = case.items
    if case._fractional[2] == 0:
        return current if len(current) == len(items) else tuple(range(len(items)))
    flips = _flips(case, current, best)
    if not flips:
        return current
    free = [i for _, i in sorted(flips)[:_EXCHANGE_WIDTH]]
    fixed = tuple(i for i in current if i not in free)
    room = case.capacity - sum(items[i][0] for i in fixed)
    start = sum(items[i][1] for i in fixed)
    half = len(free) // 2

    # Prefix maxima over the lighter half-bundles give the best affordable
    # partner for every subset of the other half. No capacity-sized table.
    weights, gains = [], []
    for w, v, part in sorted(_bundles(items, free[:half], room)):
        if not gains or v > gains[-1][0]:
            weights.append(w)
            gains.append((v, part))
    answer = current
    for w, v, part in _bundles(items, free[half:], room):
        gain, partner = gains[bisect_right(weights, room - w) - 1]
        if start + v + gain > best:
            best = start + v + gain
            answer = fixed + part + partner
    return answer


SOLVERS = {"arrival": in_order, "density": density, "multi_start": multi_start}


def _sparse_optimum(capacity, items):
    """Keep only strictly improving profits as total weight increases."""
    frontier = {0: 0}
    for w, p in items:
        merged = frontier.copy()
        for weight, profit in frontier.items():
            load = weight + w
            if load <= capacity and profit + p > merged.get(load, -1):
                merged[load] = profit + p
        frontier = {}
        best = -1
        for load in sorted(merged):
            if merged[load] > best:
                best = frontier[load] = merged[load]
    return best


def _exact_core(case: Bag) -> tuple[int, int, int, tuple[tuple[int, int], ...]]:
    """Restrict the DP to items that could take part in a strict improvement."""
    items = case.items
    room = case.capacity
    best = 0
    pivot = None
    for i in by_density(case):
        weight, profit = items[i]
        if weight <= room:
            room -= weight
            best += profit
        elif pivot is None:
            pivot = weight, profit
    if pivot is None:
        return best, 0, 0, ()

    # At any nonnegative price p/w, w times the profit is bounded by
    # capacity*p + sum(max(0, margin)). This holds for any order. Omitting
    # a positive margin or taking a negative one costs its absolute value.
    w, p = pivot
    margins = [v * w - a * p for a, v in items]
    room = case.capacity
    slack = room * p + sum(x for x in margins if x > 0) - (best + 1) * w
    if slack < 0:
        return best, 0, 0, ()
    fixed = 0
    core = []
    for item, margin in zip(items, margins, strict=True):
        if margin > slack:
            room -= item[0]
            fixed += item[1]
        elif margin >= -slack:
            core.append(item)
    return best, fixed, room, tuple(item for item in core if item[0] <= room)


def _min_weight(capacity, items, total):
    """Use profit as the state coordinate when weights span a very wide range."""
    dp = [capacity + 1] * (total + 1)
    dp[0] = 0
    reach = 0
    for weight, profit in items:
        reach += profit
        for goal in range(reach, profit - 1, -1):
            candidate = dp[goal - profit] + weight
            if candidate < dp[goal]:
                dp[goal] = candidate
    return next(goal for goal in range(total, -1, -1) if dp[goal] <= capacity)


def optimum(case: Bag) -> int:
    """Return the exact objective without using any candidate solver's scores."""
    weight_sum = sum(w for w, _ in case.items)
    if case.capacity >= weight_sum:
        return sum(v for _, v in case.items)
    # Very small tables are cheaper to fill than to presort.
    if case.capacity * len(case.items) < 256:
        return _weight_dp(case.capacity, case.items, weight_sum)
    best, fixed, room, items = _exact_core(case)
    if room < 0:
        return best
    weight_sum = sum(w for w, _ in items)
    if room >= weight_sum:
        return max(best, fixed + sum(v for _, v in items))
    unit = gcd(*(w for w, _ in items))
    if unit > 1:
        room //= unit
        items = tuple((w // unit, v) for w, v in items)
    # For wide tables, consider the other axis. On average a profit pass
    # reaches about half the total profit. Tiny tables need no extra scan.
    if room > 256:
        scale = gcd(*(p for _, p in items))
        total = sum(p for _, p in items) // scale
        if total <= min(2 * room, 100_000):
            reduced = items if scale == 1 else tuple((w, p // scale) for w, p in items)
            return max(best, fixed + scale * _min_weight(room, reduced, total))
    if room <= 100_000:
        extra = _weight_dp(room, items, weight_sum // unit)
    else:
        extra = _sparse_optimum(room, items)
    return max(best, fixed + extra)


def _weight_dp(capacity, items, remaining):
    # After this step, the remaining items can reduce the final lookup
    # by at most their combined weight. Heavier items first narrow this band.
    # A descending update prevents using an item more than once.
    dp = [0] * (capacity + 1)
    for weight, profit in sorted(items, reverse=True):
        remaining -= weight
        first = max(weight, capacity - remaining)
        for room in range(capacity, first - 1, -1):
            candidate = dp[room - weight] + profit
            if candidate > dp[room]:
                dp[room] = candidate
    return dp[-1]


@dataclass(frozen=True)
class Profile:
    count: int
    pattern: str
    capacity_percent: int


def profiles(seed: int) -> tuple[Profile, ...]:
    patterns = ("mixed", "rising", "falling", "heavy", "correlated")
    rows = [
        Profile(n, pattern, share) for n, share in ((12, 28), (20, 43)) for pattern in patterns
    ]
    random.Random(f"bags-order-{seed}").shuffle(rows)
    return tuple(rows)


def cases(seed: int, task: int, profile: Profile, split: str) -> tuple[Bag, ...]:
    size = {"dev": 4, "test": 6}[split]
    rng = random.Random(f"bags-{seed}-{task}-{split}")
    batch = []
    for _ in range(size):
        items = [(rng.randint(1, 35), rng.randint(1, 60)) for _ in range(profile.count)]
        if profile.pattern in ("rising", "falling"):
            order = _density_order(items, reverse=profile.pattern == "falling")
            items = [items[i] for i in order]
        elif profile.pattern == "heavy":
            items.sort(key=lambda p: -p[0])
        elif profile.pattern == "correlated":
            items = [(w, w + rng.randint(1, 8)) for w, _ in items]
        weights = [w for w, _ in items]
        capacity = max(max(weights), sum(weights) * profile.capacity_percent // 100)
        batch.append(Bag(capacity, tuple(items)))
    return tuple(batch)
