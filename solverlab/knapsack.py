"""Small 0/1 knapsacks. The exact dynamic program is reserved for evaluation."""

import random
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
    def upper_bound(self) -> int:
        # The fractional relaxation may take a fraction of the first item that
        # fails to fit. Integer objectives allow rounding its total value down.
        room, total = self.capacity, 0
        for i in by_density(self):
            w, v = self.items[i]
            if w > room:
                return total + v * room // w
            total += v
            room -= w
        return total


def value(case: Bag, choice: tuple[int, ...]) -> int:
    """Validate item IDs independently of how a candidate was constructed."""
    if not isinstance(choice, tuple) or any(
        type(i) is not int or not 0 <= i < len(case.items) for i in choice
    ):
        raise ValueError("invalid item index")
    if len(set(choice)) != len(choice):
        raise ValueError("repeated item")
    if sum(case.items[i][0] for i in choice) > case.capacity:
        raise ValueError("capacity exceeded")
    return sum(case.items[i][1] for i in choice)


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
    return _density_order(case.items)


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


def optimum(case: Bag) -> int:
    """Use dense capacity DP for small cases and Pareto states for wide weights."""
    capacity, items = case.capacity, case.items
    if capacity > 100_000:
        if capacity >= sum(w for w, _ in items):
            return sum(v for _, v in items)
        unit = gcd(*(w for w, _ in items))
        if unit > 1:
            capacity //= unit
            items = tuple((w // unit, v) for w, v in items)
        if capacity > 100_000:
            return _sparse_optimum(capacity, items)

    # Reverse capacity order prevents using any item more than once.
    dp = [0] * (capacity + 1)
    for weight, profit in items:
        for room in range(capacity, weight - 1, -1):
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
