"""Small 0/1 knapsacks. The exact dynamic program is reserved for evaluation."""

import random
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property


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


def by_density(case: Bag) -> list[int]:
    return sorted(
        range(len(case.items)),
        key=lambda i: Fraction(case.items[i][1], case.items[i][0]),
        reverse=True,
    )


def fill(case: Bag, order, first: int | None = None) -> tuple[int, ...]:
    choice = [] if first is None else [first]
    room = case.capacity if first is None else case.capacity - case.items[first][0]
    for i in order:
        if i != first and case.items[i][0] <= room:
            choice.append(i)
            room -= case.items[i][0]
    return tuple(choice)


def in_order(case: Bag) -> tuple[int, ...]:
    return fill(case, range(len(case.items)))


def density(case: Bag) -> tuple[int, ...]:
    greedy = fill(case, by_density(case))
    single = max(range(len(case.items)), key=lambda i: case.items[i][1])
    return greedy if value(case, greedy) >= case.items[single][1] else (single,)


def multi_start(case: Bag) -> tuple[int, ...]:
    order = by_density(case)
    return max((fill(case, order, i) for i in order), key=lambda ids: value(case, ids))


SOLVERS = {"arrival": in_order, "density": density, "multi_start": multi_start}


def optimum(case: Bag) -> int:
    """Reverse capacity order prevents using any item more than once."""
    dp = [0] * (case.capacity + 1)
    for weight, profit in case.items:
        for room in range(case.capacity, weight - 1, -1):
            dp[room] = max(dp[room], dp[room - weight] + profit)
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
            items.sort(key=lambda p: Fraction(p[1], p[0]), reverse=profile.pattern == "falling")
        elif profile.pattern == "heavy":
            items.sort(key=lambda p: -p[0])
        elif profile.pattern == "correlated":
            items = [(w, w + rng.randint(1, 8)) for w, _ in items]
        weights = [w for w, _ in items]
        capacity = max(max(weights), sum(weights) * profile.capacity_percent // 100)
        batch.append(Bag(capacity, tuple(items)))
    return tuple(batch)
