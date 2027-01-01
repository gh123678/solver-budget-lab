"""The search interface has bounds, but never a reference solution."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from random import Random
from typing import TypeAlias

from . import knapsack, portfolio, scheduling, tour

Case: TypeAlias = scheduling.Instance | knapsack.Bag | tour.Tour
Solution: TypeAlias = tuple[int, ...]
FAMILIES = ("schedule", "knapsack", "tour")
MAX_NUMBER = 10**9


def family(case: Case) -> str:
    return {scheduling.Instance: "schedule", knapsack.Bag: "knapsack", tour.Tour: "tour"}[
        type(case)
    ]


def library(case: Case):
    return tour if isinstance(case, tour.Tour) else portfolio


def measure(case: Case, solution: Solution) -> int:
    if isinstance(case, tour.Tour):
        return tour.length(case, solution)
    if isinstance(case, knapsack.Bag):
        return knapsack.value(case, solution)
    return scheduling.makespan(case, solution)


def bound(case: Case) -> int:
    return case.upper_bound if isinstance(case, knapsack.Bag) else case.lower_bound


def better(case: Case, new: int, old: int) -> bool:
    return new > old if isinstance(case, knapsack.Bag) else new < old


def quality(case: Case, objective: int, reference: int) -> float:
    if isinstance(case, knapsack.Bag):
        return objective / reference
    return reference / objective


def signature(case: Case) -> str:
    return sha256(
        json.dumps(asdict(case), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _positive(n, top=MAX_NUMBER):
    if type(n) is not int or not 1 <= n <= top:
        raise ValueError(f"Expected an integer in [1,{top}]")
    return n


def _rows(data):
    if not isinstance(data, list) or not 1 <= len(data) <= 128:
        raise ValueError("Expected 1 to 128 entries")
    return data


def parse_case(data: dict) -> Case:
    if type(data) is not dict:
        raise ValueError("Case must be an object")
    if data.keys() == {"machines", "jobs"}:
        return scheduling.Instance(
            _positive(data["machines"], 128), tuple(_positive(v) for v in _rows(data["jobs"]))
        )
    if data.keys() == {"capacity", "items"}:
        rows = _rows(data["items"])
        if any(not isinstance(r, list) or len(r) != 2 for r in rows):
            raise ValueError("Items must be [weight,value] pairs")
        return knapsack.Bag(
            _positive(data["capacity"]), tuple((_positive(w), _positive(v)) for w, v in rows)
        )
    if data.keys() == {"distances"}:
        rows = _rows(data["distances"])
        if any(not isinstance(r, list) or len(r) != len(rows) for r in rows):
            raise ValueError("Expected a square matrix")
        if any(type(x) is not int or not 0 <= x <= MAX_NUMBER for r in rows for x in r):
            raise ValueError("Distances must be bounded nonnegative integers")
        return tour.Tour(tuple(map(tuple, rows)))
    raise ValueError("Expected machines/jobs, capacity/items or distances")


@dataclass(frozen=True)
class Task:
    name: str
    case: Case


def parse_batch(data) -> tuple[Task, ...]:
    if type(data) is not dict or data.keys() != {"tasks"}:
        raise ValueError("Expected a tasks array")
    result = []
    seen = set()
    for row in _rows(data["tasks"]):
        if not isinstance(row, dict) or row.keys() != {"name", "case"}:
            raise ValueError("Each task needs name and case")
        key = row["name"]
        if (
            not isinstance(key, str)
            or not key.strip()
            or len(key) > 100
            or not key.isprintable()
            or key in seen
        ):
            raise ValueError("Invalid or repeated task name")
        seen.add(key)
        result.append(Task(key, parse_case(row["case"])))
    return tuple(result)


def synthetic(kind: str, split: str, index: int) -> Case:
    """Seed namespaces keep evaluation examples out of the training pipeline."""
    if split not in {"train", "dev", "test", "shift", "sample"}:
        raise ValueError(split)
    seed = int.from_bytes(
        sha256(f"optia1/{kind}/{split}/{index}".encode()).digest()[:12], "big"
    )
    rng = Random(seed)
    shift = split == "shift"
    if kind == "tour":
        return tour.generate(seed, shift)
    mode = rng.randrange(5)
    if kind == "schedule":
        machines = rng.randint(3, 5) if shift else rng.randint(2, 4)
        n = rng.randint(12, 16) if shift else rng.randint(7, 13)
        jobs = []
        for _ in range(n):
            if shift:
                x = rng.randint(7, 18) if rng.random() < 0.68 else rng.randint(42, 70)
            elif mode == 0:
                x = rng.randint(10, 19)
            elif mode == 1:
                x = rng.choice((2, 5, 7, 8, 12))
            elif mode == 2:
                x = rng.randint(1, 8) ** 2
            else:
                x = rng.randint(1, 50)
            jobs.append(x)
        if mode == 4:
            jobs.sort()
        return scheduling.Instance(machines, tuple(jobs))
    if kind != "knapsack":
        raise ValueError(kind)
    n = rng.randint(24, 34) if shift else rng.randint(9, 21)
    pairs = []
    for _ in range(n):
        w = rng.randint(1, 90 if shift else 40)
        if shift:
            v = max(1, 120 - w + rng.randint(-25, 25)) if mode < 2 else w + rng.randint(1, 16)
        elif mode == 0:
            v = w + rng.randint(1, 6)
        elif mode == 1:
            v = max(1, w + rng.randint(-10, 10))
        elif mode == 2:
            v = rng.randint(11, 15)
        else:
            v = rng.randint(1, 65)
        pairs.append((w, v))
    fraction = rng.randint(11, 25) if shift else rng.randint(19, 64)
    weights = [p[0] for p in pairs]
    return knapsack.Bag(max(max(weights), sum(weights) * fraction // 100), tuple(pairs))


def batch(split: str, index: int, per_family: int = 3) -> tuple[Task, ...]:
    tasks = [
        Task(f"{kind}-{j + 1}", synthetic(kind, split, index * per_family + j))
        for kind in FAMILIES
        for j in range(per_family)
    ]
    Random(f"order/{split}/{index}").shuffle(tasks)
    return tuple(tasks)
