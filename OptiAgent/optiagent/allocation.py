"""Cheap, causal ranking of tasks that share one deterministic action order."""

from __future__ import annotations

import json
import math
from functools import cache
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from re import fullmatch

from . import cardinality
from .agents import STATIC, Proposal, State
from .domain import FAMILIES, family
from .model import _unique_keys

ALLOCATORS = ("gap", "recent", "focus", "learned")
CLASSIC_FIELDS = (
    "gap",
    "visits",
    "stalled",
    "last_gain",
    "total_gain",
    "size",
    "structure_1",
    "structure_2",
    "structure_3",
)
PRIOR_FIELDS = (*CLASSIC_FIELDS, "specialist_ready")
SCHEDULE_FIELDS = (*PRIOR_FIELDS, "group_swap_ready")
FIELDS = (*SCHEDULE_FIELDS, "wide_exchange_ready")
EDITS = {
    "schedule": ("rebalance", "move", "swap", "two_for_one", "redistribute"),
    "knapsack": ("exchange", "pair_in", "pair_out", "refill", "force"),
    "tour": ("pair_move", "two_opt", "relocate", "swap"),
}


def _balance_ready(s):
    # Try once just after the first window. Repeating after an accepted
    # change would revisit the same cardinality and supporting price.
    return (
        bool(s.history)
        and s.history[-1].get("operation") == "wide_exchange"
        and not any(row.get("operation") == "balanced_exchange" for row in s.history)
        and cardinality.suitable(s.case)
    )


def next_action(s: State) -> Proposal | None:
    """Only the task order varies between allocators, never the available work."""
    if s.complete or (s.best is not None and s.best == s.limit):
        return None
    k = family(s.case)
    if s.program is not None:
        if len(s.history) == 1 and k != "tour":
            repair = s.specialist
            if repair:
                return Proposal("specialist", repair, True, 0.0, s.stale + 1)
        if (
            k == "tour"
            and len(s.solution) <= 18
            and "pair_move" in s.attempted_edits
            and "farthest_insert" not in s.tried
        ):
            return Proposal("restart", "farthest_insert", False, 0.0)
        if k == "knapsack" and _balance_ready(s):
            return Proposal("refiner", "balanced_exchange", True, 0.0, s.stale + 1)
        for op in EDITS[k]:
            if op == "exchange" and len(s.case.items) >= 20:
                op = "wide_exchange"
            if op not in s.attempted_edits:
                return Proposal("refiner", op, True, 0.0, s.stale + 1)
    for name in STATIC[k]:
        if name == "subset_fit" and s.use_counts:
            name = "bounded_fit"
        if name not in s.tried:
            return Proposal("fixed", name, False, 0.0)
    return None


def _structure(s, kind, n):
    if kind == "tour":
        # The bypass saving at a city describes the incumbent only. No
        # alternative route, insertion, swap or solver is evaluated here.
        d, route = s.case.distances, s.solution
        edges = [d[route[i - 1]][v] for i, v in enumerate(route)]
        bypass = [edges[i - 1] + edges[i] - d[route[i - 2]][v] for i, v in enumerate(route)]
        return (
            sum(w < 0 for w in bypass) / n,
            sum(w for w in bypass if w > 0) / s.best,
            n * max(0, max(bypass)) / s.best,
        )
    if kind == "schedule":
        jobs = s.case.jobs
        return (n / s.case.machines, max(jobs) / s.best, len(set(jobs)) / n)
    weights = [w for w, _ in s.case.items]
    return (s.case.capacity / sum(weights), len(s.solution) / n, max(weights) / s.case.capacity)


def features(s: State, structure=True):
    visits = len(s.history)
    old = s.history[-2]["best"] if visits > 1 else None
    first = s.history[0]["best"]
    last = abs(s.best - old) / old if old else 0.0
    total = abs(s.best - first) / first if first else 0.0
    k = family(s.case)
    if k == "tour":
        n = len(s.case.distances)
    elif k == "schedule":
        n = len(s.case.jobs)
    else:
        n = len(s.case.items)
    core = (s.gap, visits, s.stale, last, total, n)
    if not structure:
        return core
    op = s.specialist if visits == 1 and k != "tour" else None
    window = (
        k == "knapsack"
        and len(s.case.items) >= 20
        and op is None
        and "wide_exchange" not in s.attempted_edits
        and not _balance_ready(s)
    )
    return (
        core
        + _structure(s, k, n)
        + (int(op in ("item_count", "equal_load")), int(op == "group_swap"), int(window))
    )


def priority(mode, kind, x, policy=None):
    gap, visits, stalled, last = x[:4]
    simple = gap / (visits**2 * (1 + stalled))
    if mode == "gap":
        return simple
    recent = simple * (1 + min(1.0, 10 * last))
    if mode == "recent":
        return recent
    if mode == "focus":
        return gap**3 * (1 + min(1.0, 8 * last)) / (visits * (1 + stalled) ** 4)
    if mode != "learned" or policy is None:
        raise ValueError("Missing allocator")
    node = policy["trees"][kind]
    while isinstance(node, list):
        node = node[2 + (x[node[0]] >= node[1])]
    # A weak preference for large, recently productive gaps breaks plateaus.
    # Shrink predictions in the tail beyond the observed rollout horizon.
    tail = max(1.0, visits / policy["depth"])
    return (node + 0.0005) * recent**0.1 / (tail * tail)


def canonical(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return sha256(canonical(data).encode()).hexdigest()


def _valid_number(v):
    return type(v) in (int, float) and 0 <= v <= 1e10 and math.isfinite(v)


def _check_node(node, width, level=0):
    if _valid_number(node) and node <= 100:
        return
    if (
        level >= 8
        or not isinstance(node, list)
        or len(node) != 4
        or type(node[0]) is not int
        or not 0 <= node[0] < width
        or not _valid_number(node[1])
    ):
        raise ValueError("Invalid allocator tree")
    _check_node(node[2], width, level + 1)
    _check_node(node[3], width, level + 1)


def validate(policy):
    if (
        not isinstance(policy, dict)
        or policy.keys() != {"format", "fields", "depth", "horizon", "trees", "training_ids"}
        or policy["format"] != "optia-gain-1"
        or policy["fields"]
        not in (list(CLASSIC_FIELDS), list(PRIOR_FIELDS), list(SCHEDULE_FIELDS), list(FIELDS))
        or type(policy["depth"]) is not int
        or not 1 <= policy["depth"] <= 32
        or type(policy["horizon"]) is not int
        or not 1 <= policy["horizon"] <= policy["depth"]
        or not isinstance(policy["trees"], dict)
        or set(policy["trees"]) != set(FAMILIES)
    ):
        raise ValueError("Invalid allocator schema")
    for tree in policy["trees"].values():
        _check_node(tree, len(policy["fields"]))
    ids = policy["training_ids"]
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 20000
        or not all(isinstance(v, str) and fullmatch("[a-f0-9]{64}", v) for v in ids)
        or ids != sorted(set(ids))
    ):
        raise ValueError("Invalid allocator training IDs")
    return policy


def read_allocator(path=None):
    p = Path(path) if path is not None else files(__package__).joinpath("allocator.json")
    with p.open("rb") as stream:
        raw = stream.read(2_000_001)
    if len(raw) > 2_000_000:
        raise ValueError("Allocator exceeds 2 MB")
    return validate(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_keys))


@cache
def base_allocator():
    """Fixed general-purpose policy. New specialist experiments never overwrite it."""
    with files(__package__).joinpath("base_allocator.json").open("rb") as stream:
        return validate(json.loads(stream.read(), object_pairs_hook=_unique_keys))


@cache
def default_allocator():
    return read_allocator()
