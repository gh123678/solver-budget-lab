"""Cheap, causal ranking of tasks that share one deterministic action order."""

from __future__ import annotations

import json
import math
from functools import cache
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from re import fullmatch

from . import cardinality, repack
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
RANK_FORMAT = "optia-rank-1"
FEEDBACK_FIELDS = (*FIELDS, "progress_1", "progress_2", "progress_3", "progress_4")
RANK_FIELDS = (*FEEDBACK_FIELDS, "prior_score")
PROGRESS_FORMAT = "optia-rank-2"
ROUTE_FIELDS = (
    "route_changes",
    "change_limit",
    "checked_groups",
    "bridge_stalled",
    "polished",
    "link_misses",
    "spread_ready",
)
PROGRESS_FIELDS = (*FEEDBACK_FIELDS, *ROUTE_FIELDS)
EXTENDED_FIELDS = (*RANK_FIELDS, *ROUTE_FIELDS)
RATE = 0.35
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


def _first_repair(s):
    if s.specialist == "group_swap" and s.program and s.program.base == "partition_fit":
        # Continue the same trades only if the paid pass used all its
        # iterations and delivered a strict improvement at that point.
        if s.history[0].get("pair_cap_reached"):
            return "group_swap"
        return "three_machines"
    return s.specialist


def _spread_ready(s):
    """Try one alternate construction after a stalled repair on a regular map."""
    if not s.history:
        return False
    last = s.history[-1]
    return (
        last["operation"] in ("cross_links", "resume_links")
        and last["verdict"] == "unchanged"
        and "spread_path" not in s.tried
        and "farthest_insert" not in s.tried
        and s.use_bridges
        and s.case._violations == 0
    )


def next_action(s: State, *, allow_spread=True) -> Proposal | None:
    """Only the task order varies between allocators, never the available work."""
    if s.complete or (s.best is not None and s.best == s.limit):
        return None
    k = family(s.case)
    if s.program is not None:
        if len(s.history) == 1 and k != "tour":
            repair = _first_repair(s)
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
        if k == "tour" and allow_spread and _spread_ready(s):
            return Proposal("restart", "spread_path", False, 0.0)
        for op in EDITS[k]:
            if (
                op == "move"
                and s.use_counts
                and len(s.solution) >= 16
                and repack.blocked_move(s.case, s.solution, s.best)
            ):
                if (
                    s.program.base == "partition_fit"
                    and "three_machines" not in s.attempted_edits
                ):
                    op = "three_machines"
                else:
                    continue
            if op == "pair_move" and s.use_bridges and len(s.solution) > 18:
                if "resume_links" in s.attempted_edits:
                    continue
                checked = s.history[-1].get("checked_groups", 0)
                if checked and not s.stale:
                    return Proposal("refiner", "resume_links", True, 0.0, checked + 1)
                op = "cross_links"
            if op == "exchange" and len(s.case.items) >= 20:
                op = "wide_exchange"
            if op not in s.attempted_edits:
                return Proposal("refiner", op, True, 0.0, s.stale + 1)
    for name in STATIC[k]:
        if name == "savings" and len(s.case.distances) > 18:
            name = "cross_path" if s.use_bridges else "priced_path"
        if (
            name == "farthest_insert"
            and "spread_path" in s.tried
            and any(
                row["operation"] == "spread_path"
                and row["verdict"] in ("accepted", "unchanged")
                for row in s.history
            )
        ):
            # The restart polished this very construction monotonically.
            continue
        if name == "subset_fit" and s.use_counts:
            name = "partition_fit" if repack.suitable(s.case) else "bounded_fit"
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


def features(s: State, structure=True, *, feedback=False, detailed=False):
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
    op = _first_repair(s) if visits == 1 and k != "tour" else None
    window = (
        k == "knapsack"
        and len(s.case.items) >= 20
        and op is None
        and "wide_exchange" not in s.attempted_edits
        and not _balance_ready(s)
    )
    old = (
        core
        + _structure(s, k, n)
        + (int(op in ("item_count", "equal_load")), int(op == "group_swap"), int(window))
    )
    if not feedback:
        return old
    result = old + _feedback(s, k, n)
    return result + _trace_features(s) if detailed else result


def _trace_features(s):
    """What the last paid route operation checked and how it stopped."""
    row = s.history[-1]
    if "bridge_moves" not in row:
        return (0,) * len(ROUTE_FIELDS)
    changes = row["link_moves"] + row["simple_moves"] + row["bridge_moves"]
    limit = 9 if row["operation"] in ("cross_path", "spread_path") else 4
    return (
        changes,
        int(changes == limit),
        row.get("checked_groups", 0),
        int(row["bridge_stalled"]),
        int(row["polished"]),
        row["link_misses"],
        int(_spread_ready(s)),
    )


def _feedback(s, kind, n):
    """Use the last paid operation and the incumbent. Never probe an alternative."""
    c = s.case
    if kind == "tour":
        if (
            n <= 18
            or s.quick_route
            or "pair_move" in s.attempted_edits
            or "cross_links" in s.attempted_edits
            or "resume_links" in s.attempted_edits
            or s.program.base not in ("savings", "priced_path", "cross_path", "spread_path")
        ):
            return (0, 0, 0, 0)
        row = s.history[-1]
        moves = row.get("simple_moves", 0)
        links = row.get("link_moves", 0) + row.get("bridge_moves", 0)
        # Measure pressure left on the *incumbent*. Only the priced
        # construction and paid repairs have their neighbor lists ready.
        route = s.solution
        costs = c._neighbors
        excess = max(
            2 * c.distances[v][route[i - 1]] - costs[v][1] - costs[route[i - 1]][1]
            for i, v in enumerate(route)
        )
        return (links, moves, c._violations / n, max(0, excess) / (2 * s.best))
    if kind == "schedule":
        jobs = c.jobs
        total = sum(jobs)
        loads = [0] * c.machines
        for m, t in zip(s.solution, jobs, strict=True):
            loads[m] += t
        return (
            total / (c.machines * s.best),
            min(jobs) * n / total,
            n * sum(t * t for t in jobs) / (total * total),
            loads.count(s.best) / c.machines,
        )
    weights = [w for w, _ in c.items]
    used = sum(weights[i] for i in s.solution)
    return (
        (c.capacity - used) / c.capacity,
        min(weights) / max(weights),
        len(set(weights)) / n,
        len({v - w for w, v in c.items}) / n,
    )


def has_ranking(policy):
    return policy.get("format") in (RANK_FORMAT, PROGRESS_FORMAT)


def has_progress(policy):
    return policy.get("format") == PROGRESS_FORMAT


def rank_inputs(x, score):
    # Keep the prior score in the same column in both policy formats.
    n = len(FEEDBACK_FIELDS)
    return (*x[:n], score, *x[n:])


def leaf(node, x):
    while isinstance(node, list):
        node = node[2 + (x[node[0]] >= node[1])]
    return node


def adjust(score, layer, x):
    return score * math.exp(RATE * leaf(layer, x))


def priority(mode, kind, x, policy=None, *, prior_only=False):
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
    node = leaf(policy["trees"][kind], x)
    # A weak preference for large, recently productive gaps breaks plateaus.
    # Shrink predictions in the tail beyond the observed rollout horizon.
    tail = max(1.0, visits / policy["depth"])
    score = (node + 0.0005) * recent**0.1 / (tail * tail)
    if prior_only or not has_ranking(policy):
        return score
    if has_progress(policy):
        if len(x) != len(PROGRESS_FIELDS):
            raise ValueError("Missing route feedback for ranking")
        inputs = rank_inputs(x, score)
    else:
        if len(x) not in (len(FEEDBACK_FIELDS), len(PROGRESS_FIELDS)):
            raise ValueError("Missing feedback for ranking")
        inputs = (*x[: len(FEEDBACK_FIELDS)], score)
    for layer in policy["layers"][kind]:
        score = adjust(score, layer, inputs)
    return score


def canonical(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(data):
    return sha256(canonical(data).encode()).hexdigest()


def _valid_number(v):
    return type(v) in (int, float) and 0 <= v <= 1e10 and math.isfinite(v)


def _check_node(node, width, level=0, *, correction=False):
    if correction:
        if type(node) in (float, int) and -3 <= node <= 3:
            return
    elif _valid_number(node) and node <= 100:
        return
    if (
        level >= (4 if correction else 8)
        or not isinstance(node, list)
        or len(node) != 4
        or type(node[0]) is not int
        or not 0 <= node[0] < width
        or not _valid_number(node[1])
    ):
        raise ValueError("Invalid allocator tree")
    _check_node(node[2], width, level + 1, correction=correction)
    _check_node(node[3], width, level + 1, correction=correction)


def validate(policy):
    if not isinstance(policy, dict) or policy.get("format") not in (
        "optia-gain-1",
        RANK_FORMAT,
        PROGRESS_FORMAT,
    ):
        raise ValueError("Invalid allocator schema")
    ranking = has_ranking(policy)
    keys = {"format", "fields", "depth", "horizon", "trees", "training_ids"}
    fields = (list(CLASSIC_FIELDS), list(PRIOR_FIELDS), list(SCHEDULE_FIELDS), list(FIELDS))
    if ranking:
        keys.add("layers")
        fields = (list(EXTENDED_FIELDS if has_progress(policy) else RANK_FIELDS),)
    if (
        policy.keys() != keys
        or policy["fields"] not in fields
        or type(policy["depth"]) is not int
        or not 1 <= policy["depth"] <= 32
        or type(policy["horizon"]) is not int
        or not 1 <= policy["horizon"] <= policy["depth"]
        or not isinstance(policy["trees"], dict)
        or set(policy["trees"]) != set(FAMILIES)
    ):
        raise ValueError("Invalid allocator schema")
    for tree in policy["trees"].values():
        _check_node(tree, len(FIELDS) if ranking else len(policy["fields"]))
    if ranking:
        layers = policy["layers"]
        if (
            not isinstance(layers, dict)
            or set(layers) != set(FAMILIES)
            or not all(isinstance(q, list) and 1 <= len(q) <= 8 for q in layers.values())
            or len({len(q) for q in layers.values()}) != 1
        ):
            raise ValueError("Invalid ranking layers")
        for trees in layers.values():
            for tree in trees:
                _check_node(tree, len(policy["fields"]), correction=True)
    ids = policy["training_ids"]
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= (24000 if ranking else 20000)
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
