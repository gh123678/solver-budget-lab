"""Offline-only counterfactuals for the fixed, independent action streams."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import log1p
from statistics import fmean
from time import perf_counter_ns

from .agents import State
from .allocation import FIELDS, SCHEDULE_FIELDS, features, next_action, priority, validate
from .domain import FAMILIES, family, measure, signature
from .search import Judge

DEPTH = 12
SLOTS = (3, 6, 12)


@dataclass(frozen=True)
class Stream:
    kind: str
    case_id: str
    observations: tuple
    rewards: tuple
    attempts: int


def observe(task, depth=DEPTH):
    """Pay for an offline rollout. A feature row always precedes its own trial."""
    state = State(task, None, use_counts=True)
    judge = Judge(feedback=True)
    xs, ys = [], []
    kind = family(task.case)
    for _ in range(depth + 1):
        action = next_action(state)
        if action is None:
            break
        before = state.best
        if before is not None:
            xs.append(features(state, feedback=True, detailed=True))
        result = judge.trial(state, action, None, perf_counter_ns)
        if result["verdict"] not in ("accepted", "unchanged"):
            raise ValueError("Invalid rollout")
        if before is not None:
            # Positive log gains telescope within each case, independent of units.
            y = log1p((state.best - before) / before)
            ys.append(y if kind == "knapsack" else -y)
    if (
        not state.program
        or state.program.replay(task.case) != state.solution
        or measure(task.case, state.solution) != state.best
    ):
        raise ValueError("Unverified rollout")
    return Stream(kind, signature(task.case), tuple(xs), tuple(ys), len(state.history))


def replay(batch, mode, policy=None, slots=SLOTS):
    """Prefix simulation for development, valid only without a wall-clock limit."""

    def key(i, position):
        path = batch[i]
        score = priority(mode, path.kind, path.observations[position], policy)
        return -score, position, i

    limit = max(slots)
    # A choice advances only one task. The remaining priorities are unchanged
    # until selected, with position and input order breaking ties.
    queue = [key(i, 0) for i, path in enumerate(batch) if path.rewards and limit > 0]
    heapify(queue)
    curve = [0.0]
    for step in range(limit):
        gain = 0.0
        if queue:
            _, pos, i = heappop(queue)
            gain = batch[i].rewards[pos]
            if pos + 1 < len(batch[i].rewards) and step + 1 < limit:
                heappush(queue, key(i, pos + 1))
        curve.append(curve[-1] + gain)
    return tuple(curve[k] for k in slots)


def ceiling(batch, slots=SLOTS):
    """Best *hindsight* allocation of measured prefixes, never an optimum of the task."""
    cap = max(slots)
    dp = [0.0] * (cap + 1)
    for t in batch:
        options = [0.0]
        for gain in t.rewards[:cap]:
            options.append(options[-1] + gain)
        dp = [
            max(dp[k - j] + v for j, v in enumerate(options[: k + 1])) for k in range(cap + 1)
        ]
    return tuple(dp[k] for k in slots)


def misses(batch, incumbent):
    scores = replay(batch, "learned" if incumbent else "focus", incumbent)
    return max(0.0, fmean(a - b for a, b in zip(ceiling(batch), scores, strict=True)))


def _tree(rows, depth=6, minimum=32, width=None):
    """Weighted least squares with minimum raw support on both sides."""
    if width is None:
        width = len(FIELDS)
    total = sum(w for _, _, w in rows)
    avg = sum(y * w for _, y, w in rows) / total if total else 0.0
    if not depth or len(rows) < minimum * 2 or (avg == 0 and not any(y for _, y, _ in rows)):
        return round(avg, 10)
    best = 0.0
    split = None
    for j in range(width):
        order = sorted((x[j], y, w) for x, y, w in rows)
        count = acc = 0
        for i, (v, y, w) in enumerate(order):
            if minimum <= i <= len(order) - minimum and v > order[i - 1][0]:
                improvement = (acc - avg * count) ** 2 / (count * (total - count))
                if improvement > best + 1e-20:
                    best = improvement
                    split = (j, v)
            count += w
            acc += y * w
    if split is None:
        return round(avg, 10)
    j, v = split
    lo = [row for row in rows if row[0][j] < v]
    hi = [row for row in rows if row[0][j] >= v]
    return [j, v, _tree(lo, depth - 1, minimum, width), _tree(hi, depth - 1, minimum, width)]


def fit(batches, horizon=1, hard=(), *, base=None):
    """Only synthetic fit batches enter this function. Hard batches get triple weight."""
    if type(horizon) is not int or not 1 <= horizon <= DEPTH:
        raise ValueError("Invalid learning horizon")
    rows = {kind: [] for kind in FAMILIES}
    if base is not None and (
        validate(base)["fields"] not in (list(SCHEDULE_FIELDS), list(FIELDS))
        or base["depth"] != DEPTH
    ):
        raise ValueError("Incompatible general-purpose allocator")
    ids = set(base["training_ids"]) if base is not None else set()
    for i, batch in enumerate(batches):
        for t in batch:
            if t.case_id in ids:
                raise ValueError("Duplicate training case")
            ids.add(t.case_id)
            for k, x in enumerate(t.observations):
                if base is not None and not x[len(SCHEDULE_FIELDS)]:
                    continue
                # Some useful repairs require first crossing an unproductive trial.
                gain = target = 0.0
                for j, value in enumerate(t.rewards[k : k + horizon], 1):
                    gain += value
                    target = max(target, gain / j)
                rows[t.kind].append((x, target, 3 if i in hard else 1))

    def tree(kind, values):
        if base is None:
            return _tree(values)
        # Keep every other priority identical to the verified base. With too
        # little support defer to it even on the new action.
        previous = base["trees"][kind]
        if len(values) < 32 or kind != "knapsack":
            return previous
        if isinstance(previous, list) and previous[:2] == [len(SCHEDULE_FIELDS), 1]:
            # Replace an earlier specialist, keeping its original fallback intact.
            previous = previous[2]
        specialist = _tree(values, depth=4, minimum=24)
        return [len(SCHEDULE_FIELDS), 1, previous, specialist]

    return validate(
        {
            "format": "optia-gain-1",
            "fields": list(FIELDS),
            "depth": DEPTH,
            "horizon": horizon,
            "trees": {kind: tree(kind, values) for kind, values in rows.items()},
            "training_ids": sorted(ids),
        }
    )
