"""Fit a small correction to a fixed allocator from paid offline trajectories."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import accumulate
from math import isfinite

from . import allocation, learning
from .domain import FAMILIES

# Smoothing for very small gains in log-objective units. A positive floor
# also keeps the quadratic surrogate well defined on ties and empty tails.
SMOOTH = 0.00006
ROUNDS = 6


@dataclass
class Training:
    trees: dict
    ids: list[str]
    batches: list
    inputs: list[tuple]
    kinds: dict[str, list[int]]
    prior: list[float]
    gains: list[tuple]


def prepare(batches, anchor):
    """Flatten completed fit trajectories. The inputs precede the supervised gains."""
    if (
        allocation.validate(anchor)["fields"] != list(allocation.FIELDS)
        or anchor["depth"] != learning.DEPTH
    ):
        raise ValueError("Expected the frozen prior")
    ids = set(anchor["training_ids"])
    data = Training(deepcopy(anchor["trees"]), [], [], [], {k: [] for k in FAMILIES}, [], [])
    width = None
    for batch in batches:
        paths = []
        for t in batch:
            if t.case_id in ids:
                raise ValueError("Duplicate training case")
            ids.add(t.case_id)
            if (
                t.kind not in data.kinds
                or len(t.observations) != len(t.rewards)
                or not all(isfinite(y) and y >= 0 for y in t.rewards)
            ):
                raise ValueError("Invalid trajectory")
            live = []
            for i, x in enumerate(t.observations):
                if width is None:
                    width = len(x)
                if (
                    width
                    not in (len(allocation.FEEDBACK_FIELDS), len(allocation.PROGRESS_FIELDS))
                    or len(x) != width
                    or x[1] != i + 1
                    or not all(isfinite(value) and value >= 0 for value in x)
                ):
                    raise ValueError("Invalid feedback")
                score = allocation.priority("learned", t.kind, x, anchor)
                pos = len(data.inputs)
                live.append(pos)
                data.kinds[t.kind].append(pos)
                data.inputs.append(allocation.rank_inputs(x, score))
                data.prior.append(score)
                data.gains.append(t.rewards[i : i + 3])
            paths.append(live)
        data.batches.append(paths)
    data.ids = sorted(ids)
    return data


def _contests(batches, scores):
    """Replay only the current policy. An unselected task keeps its next action."""
    for paths in batches:
        pos = [0] * len(paths)
        for step in range(max(learning.SLOTS)):
            active = [(path[pos[i]], i) for i, path in enumerate(paths) if pos[i] < len(path)]
            if len(active) < 2:
                break
            chosen, t = max(active, key=lambda row: (scores[row[0]], -pos[row[1]]))
            yield step, chosen, [q for q, _ in active if q != chosen]
            pos[t] += 1


def _weights(batches, targets, scores, pairwise):
    """Negative derivatives and positive curvature weights for log scores.

    For pair (i,j), assign preference p = s_i / (s_i + s_j). The loss is
    -y_i log(p) - y_j log(1-p). Retaining the sizes of the gains gives
    larger mistakes more influence. The comparison model instead fits the
    conditional mean on each visited decision set, without a pairwise loss.
    """
    grad = [0.0] * len(scores)
    weight = [0.0] * len(scores)
    for step, first, others in _contests(batches, scores):
        # Each decision matters to every measured budget that includes it.
        mass = 1.0 if step < 3 else 0.7 if step < 6 else 0.4
        if not pairwise:
            for j in (first, *others):
                grad[j] += mass * (targets[j] - scores[j])
                weight[j] += mass * (scores[j] + SMOOTH)
            continue
        for other in others:
            total = scores[first] + scores[other]
            p = scores[first] / total if total else 0.5
            gain = targets[first] + targets[other]
            correction = (targets[first] - p * gain) * mass
            scale = (gain * p * (1 - p) + SMOOTH) * mass
            grad[first] += correction
            grad[other] -= correction
            weight[first] += scale
            weight[other] += scale
    return grad, weight


def fit(data: Training, *, horizon=3, depth=3, pairwise=True):
    """Refit from the same prior every round. Never append trees to a challenger."""
    if (
        type(horizon) is not int
        or horizon not in (1, 3)
        or type(depth) is not int
        or depth not in (3, 4)
        or type(pairwise) is not bool
    ):
        raise ValueError("Unsupported ranking recipe")
    detailed = bool(data.inputs) and len(data.inputs[0]) == len(allocation.EXTENDED_FIELDS)
    fields = allocation.EXTENDED_FIELDS if detailed else allocation.RANK_FIELDS
    targets = [
        max(gain / j for j, gain in enumerate(accumulate(row[:horizon]), 1))
        for row in data.gains
    ]
    layers = {k: [] for k in FAMILIES}
    scores = list(data.prior)
    for _ in range(ROUNDS):
        grad, weights = _weights(data.batches, targets, scores, pairwise)
        for kind, indices in data.kinds.items():
            rows = [
                (data.inputs[j], max(-3.0, min(3.0, grad[j] / weights[j])), weights[j])
                for j in indices
                if weights[j] > 0
            ]
            minimum = 46 if depth == 3 else 40
            tree = (
                learning._tree(rows, depth, minimum, len(fields))
                if len(rows) >= minimum
                else 0.0
            )
            layers[kind].append(tree)
            for j in indices:
                scores[j] = allocation.adjust(scores[j], tree, data.inputs[j])
    return allocation.validate(
        {
            "format": allocation.PROGRESS_FORMAT if detailed else allocation.RANK_FORMAT,
            "fields": list(fields),
            "horizon": horizon,
            "depth": learning.DEPTH,
            "trees": deepcopy(data.trees),
            "layers": layers,
            "training_ids": list(data.ids),
        }
    )
