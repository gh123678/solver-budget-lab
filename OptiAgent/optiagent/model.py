"""Small, multi-output regression forests. Training uses only checked heuristics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from itertools import product
from operator import itemgetter
from pathlib import Path
from random import Random
from re import fullmatch

from .domain import (
    FAMILIES,
    bound,
    family,
    library,
    measure,
    quality,
    signature,
    synthetic,
)

FORMAT = 1


def _observe(case):
    api = library(case)
    methods = api.methods(case)
    answers = [api.construct(case, m) for m in methods]
    anchor = bound(case)
    scores = [quality(case, measure(case, a), anchor) for a in answers]
    edits = sorted(api.edits(case, answers[0], 1))
    # Targets in order: score relative to best, nonnegative advantage of
    # switching constructors, and feedback gain starting from each method.
    labels = [v - max(scores) for v in scores]
    for score in scores:
        labels.extend(max(0.0, q - score) for q in scores)
    for answer, score in zip(answers, scores, strict=True):
        for edit in edits:
            updated = api.improve(case, answer, edit, 1)
            q = quality(case, measure(case, updated), anchor)
            labels.append(max(0.0, q - score))
    return tuple(api.features(case)), labels, edits


def _tree(rows, indices, rng, depth, p):
    # Split on centered base scores. Pairwise and repair outcomes are
    # averaged in the same leaves, without ever consulting test outcomes.
    def leaf():
        return [
            round(sum(col) / len(indices), 9)
            for col in zip(*(rows[i][1] for i in indices), strict=True)
        ]

    if depth == 0 or len(indices) < 48:
        return leaf()
    best = 0.0
    split = None
    size = len(rows[0][0])
    for j in rng.sample(range(size), min(size, 6)):
        candidates = sorted(rows[i][0][j] for i in indices)
        ranks = rng.sample(range(18, len(indices) - 17), min(4, len(indices) - 35))
        for cut in {candidates[k] for k in sorted(ranks)}:
            left = [i for i in indices if rows[i][0][j] < cut]
            right = [i for i in indices if rows[i][0][j] >= cut]
            a, b = len(left), len(right)
            if min(a, b) < 16:
                continue
            gain = (
                a
                * b
                * sum(
                    (
                        sum(rows[i][1][k] for i in left) / a
                        - sum(rows[i][1][k] for i in right) / b
                    )
                    ** 2
                    for k in range(p)
                )
            )
            if gain > best:
                best = gain
                split = (j, cut, left, right)
    if split is None:
        return leaf()
    j, cut, left, right = split
    return {
        "feature": j,
        "cut": cut,
        "low": _tree(rows, left, rng, depth - 1, p),
        "high": _tree(rows, right, rng, depth - 1, p),
    }


def train(count=1024):
    if type(count) is not int or not 32 <= count <= 5000:
        raise ValueError("Training count must be between 32 and 5000 per family")
    model = {"format": FORMAT, "per_family": count, "families": {}}
    for kind in FAMILIES:
        rng = Random("optia/trees/v1/" + kind)
        rows = []
        fingerprints = set()
        for i in range(count):
            case = synthetic(kind, "train", i)
            fingerprints.add(signature(case))
            x, y, edits = _observe(case)
            if rows and rows[0][2] != edits:
                raise ValueError("Inconsistent edit vocabulary")
            rows.append((x, y, edits))
        api = library(case)
        methods = api.methods(case)
        forests = [
            _tree(rows, rng.sample(range(count), int(count * 0.90)), rng, 4, len(methods))
            for _ in range(9)
        ]
        model["families"][kind] = {
            "features": list(api.feature_names(case)),
            "methods": list(methods),
            "edits": edits,
            "trees": forests,
            "training_ids": sorted(fingerprints),
        }
    return model


_MAX_POLICY_BYTES = 8 * 1024 * 1024


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate key in model")
        obj[key] = value
    return obj


@cache
def _vocabulary(kind):
    # Query the same edit IDs as training, using a valid trivial assignment.
    # Loading a policy never runs a constructor or an optimization pass.
    case = synthetic(kind, "train", 0)
    api = library(case)
    if kind == "schedule":
        route = (0,) * len(case.jobs)
    elif kind == "tour":
        route = tuple(range(len(case.distances)))
    else:
        route = ()
    return api.feature_names(case), api.methods(case), tuple(sorted(api.edits(case, route, 1)))


def _check_tree(node, feature_count, methods, width, depth=0):
    if type(node) is list:
        if len(node) != width:
            raise ValueError("Unexpected model leaf width")
        # Centered constructor scores, followed by switch and edit gains.
        for k, value in enumerate(node):
            lo, hi = (-1, 0) if k < methods else (0, 1)
            if type(value) not in (float, int) or not lo <= value <= hi:
                raise ValueError("Invalid model leaf value")
        return
    if depth >= 4 or type(node) is not dict or node.keys() != {"feature", "cut", "low", "high"}:
        raise ValueError("Invalid model tree structure")
    index, cut = node["feature"], node["cut"]
    if type(index) is not int or not 0 <= index < feature_count:
        raise ValueError("Invalid model feature index")
    if type(cut) not in (float, int) or not 0 <= cut <= 1:
        raise ValueError("Invalid model split threshold")
    for branch in ("low", "high"):
        _check_tree(node[branch], feature_count, methods, width, depth + 1)


def _check_family(kind, spec, count):
    if type(spec) is not dict or spec.keys() != {
        "features",
        "methods",
        "edits",
        "trees",
        "training_ids",
    }:
        raise ValueError("Invalid model family")
    features, methods, edits = _vocabulary(kind)
    if (
        spec["features"] != list(features)
        or spec["methods"] != list(methods)
        or spec["edits"] != list(edits)
    ):
        raise ValueError("Model does not match this portfolio")
    ids = spec["training_ids"]
    if (
        type(ids) is not list
        or len(ids) != count
        or any(type(key) is not str or not fullmatch("[0-9a-f]{64}", key) for key in ids)
        or sorted(set(ids)) != ids
    ):
        raise ValueError("Invalid training IDs")
    trees = spec["trees"]
    if type(trees) is not list or len(trees) != 9:
        raise ValueError("Expected nine trees per family")
    p = len(methods)
    width = p * (1 + p + len(edits))
    for node in trees:
        _check_tree(node, len(features), p, width)


def read_model(path=None):
    """Validate the entire format-1 model before using any decision path."""
    loc = files("optiagent").joinpath("policy.json") if path is None else Path(path)
    with loc.open("rb") as stream:
        raw = stream.read(_MAX_POLICY_BYTES + 1)
    if len(raw) > _MAX_POLICY_BYTES:
        raise ValueError("Model exceeds the 8 MiB size limit")
    try:
        model = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except RecursionError as exc:
        raise ValueError("Model nesting is too deep") from exc
    if (
        type(model) is not dict
        or model.keys() != {"format", "per_family", "families"}
        or type(model["format"]) is not int
        or model["format"] != FORMAT
    ):
        raise ValueError("Incompatible model")
    count, families = model["per_family"], model["families"]
    if type(count) is not int or not 32 <= count <= 5000:
        raise ValueError("Invalid training count")
    if type(families) is not dict or set(families) != set(FAMILIES):
        raise ValueError("Unexpected model families")
    for kind, spec in families.items():
        _check_family(kind, spec, count)
    return model


@dataclass(frozen=True)
class Forecast:
    ranked: tuple[str, ...]
    regret: dict[str, float]
    switch: Mapping[tuple[str, str], float]
    repair: Mapping[tuple[str, str], float]


class _Gains(Mapping):
    """Average only requested columns of the selected forest leaves."""

    def __init__(self, columns, leaves):
        self._columns = columns
        self._leaves = leaves
        self._values = {}

    def __len__(self):
        return len(self._columns)

    def __iter__(self):
        return iter(self._columns)

    def __getitem__(self, key):
        if key not in self._values:
            get = self._columns[key]
            self._values[key] = sum(map(get, self._leaves)) / len(self._leaves)
        return self._values[key]


@cache
def _column_keys(kind):
    _, methods, edits = _vocabulary(kind)
    offset = len(methods)
    switches = {key: itemgetter(i) for i, key in enumerate(product(methods, methods), offset)}
    repairs = {
        key: itemgetter(i)
        for i, key in enumerate(product(methods, edits), offset + len(switches))
    }
    return switches, repairs


def predict(case, model) -> Forecast:
    kind = family(case)
    spec = model["families"][kind]
    api = library(case)
    methods = api.methods(case)
    x = api.features(case)
    if (
        list(methods) != spec["methods"]
        or list(api.feature_names(case)) != spec["features"]
        or list(_vocabulary(kind)[2]) != spec["edits"]
        or len(x) != len(spec["features"])
    ):
        raise ValueError("Model does not match this portfolio")
    estimates = []
    for node in spec["trees"]:
        while isinstance(node, dict):
            node = node["low" if x[node["feature"]] < node["cut"] else "high"]
        estimates.append(node)
    # Cache the column names only. A new prediction never reuses another
    # case's scores, even if the user swaps models between runs.
    count = len(estimates)
    pairs, actions = _column_keys(kind)
    width = len(methods) + len(pairs) + len(actions)
    leaves = tuple(map(tuple, estimates))
    if any(len(row) != width for row in leaves):
        raise ValueError("Unexpected model leaf width")
    regret = {m: -sum(map(itemgetter(i), leaves)) / count for i, m in enumerate(methods)}
    switch = _Gains(pairs, leaves)
    repair = _Gains(actions, leaves)
    return Forecast(tuple(sorted(methods, key=regret.get)), regret, switch, repair)
