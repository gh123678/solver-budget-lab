"""Bounded, resumable research rounds. Checkpoints are local and append-only."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import experiment
from .allocation import base_allocator, canonical, digest, read_allocator, validate
from .model import _unique_keys, read_model


def _revision():
    names = (
        "agents",
        "allocation",
        "bridges",
        "capacity",
        "cardinality",
        "comparison",
        "domain",
        "experiment",
        "evaluate",
        "knapsack",
        "lab",
        "learning",
        "model",
        "portfolio",
        "packing",
        "pacing",
        "ranking",
        "repack",
        "scenarios",
        "scheduling",
        "search",
        "structured",
        "tour",
    )
    return digest(
        {
            k: sha256(
                files(__package__).joinpath(k + ".py").read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for k in names
        }
    )


def _write(path, data):
    """Expose only complete files and never replace a checkpoint."""
    raw = (canonical(data) + "\n").encode()
    if path.is_symlink():
        raise ValueError(f"Unexpected checkpoint link: {path}")
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Conflicting checkpoint: {path}")
        return
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as fp:
        tmp = Path(fp.name)
        try:
            fp.write(raw)
            fp.flush()
            os.fsync(fp.fileno())
        except BaseException:
            fp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        # rename refuses replacement on Windows. On POSIX use link for the same guarantee.
        if os.name == "nt":
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _checkpoint(path, previous, create):
    if path.is_symlink():
        raise ValueError(f"Unexpected checkpoint link: {path}")
    if path.exists():
        if path.stat().st_size > 8_000_000:
            raise ValueError("Oversized checkpoint")
        row = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
        if (
            not isinstance(row, dict)
            or set(row) != {"parent", "body", "hash"}
            or row["parent"] != previous
            or not isinstance(row["body"], dict)
            or digest([previous, row["body"]]) != row["hash"]
        ):
            raise ValueError(f"Broken checkpoint chain: {path}")
        return row["body"], row["hash"]
    body = create()
    key = digest([previous, body])
    _write(path, {"body": body, "parent": previous, "hash": key})
    return body, key


def learn(
    workspace: Path, through=1, size=72, series=0, progress=print, *, start_allocator=None
):
    """Continue an experiment through a numbered round, or safely replay its history."""
    if (
        type(through) is not int
        or not 1 <= through <= 999
        or type(size) is not int
        or not 12 <= size <= 192
        or type(series) is not int
        or not 0 <= series <= 999
    ):
        raise ValueError("Expected through 1..999, size 12..192 and series 0..999")
    root = Path(workspace)
    if root.is_symlink():
        raise ValueError("Expected an experiment directory")
    root.mkdir(parents=True, exist_ok=True)
    header = root / "plan.json"
    if not header.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty directory or an existing experiment")
    initial = root / "initial.json"
    if initial.is_symlink():
        raise ValueError("Unexpected initial allocator link")
    if start_allocator is None and initial.exists():
        start_allocator = initial
    incumbent = read_allocator(start_allocator) if start_allocator is not None else None
    model = read_model()
    plan = {
        "format": "optia-lab-1",
        "revision": _revision(),
        "size": size,
        "series": series,
        "legacy": digest(model),
        "base": digest(base_allocator()),
        "initial": digest(incumbent) if incumbent is not None else None,
        "budgets": list(experiment.BUDGETS),
    }
    _write(header, plan)
    previous = digest(plan)
    leader = None
    if incumbent is not None:
        _write(initial, incumbent)
        leader = initial
    blocked = {v for spec in model["families"].values() for v in spec["training_ids"]}
    trained = set(incumbent["training_ids"]) if incumbent is not None else set()
    rehearse = []
    for number in range(1, through + 1):
        folder = root / f"round-{number:04d}"
        if folder.is_symlink():
            raise ValueError("Unexpected round directory link")
        folder.mkdir(exist_ok=True)
        start = series * 1_000_000 + (number - 1) * 1000
        selection = folder / "proposal.json"
        outcome = folder / "outcome.json"
        weights = folder / "allocator.json"
        if not selection.exists() and (outcome.exists() or weights.exists()):
            raise ValueError("Missing frozen proposal")
        if not selection.exists():
            progress(f"Round {number}  training and comparing on development batches")
        proposal, key = _checkpoint(
            selection,
            previous,
            lambda start=start, prev=incumbent, reuse=rehearse: experiment.propose(
                start, size, prev, reuse, blocked.copy(), trained
            ),
        )
        candidate = validate(proposal["policy"])
        if not set(proposal["rehearse"]).issubset(
            set(range(start, start + size * 4)) | set(rehearse)
        ):
            raise ValueError("Unexpected rehearsal case")
        rehearse = proposal["rehearse"]
        if not blocked.isdisjoint(candidate["training_ids"]):
            raise ValueError("Evaluation case in training set")
        trained.update(candidate["training_ids"])
        if not trained.isdisjoint(proposal["selected_ids"]):
            raise ValueError("Training case used for development")
        experiment._claim(proposal["selected_ids"], blocked)
        _write(weights, candidate)
        if not outcome.exists():
            progress(f"Round {number}  testing frozen {proposal['choice']} on fresh batches")
        result, previous = _checkpoint(
            outcome,
            key,
            lambda start=start, chosen=candidate, prev=incumbent: experiment.challenge(
                start, size, chosen, prev, model, blocked | trained
            ),
        )
        if not trained.isdisjoint(result["check_ids"]):
            raise ValueError("Training case used for verification")
        experiment._claim(result["check_ids"], blocked)
        if result["reasons"] != experiment.decision(result["against"]):
            raise ValueError("Decision does not match evidence")
        if not result["reasons"]:
            incumbent = candidate
            leader = weights
        decision = "kept previous" if result["reasons"] else "selected candidate"
        progress(f"Round {number}  {proposal['choice']}  {decision}")
    return leader
