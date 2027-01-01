"""Paired offline evaluation. The oracle is called after all policies return."""

from copy import deepcopy
from hashlib import sha256
from json import dumps
from platform import python_version
from random import Random
from statistics import fmean, median

from . import knapsack, scheduling, tour
from .allocation import digest
from .domain import FAMILIES, batch, family, quality, signature
from .search import RUN_MODES, STRATEGIES, run


def reference(case):
    return {"schedule": scheduling, "knapsack": knapsack, "tour": tour}[family(case)].optimum(
        case
    )


def paired(nums):
    rng = Random(12471)
    ci = None
    if len(nums) >= 10:
        boot = sorted(fmean(rng.choices(nums, k=len(nums))) for _ in range(2000))
        ci = [round(boot[49], 6), round(boot[1949], 6)]
    return {
        "delta_pp": round(fmean(nums), 6),
        "batch_ci95_pp": ci,
        "wins": sum(v > 1.0e-9 for v in nums),
        "losses": sum(v < -1.0e-9 for v in nums),
        "ties": sum(abs(v) <= 1.0e-9 for v in nums),
    }


def benchmark(
    model, split="dev", count=10, budget=15, time_ms=None, offset=0, *, allocator=None
):
    if (
        split not in {"dev", "test", "shift"}
        or type(count) is not int
        or not 1 <= count <= 1000
    ):
        raise ValueError("Expected dev/test/shift and 1..1000 batches")
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid batch offset")
    training = {v for spec in model["families"].values() for v in spec["training_ids"]}
    strategies = STRATEGIES if allocator is None else RUN_MODES
    if allocator is not None:
        training.update(allocator["training_ids"])
    seen = set()
    records = []
    for i in range(offset, offset + count):
        tasks = batch(split, i)
        ids = [signature(t.case) for t in tasks]
        if any(v in training or v in seen for v in ids) or len(set(ids)) != len(ids):
            raise ValueError("Duplicate case across splits or batches")
        seen.update(ids)
        # Fresh objects prevent cached bounds from leaking across timed runs.
        modes = strategies[i % len(strategies) :] + strategies[: i % len(strategies)]
        outputs = {
            m: run(
                deepcopy(tasks),
                model,
                mode=m,
                budget=budget,
                time_ms=time_ms,
                allocator=allocator if m == "learned" else None,
            )
            for m in modes
        }
        for result in outputs.values():
            result.checked()
        targets = [reference(t.case) for t in tasks]
        rows = {}
        for m, out in outputs.items():
            scores = [
                100 * quality(t.case, s.best, opt) if s.best is not None else 0.0
                for t, s, opt in zip(tasks, out.states, targets, strict=True)
            ]
            if max(scores) > 100 + 1e-7:
                raise ValueError("Oracle violated")
            rows[m] = {
                "mean": fmean(scores),
                "scores": scores,
                "values": [s.best for s in out.states],
                "elapsed_ns": out.elapsed_ns,
                **out.timing(),
                "attempts": len(out.trace),
                "failures": sum(x["verdict"] == "rejected" for x in out.trace),
                "late": sum(x["verdict"] == "late" for x in out.trace),
                "edits": sum(x["edit"] for x in out.trace),
                "stop": out.stop,
            }
        records.append(
            {
                "id": i,
                "cases": ids,
                "families": [family(t.case) for t in tasks],
                "targets": targets,
                "runs": rows,
            }
        )
    aggregate = {}
    for j, m in enumerate(strategies):
        rr = [item["runs"][m] for item in records]
        scores = [s for row in rr for s in row["scores"]]
        timing = {}
        if time_ms is not None:
            overruns = sorted(r["overrun_ns"] for r in rr)
            # Nearest rank, also defined for a single batch.
            timing = {
                "p95_overrun_ms": round(overruns[(95 * len(rr) - 1) // 100] / 1.0e6, 4),
                "deferred": sum(r["deferred"] for r in rr),
            }
        aggregate[m] = {
            **timing,
            "mean": round(fmean(scores), 6),
            "feasible": sum(s is not None for row in rr for s in row["values"]),
            "at_optimum": sum(abs(x - 100) < 1.0e-8 for x in scores),
            "attempts": sum(r["attempts"] for r in rr),
            "median_ms": round(median(r["elapsed_ns"] for r in rr) / 1.0e6, 4),
            "failures": sum(r["failures"] for r in rr),
            "late": sum(r["late"] for r in rr),
            "edits": sum(r["edits"] for r in rr),
            "family": {
                kind: round(
                    fmean(
                        s
                        for row in records
                        for k, s in zip(row["families"], row["runs"][m]["scores"], strict=True)
                        if k == kind
                    ),
                    6,
                )
                for kind in FAMILIES
            },
        }
        if m != "static" and j:
            for key, other in (
                ("vs_base", "baseline"),
                ("vs_previous", strategies[j - 1]),
                ("vs_static", "static"),
            ):
                aggregate[m][key] = paired(
                    [r["runs"][m]["mean"] - r["runs"][other]["mean"] for r in records]
                )
    return {
        "split": split,
        "batches": count,
        "offset": offset,
        "cases": len(seen),
        "budget": budget,
        "time_ms": time_ms,
        "python": python_version(),
        "model_id": sha256(
            dumps(model, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        **({"allocator_id": digest(allocator)} if allocator is not None else {}),
        "summary": aggregate,
        "records": records,
    }
