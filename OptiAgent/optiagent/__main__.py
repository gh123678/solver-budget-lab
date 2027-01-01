"""Local runner. Solver outputs, exports and benchmark files are opt-in."""

import argparse
import json
from pathlib import Path

from .allocation import ALLOCATORS, digest, read_allocator
from .domain import batch, bound, family, parse_batch
from .evaluate import benchmark
from .export import render
from .model import read_model, train
from .search import RUN_MODES, run


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Repeated JSON key")
        result[key] = value
    return result


def read_batch(path):
    with path.open("rb") as stream:
        data = stream.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError("Input exceeds 8 MB")
    return parse_batch(json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique))


def save(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content.rstrip() + "\n")


def parser():
    p = argparse.ArgumentParser(prog="optiagent", description="Local solver portfolio")
    sub = p.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser(
        "learn", help="Continue local allocation research through a numbered round"
    )
    lab.add_argument("--workspace", type=Path, default=Path("runs/learning"))
    lab.add_argument("--through", type=int, default=1, help="Last round to complete, inclusive")
    lab.add_argument(
        "--size", type=int, default=72, help="Fresh check batches per group (12..192)"
    )
    lab.add_argument(
        "--series", type=int, default=0, help="Independent seed namespace (0..999)"
    )
    lab.add_argument(
        "--start-allocator",
        type=Path,
        help="Use this saved allocator as the initial leader and retain it if no challenger qualifies",
    )
    fit = sub.add_parser("train", help="Fit a new policy on synthetic training data")
    fit.add_argument("--count", type=int, default=1024, help="Cases per family")
    fit.add_argument("--out", type=Path, required=True)
    for name, note in (
        ("demo", "Run nine synthetic tasks"),
        ("solve", "Read a JSON batch"),
        ("bench", "Compare matched policies with exact references"),
    ):
        q = sub.add_parser(name, help=note)
        q.add_argument("--policy", type=Path, help="Use a trained JSON policy for A-D")
        q.add_argument("--allocator", type=Path, help="Use a frozen learned allocator")
        q.add_argument("--budget", type=int, default=15, help="Total constructor/edit attempts")
        q.add_argument(
            "--time-ms", type=float, help="Also reject proposals finishing past this deadline"
        )
        q.add_argument("--out", type=Path, help="New file for data and trace")
        if name == "bench":
            q.add_argument("--split", choices=["dev", "test", "shift"], default="dev")
            q.add_argument("--batches", type=int, default=10)
            q.add_argument("--offset", type=int, default=0)
            continue
        if name == "solve":
            q.add_argument("input", type=Path)
        q.add_argument("--mode", choices=RUN_MODES)
        q.add_argument("--emit", type=Path, help="Export a replay-checked Python solver")
        q.add_argument("--trace", action="store_true")
        q.add_argument(
            "--local-port", type=int, help="Opt in to a local choice adviser on 127.0.0.1"
        )
        q.add_argument("--local-model", default="local")
        q.add_argument("--calls", type=int, default=3)
    return p


def execute(opt):
    if opt.cmd == "learn":
        from .lab import learn

        leader = learn(
            opt.workspace,
            opt.through,
            opt.size,
            opt.series,
            start_allocator=opt.start_allocator,
        )
        print(f"Selected allocator  {leader}" if leader else "Retained the focus control")
        return 0
    paths = [x for x in (opt.out, getattr(opt, "emit", None)) if x is not None]
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Use separate destinations")
    for p in paths:
        if p.exists() or p.is_symlink():
            raise ValueError(f"Output already exists: {p}")
    if opt.cmd == "train":
        data = train(opt.count)
        save(opt.out, json.dumps(data, separators=(",", ":"), allow_nan=False))
        print(f"Trained on {3 * opt.count} cases. Saved {opt.out}")
        return 0
    if opt.cmd == "bench":
        model = read_model(opt.policy)
        data = benchmark(
            model,
            opt.split,
            opt.batches,
            opt.budget,
            opt.time_ms,
            opt.offset,
            allocator=read_allocator(opt.allocator),
        )
        print(f"{opt.split} / {data['cases']} cases / {opt.budget} trials per batch")
        print("method     score    feasible  optimal  median ms  vs static (pp)")
        for key, r in data["summary"].items():
            diff = r["mean"] - data["summary"]["static"]["mean"]
            print(
                f"{key:9} {r['mean']:8.4f} {r['feasible']:8} {r['at_optimum']:8} "
                f"{r['median_ms']:10.3f} {diff:+10.4f}"
            )
        code = 0
    else:
        mode = opt.mode or ("D" if opt.policy or opt.local_port is not None else "learned")
        if opt.policy and mode in ALLOCATORS:
            raise ValueError("Use --allocator for learned mode and --policy for A-D")
        if opt.allocator and mode != "learned":
            raise ValueError("--allocator requires learned mode")
        allocator = read_allocator(opt.allocator) if mode == "learned" else None
        model = read_model(opt.policy) if mode not in ALLOCATORS else None
        advisor = None
        if opt.local_port is not None:
            from .advisor import LocalAdvisor

            advisor = LocalAdvisor(opt.local_port, model=opt.local_model)
        tasks = batch("sample", 0) if opt.cmd == "demo" else read_batch(opt.input)
        result = run(
            tasks,
            model,
            mode=mode,
            allocator=allocator,
            budget=opt.budget,
            time_ms=opt.time_ms,
            advisor=advisor,
            call_limit=opt.calls,
        )
        data = result.record()
        data["time_ms"] = opt.time_ms
        if allocator is not None:
            data["allocator_id"] = digest(allocator)
        if opt.trace:
            for i, row in enumerate(result.trace, 1):
                print(
                    f"{i:3} {row['task']:14} {row['actor']:12} {row['operation']:18} "
                    f"{row['verdict']:10} {row['before']} -> {row['best']}"
                )
        print(f"{mode} / {len(result.trace)} of {opt.budget} attempts / {result.stop}")
        code = 0
        for s in result.states:
            if s.best is None:
                code = 2
                print(f"{s.task.name}  UNSOLVED")
                continue
            steps = [s.program.base] + [f"{e}@{k}" for e, k in s.program.edits]
            sign = "max" if family(s.case) == "knapsack" else "min"
            print(
                f"{s.task.name:15} {sign} {s.best:>6}  bound {bound(s.case):>6}   "
                + " -> ".join(steps)
            )
            if opt.cmd == "solve":
                print("    " + json.dumps(s.solution))
        if advisor is not None:
            print("Adviser", result.advisor_stats)
        if opt.emit:
            if code:
                print("No export. Some tasks are still unsolved.")
            else:
                save(opt.emit, render(result))
    if opt.out:
        save(opt.out, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    return code


def main(argv=None):
    cli = parser()
    try:
        return execute(cli.parse_args(argv))
    except (ValueError, OSError, RecursionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
