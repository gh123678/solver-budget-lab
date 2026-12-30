"""Wall-clock comparison for built-in solvers, with a replayable decision log."""

import argparse
import json
import platform
import random
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns

from . import __version__
from .experiment import development_score, family, holdout_score, summarize_selection
from .workflow import State, choose, update

STRATEGIES = ("round_robin", "adaptive", "layered", "sorted_first", "search_first")


def _counts(*values):
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("counts and durations must be nonnegative integers")


def _settings(start, seeds, repeats, budget_ns, reserve_ns):
    _counts(start, seeds, repeats, budget_ns, reserve_ns)
    if not seeds or not repeats:
        raise ValueError("use positive sample sizes")


def strategy(domain, name):
    """Extra controls reorder the same methods while retaining the round-robin queue."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name}")
    if name in ("sorted_first", "search_first"):
        order = (1, 2, 0) if name == "sorted_first" else (2, 1, 0)
        methods = tuple(domain.solvers.items())
        return replace(domain, solvers=dict(methods[i] for i in order)), "round_robin"
    return domain, name


def _measure(domain, batch, method, bounds, deadline, clock):
    """Charge solver and validator separately, including time spent on failed calls."""
    solve_ns = check_ns = 0
    values = []
    solver = domain.solvers[method]
    try:
        for case, bound in zip(batch, bounds, strict=True):
            start = clock()
            if start >= deadline:
                return None, "deadline", solve_ns, check_ns
            try:
                answer = solver(case)
            finally:
                stop = clock()
                solve_ns += stop - start
            if stop >= deadline:
                return None, "deadline", solve_ns, check_ns
            start = clock()
            if start >= deadline:
                return None, "deadline", solve_ns, check_ns
            try:
                actual = domain.validate(case, answer)
            finally:
                stop = clock()
                check_ns += stop - start
            if stop >= deadline:
                return None, "deadline", solve_ns, check_ns
            values.append(domain.ratio(bound, actual))
    except Exception as exc:
        return None, type(exc).__name__, solve_ns, check_ns
    return fmean(values), None, solve_ns, check_ns


def timed_run(domain, dev, bounds, name, budget_ns, reserve_ns=0, *, clock=perf_counter_ns):
    """Cooperative deadline: an in-flight Python function can finish late, never earn credit."""
    _counts(budget_ns, reserve_ns)
    if (
        not dev
        or len(dev) != len(bounds)
        or any(
            not batch or len(batch) != len(ref) for batch, ref in zip(dev, bounds, strict=True)
        )
    ):
        raise ValueError("supply development cases and matching bounds")
    domain, policy = strategy(domain, name)
    methods = tuple(domain.solvers)
    states = [State() for _ in dev]
    events = []
    zero = clock()
    deadline = zero + budget_ns
    stop_reason = "exhausted"
    for step in range(1, 1 + len(dev) * len(methods)):
        started = clock()
        if started >= deadline or started + reserve_ns > deadline:
            stop_reason = "reserve" if started < deadline else "deadline"
            break
        task = choose(states, len(methods), policy)
        method = methods[states[task].attempts]
        selected = clock()
        score, error, solve_ns, check_ns = _measure(
            domain, dev[task], method, bounds[task], deadline, clock
        )
        ready = clock()
        if ready >= deadline:
            error, score = "deadline", None
        states[task], event = update(states[task], step, task, method, score, error)
        events.append(
            {
                **vars(event),
                "start_ns": started - zero,
                "ready_ns": ready - zero,
                "choose_ns": selected - started,
                "solve_ns": solve_ns,
                "validate_ns": check_ns,
            }
        )
        if error == "deadline":
            stop_reason = "deadline"
            break
    return {
        "strategy": name,
        "elapsed_ns": clock() - zero,
        "stop": stop_reason,
        "events": events,
        "selection": [asdict(s) for s in states],
    }


def replay_run(domain, dev, record, budget_ns, reserve_ns=0):
    """Check chronology and replay the decisions. Durations themselves are observations."""

    def score(task, method):
        return development_score(domain, dev[task], method)

    return _replay_run(domain, len(dev), record, budget_ns, reserve_ns, score)


def _replay_run(domain, count, record, budget_ns, reserve_ns, evaluate):
    _counts(budget_ns, reserve_ns, record["elapsed_ns"])
    domain, policy = strategy(domain, record["strategy"])
    methods = tuple(domain.solvers)
    states = [State() for _ in range(count)]
    last = 0
    for step, row in enumerate(record["events"], 1):
        start, ready = row["start_ns"], row["ready_ns"]
        costs = [row[k] for k in ("choose_ns", "solve_ns", "validate_ns")]
        _counts(start, ready, *costs)
        if not (
            last <= start < budget_ns
            and start + reserve_ns <= budget_ns
            and start + sum(costs) <= ready <= record["elapsed_ns"]
        ):
            raise ValueError("invalid event timing")
        task = choose(states, len(methods), policy)
        if task is None:
            raise ValueError("portfolio exhausted")
        method = methods[states[task].attempts]
        if ready >= budget_ns:
            score, error = None, "deadline"
        else:
            try:
                score, error = evaluate(task, method), None
            except Exception as exc:
                score, error = None, type(exc).__name__
        states[task], event = update(states[task], step, task, method, score, error)
        if any(type(row[k]) is not type(v) or row[k] != v for k, v in vars(event).items()):
            raise ValueError(f"event {step} differs from deterministic replay")
        last = ready
    elapsed = record["elapsed_ns"]
    exhausted = len(record["events"]) == count * len(methods)
    if last >= budget_ns:
        valid = record["stop"] == "deadline"
    elif exhausted:
        valid = record["stop"] == "exhausted"
    elif record["stop"] == "reserve":
        valid = reserve_ns > 0 and elapsed + reserve_ns > budget_ns
    else:
        valid = record["stop"] == "deadline" and elapsed >= budget_ns
    if not valid or [asdict(s) for s in states] != record["selection"]:
        raise ValueError("invalid stopping condition or final selection")
    return tuple(states)


def _test(domain, states, test, references):
    return summarize_selection(
        states, lambda i, method: holdout_score(domain, test[i], references[i], method)
    )


def summaries(rows, budget_ns):
    """Show run-to-run variation, keeping repeated observations of a seed together."""
    repeats = sorted({r["repeat"] for r in rows})
    output = []
    for name in STRATEGIES:
        sample = [r for r in rows if r["strategy"] == name]
        means = [
            fmean(r["quality"] for r in sample if r["repeat"] == repeat) for repeat in repeats
        ]
        output.append(
            {
                "strategy": name,
                "quality_median": median(means),
                "quality_range": [min(means), max(means)],
                "quality_by_repeat": means,
                "mean_covered_quality": fmean(r["covered_quality"] for r in sample),
                "mean_covered": fmean(r["covered"] for r in sample),
                "mean_attempts": fmean(len(r["events"]) for r in sample),
                "median_elapsed_ns": median(r["elapsed_ns"] for r in sample),
                "max_overrun_ns": max(0, max(r["elapsed_ns"] for r in sample) - budget_ns),
                "median_solver_ns": median(
                    sum(e["solve_ns"] for e in r["events"]) for r in sample
                ),
                "median_validation_ns": median(
                    sum(e["validate_ns"] for e in r["events"]) for r in sample
                ),
                "deadline_rejections": sum(
                    e["error"] == "deadline" for r in sample for e in r["events"]
                ),
            }
        )
    return output


def benchmark(problem, start, seeds, repeats, budget_ns, reserve_ns=0):
    _settings(start, seeds, repeats, budget_ns, reserve_ns)
    domain = family(problem)
    rows = []
    for seed in range(start, start + seeds):
        specs = domain.profiles(seed)
        dev = domain.draw(seed, specs, "dev")
        prep = perf_counter_ns()
        bounds = tuple(tuple(map(domain.bound, batch)) for batch in dev)
        prep_ns = perf_counter_ns() - prep
        frozen = []
        for repeat in range(repeats):
            names = list(STRATEGIES)
            random.Random(f"order-{seed}-{repeat}").shuffle(names)
            for name in names:
                run = timed_run(domain, dev, bounds, name, budget_ns, reserve_ns)
                frozen.append({"seed": seed, "repeat": repeat, **run})
        test = domain.draw(seed, specs, "test")
        ref = perf_counter_ns()
        targets = tuple(tuple(map(domain.exact, batch)) for batch in test)
        ref_ns = perf_counter_ns() - ref
        for row in frozen:
            states = tuple(State(**s) for s in row["selection"])
            before = perf_counter_ns()
            metrics = _test(domain, states, test, targets)
            rows.append(
                {
                    **row,
                    **metrics,
                    "holdout_ns": perf_counter_ns() - before,
                    "shared_bound_ns": prep_ns,
                    "shared_reference_ns": ref_ns,
                }
            )
    return {
        "version": __version__,
        "python": platform.python_version(),
        "family": problem,
        "start": start,
        "seeds": seeds,
        "repeats": repeats,
        "budget_ns": budget_ns,
        "reserve_ns": reserve_ns,
        "summary": summaries(rows, budget_ns),
        "runs": rows,
    }


def _replay_seed(domain, seed, rows, budget_ns, reserve_ns):
    # Repetitions share deterministic case scores during verification only.
    # Timed execution always runs each solver and validator from scratch.
    specs = domain.profiles(seed)
    dev = domain.draw(seed, specs, "dev")

    @cache
    def evaluate(i, method):
        return development_score(domain, dev[i], method)

    frozen = [
        _replay_run(domain, len(dev), row, budget_ns, reserve_ns, evaluate) for row in rows
    ]
    test = domain.draw(seed, specs, "test")
    targets = tuple(tuple(map(domain.exact, batch)) for batch in test)

    @cache
    def score(i, method):
        return holdout_score(domain, test[i], targets[i], method)

    for row, states in zip(rows, frozen, strict=True):
        metrics = summarize_selection(states, score)
        if any(row[k] != v for k, v in metrics.items()):
            raise ValueError("holdout metrics differ")


def replay(report):
    domain = family(report["family"])
    if report["version"] != __version__:
        raise ValueError("use the recording's package version for replay")
    start, seeds, repeats = report["start"], report["seeds"], report["repeats"]
    budget_ns, reserve_ns = report["budget_ns"], report["reserve_ns"]
    _settings(start, seeds, repeats, budget_ns, reserve_ns)
    if len(report["runs"]) != seeds * repeats * len(STRATEGIES):
        raise ValueError("incomplete timing comparison")
    groups = {}
    shared = {}
    for row in report["runs"]:
        seed = row["seed"]
        prep = row["shared_bound_ns"], row["shared_reference_ns"]
        _counts(seed, row["repeat"], row["holdout_ns"], *prep)
        if shared.setdefault(seed, prep) != prep:
            raise ValueError("inconsistent shared preparation times")
        key = row["repeat"], row["strategy"]
        group = groups.setdefault(seed, {})
        if (
            not start <= seed < start + seeds
            or row["repeat"] >= repeats
            or row["strategy"] not in STRATEGIES
            or key in group
        ):
            raise ValueError("unexpected or repeated observation")
        group[key] = row
    for seed, group in groups.items():
        _replay_seed(domain, seed, group.values(), budget_ns, reserve_ns)
    if report["summary"] != summaries(report["runs"], report["budget_ns"]):
        raise ValueError("summary differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("scheduling", "knapsack"), default="scheduling")
    parser.add_argument("--budget-us", type=int, default=1000)
    parser.add_argument(
        "--reserve-us", type=int, default=0, help="minimum time to start a trial"
    )
    parser.add_argument("--start", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--out", type=Path)
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        report = json.loads(args.replay.read_bytes())
        replay(report)
        print(f"Verified {len(report['runs'])} selections and their holdout metrics.")
        return
    if (
        min(args.start, args.budget_us, args.reserve_us) < 0
        or min(args.seeds, args.repeats) < 1
    ):
        parser.error("invalid time allowance or sample size")
    if args.out and args.out.exists():
        parser.error("output already exists")
    report = benchmark(
        args.family,
        args.start,
        args.seeds,
        args.repeats,
        1000 * args.budget_us,
        1000 * args.reserve_us,
    )
    print("Strategy       Median     Range of repeat means    Attempts    Covered")
    for row in report["summary"]:
        low, high = row["quality_range"]
        print(
            f"{row['strategy']:<14} {row['quality_median'] * 100:>6.2f}     "
            f"{100 * low:>6.2f} - {100 * high:>6.2f}        "
            f"{row['mean_attempts']:>6.2f}      {row['mean_covered']:>6.2f}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")


if __name__ == "__main__":
    main()
