"""Train on failed allocations, select on development batches, then challenge once."""

from __future__ import annotations

from collections import defaultdict
from math import log
from statistics import fmean

from . import comparison, learning, ranking
from .allocation import base_allocator, digest
from .domain import batch, family, signature
from .evaluate import paired
from .scenarios import scenario
from .search import run

GROUPS = (
    "balanced",
    "varied",
    "shifted",
    "single",
    "noisy",
    "structured",
    "short_runs",
    "pricing",
)
BUDGETS = tuple(9 + x for x in learning.SLOTS)


def _claim(ids, seen):
    if len(set(ids)) != len(ids) or not seen.isdisjoint(ids):
        raise ValueError("Repeated case across experiment splits")
    seen.update(ids)


def _trajectories(split, index, group):
    return tuple(learning.observe(t) for t in scenario(split, index, group))


def propose(start, size, incumbent, rehearse, seen, previous_fit):
    """Previous mistakes come from fit data only. No measured check scores enter training."""
    base = base_allocator()
    seen.update(base["training_ids"])
    indices = list(range(start, start + 4 * size)) + list(rehearse)
    batches = []
    errors = []
    for i in indices:
        paths = _trajectories("fit", i, GROUPS[i % len(GROUPS)])
        batches.append(paths)
        errors.append(learning.misses(paths, incumbent or base))
    training_ids = [t.case_id for paths in batches for t in paths]
    # Prior fit batches may be intentionally reused, never a check or selection batch.
    _claim(training_ids, seen)
    seen.update(previous_fit)
    ranked = sorted(range(len(indices)), key=errors.__getitem__, reverse=True)
    data = ranking.prepare(batches, base)
    candidates = {
        "rank-1": ranking.fit(data, horizon=1),
        "rank-3": ranking.fit(data),
        "rank-3-deep": ranking.fit(data, depth=4),
        "rank-1-deep": ranking.fit(data, horizon=1, depth=4),
        "visit-3": ranking.fit(data, pairwise=False),
    }
    scores = {k: {} for k in candidates}
    attempts = sum(t.attempts for paths in batches for t in paths)
    train_attempts = attempts
    select_ids = []
    for group in GROUPS:
        totals = defaultdict(list)
        for i in range(start, start + size // 2):
            paths = _trajectories("select", i, group)
            ids = [t.case_id for t in paths]
            _claim(ids, seen)
            select_ids.extend(ids)
            attempts += sum(t.attempts for t in paths)
            control = fmean(learning.replay(paths, "focus"))
            for name, p in candidates.items():
                gain = fmean(learning.replay(paths, "learned", p)) - control
                totals[name].append(100 * gain / len(paths))
        for name in candidates:
            scores[name][group] = round(fmean(totals[name]), 9)

    def merit(name):
        values = scores[name].values()
        return fmean(values) + min(0.0, min(values))

    winner = max(candidates, key=merit)
    return {
        "choice": winner,
        "development_log_pct": scores,
        "fit_attempts": train_attempts,
        "development_attempts": attempts - train_attempts,
        "fit_regret_log_pct": round(100 * fmean(errors) / 9, 9),
        "rehearse": [indices[j] for j in ranked[: size // 2] if errors[j] > 1e-12],
        "selected_ids": select_ids,
        "policy": candidates[winner],
    }


def _solve(tasks, mode, model, allocator):
    """Direct solve and replay, independent of all comparison cursors."""
    answer = run(
        comparison.fresh(tasks), model, mode=mode, allocator=allocator, budget=max(BUDGETS)
    ).checked()
    return [
        comparison.Event(
            row["task"],
            row["operation"],
            row["step"],
            row["verdict"],
            row["objective"],
            row["best"],
        )
        for row in answer.trace
    ]


def _curve(tasks, events):
    current = {}
    rows = []
    j = 0
    for cap in BUDGETS:
        while j < min(cap, len(events)):
            row = events[j]
            if row.verdict not in ("accepted", "unchanged"):
                raise ValueError("Invalid verification trial")
            current[row.task] = row.best
            j += 1
        if len(current) != len(tasks) or None in current.values():
            raise ValueError("Incomplete verification")
        rows.append([current[t.name] for t in tasks])
    return rows


def _prefixes(tasks, mode, model, allocator):
    events = _solve(tasks, mode, model, allocator)
    return _curve(tasks, events), len(events)


def _compare(tasks, policies, model):
    # Run the challenger directly. For every batch, compare every paid
    # decision against a separate replay under the same budget.
    candidate = _solve(tasks, "learned", model, policies["candidate"][1])
    outcomes = {"candidate": _curve(tasks, candidate)}
    trials = len(candidate)
    controls = 0
    pool = comparison.Comparison(tasks)
    for name, (mode, weights) in policies.items():
        if name == "candidate":
            continue
        if mode == "D":
            outcomes[name], used = _prefixes(tasks, mode, model, weights)
        else:
            events = pool.play(mode, weights, max(BUDGETS))
            outcomes[name] = _curve(tasks, events)
            used = len(events)
            controls += used
        trials += used
    shared = controls - pool.executed
    before = pool.executed
    if pool.play("learned", policies["candidate"][1], max(BUDGETS)) != candidate:
        raise ValueError("Replayed decisions differ from the independent candidate")
    return outcomes, trials, shared, pool.executed - before


def _summary(observations):
    delta = paired(observations)
    return {
        "log_pct": delta["delta_pp"],
        "interval": delta["batch_ci95_pp"],
        **{k: delta[k] for k in ("wins", "ties", "losses")},
    }


def decision(evidence):
    """Screen challengers conservatively. A release still needs independent evaluation."""
    reasons = []
    for tag, row in evidence.items():
        if tag in ("focus", "previous", "base"):
            if row["interval"] is None or row["interval"][0] <= 0 or row["log_pct"] < 0.004:
                reasons.append(f"{tag}/inconclusive")
            for field in ("groups", "families", "budgets"):
                for name, value in row[field].items():
                    if value < -0.03:
                        reasons.append(f"{tag}/{field}/{name}")
        if row["log_pct"] < -0.01:
            reasons.append(f"{tag}/overall")
        if row["small"] < -0.015:
            reasons.append(f"{tag}/small")
    return sorted(reasons)


def challenge(start, size, candidate, incumbent, model, seen):
    """Verify one frozen candidate on fresh batches with no opportunity to refit."""
    policies = {"focus": ("focus", None), "recent": ("recent", None), "D": ("D", None)}
    policies["base"] = ("learned", base_allocator())
    if incumbent and digest(incumbent) != digest(policies["base"][1]):
        policies["previous"] = ("learned", incumbent)
    policies["candidate"] = ("learned", candidate)
    columns = {key: defaultdict(list) for key in policies if key != "candidate"}
    check_ids = []
    attempts = reused = extra = 0
    frozen = digest(candidate)
    for group in (*GROUPS, "small"):
        for i in range(start, start + size):
            tasks = (
                batch("dev", 2_000_000_000 + i)
                if group == "small"
                else scenario("check", i, group)
            )
            ids = [signature(t.case) for t in tasks]
            _claim(ids, seen)
            check_ids.extend(ids)
            kinds = [family(t.case) for t in tasks]
            outcomes, used, saved, audit = _compare(tasks, policies, model)
            attempts += used
            reused += saved
            extra += audit
            for name, target in columns.items():
                gains = []
                for cap, trial, base in zip(
                    BUDGETS, outcomes["candidate"], outcomes[name], strict=True
                ):
                    row = []
                    for kind, a, b in zip(kinds, trial, base, strict=True):
                        diff = 100 * log(a / b) * (1 if kind == "knapsack" else -1)
                        row.append(diff)
                        if group != "small":
                            target[kind].append(diff)
                    gains.append(fmean(row))
                    if group != "small":
                        target[cap].append(gains[-1])
                target[group].append(fmean(gains))
    if digest(candidate) != frozen:
        raise ValueError("Candidate changed during verification")
    evidence = {}
    for tag, target in columns.items():
        evidence[tag] = {
            **_summary([x for g in GROUPS for x in target[g]]),
            "small": round(fmean(target["small"]), 7),
            "groups": {g: round(fmean(target[g]), 7) for g in GROUPS},
            "budgets": {str(b): round(fmean(target[b]), 7) for b in BUDGETS},
            "families": {
                k: round(fmean(target[k]), 7) for k in ("tour", "schedule", "knapsack")
            },
        }
    return {
        "against": evidence,
        "reasons": decision(evidence),
        "check_ids": check_ids,
        "check_attempts": attempts,
        "reused_attempts": reused,
        "audit_attempts": extra,
        "executed_attempts": attempts - reused + extra,
    }
