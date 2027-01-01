"""Construct and repair short schedules. The search has explicit work limits."""

from . import scheduling, structured


def suitable(case: scheduling.Instance) -> bool:
    n, m = len(case.jobs), case.machines
    return n >= 16 and m >= 3 and 2 * m <= n <= 7 * m


def _by_count(case: scheduling.Instance, order, q, k) -> tuple[int, ...]:
    """Reserve k machines for the lightest (q+1)k jobs. No hard assignment rule."""
    jobs, m = case.jobs, case.machines
    pivot = q * (m - k)
    assigned = [0] * len(order)
    for part, first, size in ((order[:pivot], 0, m - k), (order[pivot:], m - k, k)):
        loads = [0] * size
        for i in part:
            j = loads.index(min(loads))
            loads[j] += jobs[i]
            assigned[i] = first + j
    return tuple(assigned)


def refine(case: scheduling.Instance, seed, stats=None):
    """Try a second starting partition only when it lowers the initial peak.

    Local trades can favor the original start even if the split looks better
    at first. Keep both paths in that case. Each gets at most 32 rounds,
    and only the winning path can request a further paid continuation.
    """
    if not suitable(case):
        return seed
    peak = scheduling.makespan(case, seed)
    if peak <= case.count_bound:
        return seed
    n = len(case.jobs)
    q, k = divmod(n, case.machines)
    if not k:
        return structured.group_swap(case, seed, stats)
    order = sorted(range(n), key=case.jobs.__getitem__, reverse=True)
    split = _by_count(case, order, q, k)
    split = scheduling._polish(case, split, case.count_bound, pairs=True)
    alt = scheduling.makespan(case, split)
    if alt >= peak:
        return structured.group_swap(case, seed, stats)
    if stats is not None:
        stats.split = True
    if alt <= case.count_bound:
        return split
    answer = structured.group_swap(case, split, stats)
    alt = scheduling.makespan(case, answer)
    if alt <= case.count_bound:
        return answer
    other = structured.Effort() if stats is not None else None
    backup = structured.group_swap(case, seed, other)
    if stats is not None:
        stats.compared = True
        stats.pairs += other.pairs
        stats.swaps += other.swaps
    if scheduling.makespan(case, backup) >= alt:
        return answer
    if stats is not None:
        stats.split = False
        stats.capped = other.capped
    return backup


def _rebuild(p, subset, peak, allowance):
    """Reassign at most twenty jobs on three machines by bounded branch and bound.

    The loads u, v and w stay sorted, and a, b and c keep their original
    labels. Identical loads have interchangeable futures. Exhausting the
    node allowance says nothing about the original scheduling optimum.
    """
    order = sorted(subset, key=p.__getitem__, reverse=True)
    n = len(order)
    if not n or n > 20:
        return None
    jobs = [p[i] for i in order]
    if n <= 3:
        if jobs[0] >= peak:
            return None
        return [[j] for j in order] + [[] for _ in range(3 - n)]
    total = sum(jobs)
    lower = max((total + 2) // 3, jobs[0], jobs[2] + jobs[3])
    # Among 3k+1 jobs, one machine takes at least k+1.
    if n >= 7:
        lower = max(lower, sum(jobs[4:7]))
    if n >= 10:
        lower = max(lower, sum(jobs[6:10]))
    if lower >= peak:
        return None
    labels = [0] * n
    chosen = None
    light = jobs[-1]

    def visit(i, u, v, w, a, b, c):
        nonlocal peak, chosen
        if not allowance[0] or peak <= lower or w >= peak:
            return
        allowance[0] -= 1
        x = jobs[i]
        if u + x >= peak:
            return
        if i == n - 1:
            peak = max(u + x, w)
            labels[i] = a
            chosen = tuple(labels)
            return
        target = peak - 1
        # The fullest machine may have unusable space. Also the number
        # of slots for even the lightest job must cover all remaining jobs.
        if 3 * target - total < target - w < light:
            return
        if (target - u) // light + (target - v) // light + (target - w) // light < n - i:
            return
        if w != v and w + x < peak:
            labels[i] = c
            visit(i + 1, u, v, w + x, a, b, c)
        if v != u and v + x < peak:
            labels[i] = b
            if v + x <= w:
                visit(i + 1, u, v + x, w, a, b, c)
            else:
                visit(i + 1, u, w, v + x, a, c, b)
        if u + x < peak:
            labels[i] = a
            if u + x <= v:
                visit(i + 1, u + x, v, w, a, b, c)
            elif u + x <= w:
                visit(i + 1, v, u + x, w, b, a, c)
            else:
                visit(i + 1, v, w, u + x, b, c, a)

    # The largest job can go to any of the three machines.
    visit(1, 0, 0, jobs[0], 1, 2, 0)
    if chosen is None:
        return None
    bins = [[], [], []]
    for label, j in zip(chosen, order, strict=True):
        bins[label].append(j)
    return bins


def blocked_move(case, assignment, peak):
    """If one full machine cannot transfer its lightest job, no move can win.

    A strict improvement of two loads never decreases their minimum.
    Therefore later moves in the same pass cannot create more room.
    """
    loads = [0] * case.machines
    least = [peak] * case.machines
    for t, k in zip(case.jobs, assignment, strict=True):
        loads[k] += t
        if t < least[k]:
            least[k] = t
    room = peak - min(loads)
    return any(v == peak and least[i] >= room for i, v in enumerate(loads))


def _windows(order):
    # Start with the two lightest machines. Then alternate which of the
    # two to pair with a third, in increasing order of its current load.
    yield order[0], order[1]
    for i, v in enumerate(order[2:]):
        yield order[i % 2], v


def improve(case: scheduling.Instance, incumbent, stats=None):
    """One paid repair. Reopen assignments across three machines at a time."""
    peak = scheduling.makespan(case, incumbent)
    jobs, m = case.jobs, case.machines
    if m < 3 or peak <= case.count_bound:
        return incumbent
    load = [0] * m
    parts = [[] for _ in load]
    for j, k in enumerate(incumbent):
        load[k] += jobs[j]
        parts[k].append(j)
    nodes = 950
    seen = set()
    for _ in range(9):
        high = max(load)
        if not nodes or high <= case.count_bound or high - min(load) < 2:
            break
        source = load.index(high)
        peers = sorted((k for k in range(m) if k != source), key=load.__getitem__)
        for a, b in _windows(peers):
            if len(seen) >= 14 or not nodes:
                break
            if load[a] + load[b] + high > 3 * (high - 1):
                continue
            group = parts[source] + parts[a] + parts[b]
            if len(group) > 20:
                continue
            key = tuple(sorted(group))
            if key in seen:
                continue
            seen.add(key)
            cap = min(120, nodes)
            allowance = [cap]
            result = _rebuild(jobs, group, high, allowance)
            nodes -= cap - allowance[0]
            if stats is not None:
                stats.windows += 1
                stats.nodes += cap - allowance[0]
            if result is not None:
                for k, part in zip((source, a, b), result, strict=True):
                    parts[k] = part
                    load[k] = sum(jobs[j] for j in part)
                if stats is not None:
                    stats.changes += 1
                break
        else:
            break
        if len(seen) >= 14:
            break
    # A different machine can still hold the original peak.
    if max(load) >= peak:
        return incumbent
    assignment = [0] * len(jobs)
    for k, part in enumerate(parts):
        for j in part:
            assignment[j] = k
    return tuple(assignment)
