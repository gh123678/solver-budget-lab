"""Deterministic construction rules and bounded, feedback-driven solution edits."""

from bisect import bisect_right
from heapq import heappop, heappush
from itertools import combinations

from . import cardinality, knapsack, packing, repack, scheduling, structured

Case = scheduling.Instance | knapsack.Bag
Answer = tuple[int, ...]

_SCHEDULE = ("longest", "best_fit", "slack", "difference", "dynamic_target", "subset_fit")
_PACK = ("density", "value", "adjusted", "value_seed", "scarcity", "branch")

_JOB_FIELDS = (
    "size",
    "machines",
    "parallelism",
    "partial_batch",
    "bound_utilization",
    "largest_to_bound",
    "smallest_to_largest",
    "mean_to_largest",
    "large_share",
    "small_share",
    "distinct_share",
    "ascending_share",
)
_BAG_FIELDS = (
    "size",
    "capacity_share",
    "largest_to_capacity",
    "smallest_to_largest",
    "mean_weight_to_largest",
    "mean_value_to_largest",
    "large_share",
    "density_spread",
    "weight_value_alignment",
    "distinct_weight_share",
    "distinct_density_share",
    "ascending_density_share",
)


def feature_names(case: Case) -> tuple[str, ...]:
    if isinstance(case, scheduling.Instance):
        return _JOB_FIELDS
    if isinstance(case, knapsack.Bag):
        return _BAG_FIELDS
    raise TypeError("expected a scheduling.Instance or knapsack.Bag")


def _rising(values: Answer) -> float:
    return sum(a < b for a, b in zip(values, values[1:], strict=False)) / max(
        1, len(values) - 1
    )


def features(case: Case) -> tuple[float, ...]:
    """Use only input statistics. All ratios stay in [0, 1] for integer inputs."""
    if isinstance(case, scheduling.Instance):
        p, m = case.jobs, case.machines
        n, high, bound = len(p), max(p), case.lower_bound
        return (
            n / (n + 20),
            m / (m + 4),
            m / (n + m),
            (n % m) / m,
            sum(p) / (m * bound),
            high / bound,
            min(p) / high,
            sum(p) / (n * high),
            sum(2 * t > bound for t in p) / n,
            sum(5 * t <= bound for t in p) / n,
            len(set(p)) / n,
            _rising(p),
        )
    if not isinstance(case, knapsack.Bag):
        raise TypeError("expected a scheduling.Instance or knapsack.Bag")
    weights, profits = zip(*case.items, strict=True)
    n = len(weights)
    cap = case.capacity
    # Integer density keys retain exact ties (see knapsack.by_density).
    square = max(weights) ** 2
    density = tuple(v * square // w for w, v in case.items)
    # Map the signed correlation to [0,1]. Constant weights or values are neutral.
    a = n * sum(w * w for w in weights) - sum(weights) ** 2
    b = n * sum(v * v for v in profits) - sum(profits) ** 2
    c = n * sum(v * w for w, v in case.items) - sum(weights) * sum(profits)
    alignment = 0.5 if a * b == 0 else 0.5 + (0.5 if c > 0 else -0.5) * (c * c / (a * b)) ** 0.5
    return (
        n / (n + 20),
        min(cap, sum(weights)) / sum(weights),
        max(weights) / cap,
        min(weights) / max(weights),
        sum(weights) / (n * max(weights)),
        sum(profits) / (n * max(profits)),
        sum(2 * w > cap for w in weights) / n,
        (max(density) - min(density)) / max(density),
        alignment,
        len(set(weights)) / n,
        len(set(density)) / n,
        _rising(density),
    )


def methods(case: Case) -> tuple[str, ...]:
    if isinstance(case, scheduling.Instance):
        return _SCHEDULE
    if isinstance(case, knapsack.Bag):
        return _PACK
    raise TypeError("expected a scheduling.Instance or knapsack.Bag")


def _difference(case: scheduling.Instance) -> Answer:
    """Multiway differencing pairs the heaviest bin of one group with the lightest of another."""
    m = case.machines
    queue = []

    def push(parts):
        parts.sort()
        heappush(queue, (parts[0][0] - parts[-1][0], parts))

    for i, t in enumerate(case.jobs):
        push([(0, ())] * (m - 1) + [(t, (i,))])
    while len(queue) > 1:
        left = heappop(queue)[1]
        right = heappop(queue)[1]
        push([(a + b, x + y) for (a, x), (b, y) in zip(left, reversed(right), strict=True)])
    assignment = [0] * len(case.jobs)
    for k, (_, indices) in enumerate(queue[0][1]):
        for i in indices:
            assignment[i] = k
    return tuple(assignment)


def _fill_machine(p: Answer, pending: list[int], target: int) -> set[int]:
    """Anchor the first job and fill its slack with a bounded bitset."""
    selected = {pending[0]}
    room = target - p[pending[0]]
    if room <= 0:
        return selected
    # Round job sizes up. Even for billion-unit times, occupancy fits in 8193 bits.
    unit = (room + 8191) // 8192
    cap = room // unit
    mask = (1 << (cap + 1)) - 1
    reachable = 1
    history = []
    for i in pending[1:]:
        demand = (p[i] + unit - 1) // unit
        if demand > cap:
            continue
        more = (reachable << demand) & mask
        if more & ~reachable:
            history.append((reachable, demand, i))
            reachable |= more
            if reachable.bit_length() == cap + 1:
                break
    left = reachable.bit_length() - 1
    for previous, demand, i in reversed(history):
        if not previous >> left & 1:
            selected.add(i)
            left -= demand
    return selected


def _ordered_fill(p: Answer, pending: list[int], target: int) -> set[int]:
    """Fill from a descending list. Specialize spaces that fit at most two more jobs."""
    head = pending[0]
    room = target - p[head]
    n = len(pending)
    if n <= 1 or room < p[pending[-1]]:
        return {head}
    if n >= 4 and p[pending[-1]] + p[pending[-2]] + p[pending[-3]] <= room:
        return _fill_machine(p, pending, target)
    # Match _fill_machine's upward rounding and earliest discovery order.
    unit = (room + 8191) // 8192
    cap = room // unit
    w = [p[i] for i in pending] if unit == 1 else [(p[i] + unit - 1) // unit for i in pending]
    first = 1
    while first < n and w[first] > cap:
        first += 1
    if first == n:
        return {head}
    best = w[first]
    if best == cap or first + 1 == n or w[-1] + w[-2] > cap:
        return {head, pending[first]}
    # Visit second indices in order. As the second job gets lighter,
    # the earliest feasible partner can only move towards the front.
    j = first + 1
    while w[j - 1] + w[j] > cap:
        j += 1
    i = j - 1
    pair = None
    for k in range(j, n):
        while i > first and w[i - 1] + w[k] <= cap:
            i -= 1
        total = w[i] + w[k]
        if total > best:
            best = total
            pair = (i, k)
        if best == cap or i == first:
            break
    if pair is None:
        return {head, pending[first]}
    return {head, pending[pair[0]], pending[pair[1]]}


def _subset_fit(
    case: scheduling.Instance, current: Answer, step: int = 0, *, start: int | None = None
) -> Answer:
    """Probe target loads or alternate anchors, retaining only reductions in the peak."""
    p = case.jobs
    m = case.machines
    lo = case.lower_bound if start is None else start
    peak = max(_loads(case, current))
    total = sum(p) if start is not None else 0
    order = sorted(range(len(p)), key=lambda i: -p[i])
    for attempt in range(min(5, len(p) - 1) if step else 4):
        if peak <= lo:
            break
        if step:
            # Start from another anchor. This changes which combinations can
            # fill the first machine without having to change the peak first.
            pending = order.copy()
            anchor = 1 + (step - 1 + attempt) % (len(p) - 1)
            pending.insert(0, pending.pop(anchor))
            target = peak - 1
        else:
            target = lo if attempt == 0 else (lo + peak - 1) // 2
            pending = order
        result = [m - 1] * len(p)
        left = total
        for k in range(m - 1):
            if len(pending) <= m - k:
                for dst, i in enumerate(pending, k):
                    result[i] = dst
                break
            goal = target
            if start is not None:
                # Earlier fills can leave more work than the original
                # target allows. Raise the goal for this prefix only.
                bins = m - k
                if left > (peak - 1) * bins:
                    break
                goal = max(target, (left + bins - 1) // bins)
                if p[pending[0]] + p[pending[-1]] > goal:
                    i = pending[0]
                    result[i] = k
                    left -= p[i]
                    pending = pending[1:]
                    continue
            fill = (
                _ordered_fill
                if start is not None and not step and len(p) >= 16
                else _fill_machine
            )
            chosen = fill(p, pending, goal)
            for i in chosen:
                result[i] = k
                if start is not None:
                    left -= p[i]
            pending = [i for i in pending if i not in chosen]
        proposal = tuple(result)
        cost = max(_loads(case, proposal))
        if cost < peak:
            peak, current = cost, proposal
        if not step and cost > target:
            # A failed greedy fill guides the next probe only. It proves no bound.
            lo = target + 1
    return current


def _bundles(p: Answer, jobs: Answer, room: int, slack: int):
    """Offer high-fill groups first. Bit k records if a suffix can fill k time units."""
    flags = (1 << (room + 1)) - 1
    suffix = [1] * len(jobs)
    bits = 1
    for j in range(len(jobs) - 1, 0, -1):
        suffix[j] = bits
        d = p[jobs[j]]
        if d <= room:
            bits |= (bits << d) & flags
    need = room - slack
    while bits and bits.bit_length() > need:
        fill = bits.bit_length() - 1
        bits ^= 1 << fill
        stack = [(1, fill, (jobs[0],))]
        while stack:
            start, left, picked = stack.pop()
            if left == 0:
                yield picked, room - fill
                continue
            for j in range(len(jobs) - 1, start - 1, -1):
                t = p[jobs[j]]
                if t > left:
                    break
                if j > start and t == p[jobs[j - 1]]:
                    continue
                if suffix[j] >> (left - t) & 1:
                    stack.append((j + 1, left - t, picked + (jobs[j],)))


def _try_fill(p: Answer, jobs: Answer, goal: int, bins: int, slack: int, left: list[int]):
    """Try a few alternative bundles, sharing a strict node cap across probes."""
    if not left[0]:
        return None
    left[0] -= 1
    if p[jobs[0]] > goal:
        return None
    if bins == 1:
        return (jobs,)
    if len(jobs) <= bins:
        return tuple((i,) for i in jobs)
    # Of the first count*bins+1 jobs, one machine must take count+1.
    # Even the smallest such group must fit for this target to be viable.
    for count in range(1, (len(jobs) - 1) // bins + 1):
        end = count * bins + 1
        if sum(p[i] for i in jobs[end - count - 1 : end]) > goal:
            return None
    for chosen, lost in _bundles(p, jobs, goal - p[jobs[0]], slack):
        marked = set(chosen)
        rest = tuple(i for i in jobs if i not in marked)
        if not rest:
            return (chosen,)
        plan = _try_fill(p, rest, goal, bins - 1, slack - lost, left)
        if plan is not None:
            return (chosen,) + plan
        if left[0] <= 0:
            break
    return None


def _refill(case: scheduling.Instance, incumbent: Answer) -> Answer:
    """Escape a greedy fill plateau by reopening early group decisions."""
    p, m = case.jobs, case.machines
    peak = max(_loads(case, incumbent))
    bound = case.lower_bound
    if peak <= bound or peak > 8192 or m < 3 or m > 8 or len(p) > 26:
        return incumbent
    left = [18]
    order = tuple(sorted(range(len(p)), key=lambda i: -p[i]))
    total = sum(p)
    for attempt in range(3):
        if peak <= bound or not left[0]:
            break
        target = peak - 1 if attempt == 0 else (peak + bound - 1) // 2
        plan = _try_fill(p, order, target, m, target * m - total, left)
        if plan is not None:
            answer = [0] * len(p)
            for k, group in enumerate(plan):
                for i in group:
                    answer[i] = k
            peak, incumbent = target, tuple(answer)
        else:
            bound = target + 1
    return incumbent


def _bounded_fit(case: scheduling.Instance) -> Answer:
    """Probe a tighter interval, stopping when the prefix bound is attained."""
    limit = case.count_bound
    seed = scheduling.balanced_start(case)
    if max(_loads(case, seed)) <= limit:
        return seed
    answer = _subset_fit(case, seed, start=limit)
    if max(_loads(case, answer)) <= limit:
        return answer
    return _refill(case, answer)


def _schedule(case: scheduling.Instance, method: str) -> Answer:
    p, m = case.jobs, case.machines
    if m >= len(p):
        return tuple(range(len(p)))
    if method == "longest":
        return scheduling.longest_first(case)
    if method == "subset_fit":
        return _refill(case, _subset_fit(case, scheduling.longest_first(case)))
    if method == "difference":
        return _difference(case)
    order = sorted(range(len(p)), key=lambda i: -p[i])
    if method == "slack":
        groups = [order[i : i + m] for i in range(0, len(p), m)]
        groups.sort(key=lambda g: p[g[0]] - p[g[-1]], reverse=True)
        return scheduling._list_schedule(case, [i for group in groups for i in group])
    result = [0] * len(p)
    if method == "best_fit":
        target = case.lower_bound
        load = [0] * m
        for i in order:
            free = (k for k in range(m) if load[k] + p[i] <= target)
            k = max(free, key=load.__getitem__, default=None)
            if k is None:
                k = min(range(m), key=load.__getitem__)
            load[k] += p[i]
            result[i] = k
    else:
        # Recompute a soft fill target after closing each machine.
        total = sum(p)
        for k in range(m):
            if not order:
                break
            target = (total + m - k - 1) // (m - k)
            used = 0
            remaining = []
            for i in order:
                if used == 0 or used + p[i] <= target:
                    result[i] = k
                    used += p[i]
                else:
                    remaining.append(i)
            total -= used
            order = remaining
    return tuple(result)


def _pack(case: knapsack.Bag, method: str) -> Answer:
    if method == "density":
        return knapsack.density(case)
    items = case.items
    n = len(items)
    if method == "value":
        order = sorted(range(n), key=lambda i: (-items[i][1], items[i][0]))
    elif method == "value_seed":
        seed = max(range(n), key=lambda i: items[i][1])
        return knapsack._fill(case, knapsack.by_density(case), seed)[1]
    elif method == "adjusted":
        # Add the same notional overhead to all weights before ranking.
        order = knapsack._density_order([(n * w + case.capacity, v) for w, v in items])
    else:
        # Discount the density of the first blocked item by half, interpolating
        # between profit ranking and full fractional opportunity cost.
        order = knapsack.by_density(case)
        room = case.capacity
        for i in order:
            w, v = items[i]
            if w > room:
                net = [2 * p * w - q * v for q, p in items]
                order.sort(key=net.__getitem__, reverse=True)
                break
            room -= w
    return knapsack._fill(case, order)[1]


def construct(
    case: Case, method: str, *, stats: knapsack.BranchStats | None = None, effort=None
) -> Answer:
    if method == "partition_fit" and isinstance(case, scheduling.Instance):
        return repack.refine(case, _bounded_fit(case), effort)
    # Extra starts for ranked search do not change the legacy method list.
    if method == "bounded_fit" and isinstance(case, scheduling.Instance):
        return _bounded_fit(case)
    if method == "pair_balance" and isinstance(case, scheduling.Instance):
        return scheduling.balanced_start(case)
    if method == "quick_balance" and isinstance(case, scheduling.Instance):
        return scheduling.quick_balance(case)
    if method not in methods(case):
        raise ValueError(f"unknown construction method {method!r}")
    if isinstance(case, scheduling.Instance):
        return _schedule(case, method)
    if method == "branch":
        return knapsack.branch(case, stats)
    return _pack(case, method)


def _loads(case: scheduling.Instance, assignment: Answer) -> list[int]:
    load = [0] * case.machines
    for t, k in zip(case.jobs, assignment, strict=True):
        load[k] += t
    return load


def edits(case: Case, incumbent: Answer, step: int) -> tuple[str, ...]:
    """Prioritize repairs using load imbalance or the nearest blocked item."""
    if type(step) is not int or step < 1:
        raise ValueError("step must be a positive integer")
    if isinstance(case, scheduling.Instance):
        scheduling.makespan(case, incumbent)
        load = _loads(case, incumbent)
        peak = max(load)
        gap = peak - min(load)
        smallest = min(t for t, k in zip(case.jobs, incumbent, strict=True) if load[k] == peak)
        order = ["move", "rebalance", "swap", "two_for_one", "redistribute"]
        if smallest >= gap:
            order = ["swap", "rebalance", "two_for_one", "redistribute", "move"]
            if len(case.jobs) > 2 * case.machines and peak > case.lower_bound:
                order[0], order[1] = order[1], order[0]
    elif isinstance(case, knapsack.Bag):
        knapsack.value(case, incumbent)
        chosen = set(incumbent)
        room = case.capacity - sum(case.items[i][0] for i in chosen)
        missing = [w for j, (w, _) in enumerate(case.items) if j not in chosen]
        lightest = min((case.items[i][0] for i in chosen), default=0)
        order = ["refill", "pair_in", "pair_out", "force"]
        if missing and min(missing) > room:
            order = (
                ["pair_out", "force", "pair_in", "refill"]
                if min(missing) > room + lightest
                else ["pair_in", "refill", "force", "pair_out"]
            )
        order.insert(0 if len(case.items) >= 6 else 1, "exchange")
    else:
        raise TypeError("expected a scheduling.Instance or knapsack.Bag")
    # Rotate on retries, even when a rejected move leaves the incumbent unchanged.
    k = (step - 1) % len(order)
    return tuple(order[k:] + order[:k])


def _rebalance(case: scheduling.Instance, current: Answer, step: int) -> Answer:
    """Redistribute jobs across a bottleneck and a few light machines."""
    load = _loads(case, current)
    peak = max(load)
    answer = list(current)
    critical = [k for k, v in enumerate(load) if v == peak]
    for start in range(0, min(12, len(critical)), 3):
        peers = sorted((k for k, v in enumerate(load) if v < peak), key=load.__getitem__)
        if not peers:
            break
        group = critical[start : start + 3]
        group.extend(peers[: 4 - len(group)])
        selected = [i for i, k in enumerate(answer) if k in group]
        partial = scheduling.Instance(len(group), tuple(case.jobs[i] for i in selected))
        local = tuple(group.index(answer[i]) for i in selected)
        # Both probes start from the best verified incumbent so far.
        best = _subset_fit(partial, local)
        best = _subset_fit(partial, best, step)
        for i, k in zip(selected, best, strict=True):
            answer[i] = group[k]
        for k, v in zip(group, _loads(partial, best), strict=True):
            load[k] = v
    return tuple(answer)


def _trade_index(p, partners, assignment, loads, peak):
    """For a sent load x and returned load y the pair gain is

    min(x-y, y+gap-x), where gap separates the two machines.
    At 2*y+gap <= 2*x only the largest y+gap matters. On the other
    side only the smallest y matters. Prefer the earlier job on ties.
    """
    pivots = []
    for j in partners:
        y = p[j]
        room = peak - loads[assignment[j]]
        if room > 1:
            pivots.append((2 * y + room, y + room, y, j))
    pivots.sort()
    if not pivots:
        return None
    marks = []
    before = []
    after = []
    best = None
    for point, space, _, j in pivots:
        marks.append(point)
        if best is None or (space, -j) > best:
            best = (space, -j)
        before.append(best)
    best = None
    for _, _, returned, j in reversed(pivots):
        if best is None or (-returned, -j) > best:
            best = (-returned, -j)
        after.append(best)
    after.reverse()
    return marks, before, after


def _trade(p, assignment, loads, src, jobs, others, edit):
    peak = loads[src]
    best = 0
    move = None
    if edit == "move":
        dst = min(range(len(loads)), key=loads.__getitem__)
        gap = peak - loads[dst]
        for i in jobs:
            x = p[i]
            if best < x < gap - best:
                best = min(x, gap - x)
                move = (i,), dst, None, x
        return move
    pair = edit == "two_for_one"
    if not others or (pair and len(jobs) < 2):
        return None
    blocks = combinations(jobs, 2) if pair else ((i,) for i in jobs)
    # For short scans, build no extra index. Skip a return job if its
    # destination cannot lower both final loads below the current target.
    if (len(jobs) * (len(jobs) - 1) // 2 if pair else len(jobs)) <= 15 or len(others) < 8:
        options = [(j, p[j], peak - loads[assignment[j]]) for j in others]
        for block in blocks:
            x = p[block[0]] + (p[block[1]] if pair else 0)
            for j, y, gap in options:
                t = x - y
                if best < t < gap - best:
                    best = min(t, gap - t)
                    move = block, assignment[j], j, t
        return move
    index = _trade_index(p, others, assignment, loads, peak)
    if index is None:
        return None
    marks, before, after = index
    for block in blocks:
        x = p[block[0]] + (p[block[1]] if pair else 0)
        if x <= best or before[-1][0] <= x + best:
            continue
        k = bisect_right(marks, 2 * x)
        local, neg = 0, 0
        if k:
            top, neg = before[k - 1]
            local = top - x
        if k < len(marks):
            low, idx = after[k]
            if low + x > local or (low + x == local and idx > neg):
                local, neg = low + x, idx
        if local > best:
            j = -neg
            best = local
            move = block, assignment[j], j, x - p[j]
    return move


def _balance(case: scheduling.Instance, current: Answer, edit: str, step: int) -> Answer:
    p = case.jobs
    answer = list(current)
    load = _loads(case, current)
    peak = max(load)
    if peak == case.lower_bound:
        return current
    if edit == "rebalance":
        return _rebalance(case, current, step)
    # Tied critical machines may all need work before the makespan falls.
    for src in [k for k, x in enumerate(load) if x == peak]:
        jobs = [i for i, m in enumerate(answer) if m == src]
        rest = [i for i, m in enumerate(answer) if m != src]
        if not rest and case.machines == 1:
            break
        if edit == "redistribute":
            # Use differencing to repack a bottleneck and up to two peers.
            low = sorted((k for k in range(case.machines) if k != src), key=load.__getitem__)
            group = [src, low[0]]
            if len(low) > 1:
                group.append(low[1 + (step - 1) % (len(low) - 1)])
            selected = jobs + [j for j in rest if answer[j] in group]
            trial = [0] * len(group)
            choices = []
            partial = scheduling.Instance(len(group), tuple(p[i] for i in selected))
            for i, k in zip(selected, _difference(partial), strict=True):
                trial[k] += p[i]
                choices.append((i, group[k]))
            if sorted(trial, reverse=True) < sorted((load[k] for k in group), reverse=True):
                for i, k in choices:
                    answer[i] = k
                for k, t in zip(group, trial, strict=True):
                    load[k] = t
            continue
        move = _trade(p, answer, load, src, jobs, rest, edit)
        if move:
            block, dst, j, delta = move
            for i in block:
                answer[i] = dst
            if j is not None:
                answer[j] = src
            load[src] -= delta
            load[dst] += delta
    return tuple(answer)


def _repack(case: knapsack.Bag, current: Answer, edit: str, step: int) -> Answer:
    items = case.items
    best = knapsack.value(case, current)
    room = case.capacity - sum(items[i][0] for i in current)
    chosen = set(current)
    order = knapsack.by_density(case)
    missing = [i for i in order if i not in chosen]
    answer = current
    if not missing:
        return answer
    if edit == "force":
        # Probe a rotating block of forced starts. No rejected proposal is retained.
        for k in range(min(4, len(missing))):
            seed = missing[(4 * (step - 1) + k) % len(missing)]
            total, choice = knapsack._fill(case, order, seed)
            if total > best:
                best, answer = total, choice
        return answer
    if edit == "refill":
        # Keep all but one item. Rebuild the residual bag by descending value.
        ranked = sorted(missing, key=lambda i: -items[i][1])
        start = best
        for drop in (None, *current):
            w, v = (0, 0) if drop is None else items[drop]
            free, total = room + w, start - v
            taken = []
            for i in ranked:
                if items[i][0] <= free:
                    taken.append(i)
                    free -= items[i][0]
                    total += items[i][1]
            if total > best:
                best = total
                answer = tuple(i for i in current if i != drop) + tuple(taken)
        return answer
    return _exchange_pair(items, current, missing, room, edit == "pair_in")


def _best_pair(order, costs, prefix, capacity, index):
    """Best singleton or pair, with ties by weight then density-ordered item IDs."""
    best, weight, item, _ = prefix[index]
    bundle = (item,)
    for hi in range(1, index + 1):
        w, v, i, pos = order[hi]
        room = capacity - w
        if room < costs[0]:
            break
        # Take i as the higher position in the weight sort. Only a lighter
        # (or earlier equal-weight) item may be its partner. The prefix lookup
        # therefore cannot reuse the same item.
        idx = bisect_right(costs, room, 0, hi) - 1
        other, extra, j, rank = prefix[idx]
        total = v + other
        if total < best or (total == best and w + extra > weight):
            continue
        pair = (i, j) if pos < rank else (j, i)
        if total > best or (w + extra, pair) < (weight, bundle):
            best, weight, bundle = total, w + extra, pair
    return best, bundle


def _exchange_pair(items, current, missing, room, insert):
    """Search one-for-two or two-for-one without sorting a quadratic list of pairs."""
    # Store a best affordable singleton at every weight. For equal values,
    # prefer less weight then the smaller item ID. Equal items have the
    # same density and appear in ID order, so these ties also work in pairs.
    order = sorted((items[i][0], items[i][1], i, k) for k, i in enumerate(missing))
    prefix = []
    weights = []
    for w, v, i, k in order:
        if not prefix or v > prefix[-1][0]:
            prefix.append((v, w, i, k))
        else:
            prefix.append(prefix[-1])
        weights.append(w)
    best = 0
    maximum = prefix[-1][0]
    for drop in (None, *current):
        w, v = (0, 0) if drop is None else items[drop]
        free = room + w
        idx = bisect_right(weights, free) - 1
        if idx < 0:
            continue
        top, _, j, _ = prefix[idx]
        if (2 * top if insert else top) <= best + v:
            continue
        if insert:
            total, choice = _best_pair(order, weights, prefix, free, idx)
        else:
            total, choice = top, (j,)
        if total - v > best:
            best = total - v
            remove = () if drop is None else (drop,)
            add = choice
    if not insert:
        # Preserve the incumbent order for ties. No pair losing at least
        # maximum-best can improve the strict incumbent.
        eligible = [(*items[i], i) for i in current if items[i][1] < maximum - best]
        for row, (w1, p1, i) in enumerate(eligible):
            for w2, p2, j in eligible[row + 1 :]:
                loss = p1 + p2
                if loss >= maximum - best:
                    continue
                idx = bisect_right(weights, room + w1 + w2) - 1
                if idx >= 0 and prefix[idx][0] - loss > best:
                    top, _, item, _ = prefix[idx]
                    best = top - loss
                    remove, add = (i, j), (item,)
    if not best:
        return current
    return tuple(i for i in current if i not in remove) + add


def improve(case: Case, incumbent: Answer, edit: str, step: int, *, effort=None) -> Answer:
    # Validate using the same domain validators as edits(), without
    # recomputing the recommendation order after a choice has been made.
    if type(step) is not int or step < 1:
        raise ValueError("step must be a positive integer")
    if isinstance(case, scheduling.Instance):
        if edit == "three_machines":
            return repack.improve(case, incumbent, effort)
        if edit == "group_swap":
            return structured.group_swap(case, incumbent, effort)
        if edit == "equal_load":
            return structured.equal_load(case, incumbent, effort)
        if edit in ("move", "swap", "two_for_one", "redistribute", "rebalance"):
            scheduling.makespan(case, incumbent)
            return _balance(case, incumbent, edit, step)
    elif isinstance(case, knapsack.Bag):
        if edit == "balanced_exchange":
            return cardinality.exchange(case, incumbent, effort)
        if edit == "wide_exchange":
            return packing.exchange(case, incumbent, effort)
        if edit == "item_count":
            return structured.item_count(case, incumbent, effort)
        if edit == "exchange":
            return knapsack.exchange(case, incumbent)
        if edit in ("force", "refill", "pair_in", "pair_out"):
            return _repack(case, incumbent, edit, step)
    else:
        raise TypeError("expected a scheduling.Instance or knapsack.Bag")
    raise ValueError(f"unknown edit {edit!r}")
