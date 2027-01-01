"""Exchange equal numbers of items after the usual packing window.

For near-linear values the residual task is often to place k items under
a capacity constraint. The two searches below also bound all other counts.
A work limit never doubles as a proof of optimality.
"""

from bisect import bisect_right
from math import gcd

from . import knapsack, packing

MAX_DISTANCE = 16_384
MAX_STATES = 1536  # per side
PRICE_STEPS = 10


def suitable(case):
    """Only inspect the input. Search and bounds are charged to the trial."""
    if not 20 <= len(case.items) <= 128:
        return False
    offsets = [v - w for w, v in case.items]
    small, large = min(offsets), max(offsets)
    if small == large:
        weights = [w for w, _ in case.items]
        return small != 0 and (
            max(weights) <= MAX_DISTANCE or max(weights) // gcd(*weights) <= MAX_DISTANCE
        )
    return 0 < 4 * (large - small) <= small


def _balance(left, right, room, floor, reverse):
    """Bits at position t represent total displacement t for a given count.

    Drop first (ascending net count), then add (descending net count). The
    update order prevents reusing an item. Only the zero net count can win.
    Each stored predecessor is the first way to reach the new bits.
    """
    depth = used = 0
    for (dw, _), (aw, _) in zip(left, right, strict=False):
        used += dw + aw
        if used > room:
            break
        depth += 1
    rows = [1] + [0] * depth
    mask = (1 << (room + 1)) - 1
    history = []
    work = 0
    for moves, step in ((left, 1), (right, -1)):
        for j, (cost, item) in enumerate(moves):
            # The additions left, including this one, must suffice to
            # get back to zero. At most depth * (n - depth + 1) updates.
            indices = (
                range(min(j + 1, depth), 0, -1)
                if step == 1
                else range(min(depth, len(moves) - j))
            )
            for dest in indices:
                old = rows[dest]
                work += 1
                extra = (rows[dest - step] << cost) & mask
                if extra & ~old:
                    history.append((dest, step, old, cost, item))
                    rows[dest] = old | extra
    bits = rows[0] >> floor
    if not bits:
        return None, work
    pos = floor + ((bits & -bits).bit_length() - 1 if reverse else bits.bit_length() - 1)
    pick = balance = 0
    for dest, step, old, cost, item in reversed(history):
        if dest == balance and not (old >> pos & 1):
            pos -= cost
            balance -= step
            pick |= 1 << item
    if pos or balance:
        raise ArithmeticError("Invalid balanced exchange")
    return pick, work


def _toggle(base, changes, n):
    mask = sum(1 << i for i in base) ^ changes
    return tuple(i for i in range(n) if mask >> i & 1)


def _constant(case, initial, current, offset, stats):
    """Value = weight + offset. Optimize weight exactly for the selected count."""
    items, cap = case.items, case.capacity
    reverse = offset < 0
    order = sorted(range(len(items)), key=lambda i: items[i][0], reverse=reverse)
    total = count = 0
    for i in order:
        w = items[i][0]
        if not reverse and total + w > cap:
            break
        total += w
        count += 1
        if reverse and total >= cap:
            break
    base = order[:count]
    best, answer = current, initial
    # With a negative offset, k is the first count whose heaviest items
    # reach capacity. The best smaller set is the heaviest k-1 items.
    # With a positive offset, k is the largest feasible count.
    if reverse:
        smaller = total - items[base[-1]][0] + (count - 1) * offset
        if smaller > best:
            best, answer = smaller, tuple(base[:-1])
        other = max(smaller, cap + (count + 1) * offset if count < len(items) else 0)
    else:
        other = cap + (count - 1) * offset
    start = total + count * offset
    if total <= cap and start > best:
        best, answer = start, tuple(base)
    if cap + count * offset <= best:
        stats.optimum = best
        return answer

    pivot = items[base[-1]][0]
    unit = gcd(*(w - pivot for w, _ in items)) or 1
    room = (start - best - 1 if reverse else cap - total) // unit
    floor = max(0, (total - cap + unit - 1) // unit)
    if room > MAX_DISTANCE:
        return answer
    left = [(abs(items[i][0] - pivot) // unit, i) for i in reversed(base)]
    right = [(abs(items[i][0] - pivot) // unit, i) for i in order[count:]]
    left = [pair for pair in left if pair[0] <= room]
    right = [pair for pair in right if pair[0] <= room]
    stats.variables = len(left) + len(right)
    change, stats.subsets = _balance(left, right, room, floor, reverse)
    if change is not None:
        candidate = _toggle(base, change, len(items))
        score = knapsack.value(case, candidate)
        if score > best:
            best, answer = score, candidate
    if other <= best:
        stats.optimum = best
    return answer


def _extend(previous, moves, slack, limit):
    """Nondecreasing loss permits pruning entire suffixes of each row."""
    out = []
    for penalty, weight, value, mask, index in previous:
        room = slack - penalty
        for j in range(index + 1, len(moves)):
            loss, dw, dv, bit = moves[j]
            if loss > room:
                break
            out.append((penalty + loss, weight + dw, value + dv, mask | bit, j))
            if len(out) == limit:
                return out
    return out


def _match(drops, adds, room, start, best):
    weights, gains = [], []
    changes = 0
    for w, v, selection in sorted((w, v, pick) for _, w, v, pick, _ in adds):
        if not gains or v > gains[-1][0]:
            gains.append((v, selection))
            weights.append(w)
    for _, w, v, pick, _ in drops:
        pos = bisect_right(weights, room - w) - 1
        if pos >= 0 and start + v + gains[pos][0] > best:
            best = start + v + gains[pos][0]
            changes = pick | gains[pos][1]
    return best, changes


def _search(left, right, slack, scale, room, start, best, stats):
    """Keep both sides at equal cardinality and tighten after every match."""
    drops = adds = [(0, 0, 0, 0, -1)]
    change = n = m = least_drop = least_add = 0
    complete = True
    for a, b in zip(left, right, strict=False):
        least_drop += a[0]
        least_add += b[0]
        if least_drop + least_add > slack:
            break
        drops = _extend(drops, left, slack - least_add, MAX_STATES - n)
        adds = _extend(adds, right, slack - least_drop, MAX_STATES - m)
        n += len(drops)
        m += len(adds)
        score, pick = _match(drops, adds, room, start, best)
        if score > best:
            slack -= scale * (score - best)
            best, change = score, pick
        # Even a truncated row is sufficient if no solution of this
        # cardinality or larger can beat the newly tightened bound.
        if least_drop + least_add > slack:
            break
        if max(n, m) >= MAX_STATES:
            complete = False
            break
    stats.subsets = n + m
    return best, change, complete


def _priced(case, initial, current, stats):
    """Search a fixed cardinality using an integer supporting price p/q.

    Select the k highest scores q*v - p*w. For any other k items the
    score loss is exactly the sum of the dropped scores minus the added
    scores. Splitting that loss at the kth score makes each term nonnegative.
    """
    items, cap = case.items, case.capacity
    light = sorted(range(len(items)), key=lambda i: items[i][0])
    k = total = 0
    for i in light:
        if total + items[i][0] > cap:
            break
        total += items[i][0]
        k += 1
    # All offsets are positive. This covers every count smaller than k.
    other = cap + sum(sorted((v - w for w, v in items), reverse=True)[: k - 1])

    def sums(ids):
        return sum(items[i][0] for i in ids), sum(items[i][1] for i in ids)

    high = sorted(light, key=lambda i: items[i][1], reverse=True)[:k]
    wh, vh = sums(high)
    if wh <= cap:
        stats.optimum = vh
        return tuple(high) if vh > current else initial
    wl, vl = sums(light[:k])
    best, answer = current, initial
    if vl > best:
        best, answer = vl, tuple(light[:k])
    for _ in range(PRICE_STEPS):
        p, q = vh - vl, wh - wl
        if p < 0 or q <= 0:
            raise ArithmeticError("Invalid supporting price")
        scores = [q * v - p * w for w, v in items]
        ranked = sorted(light, key=scores.__getitem__, reverse=True)
        base = ranked[:k]
        wc, vc = sums(base)
        if wc <= cap and vc > best:
            best, answer = vc, tuple(base)
        bound = q * vc + p * (cap - wc)
        slack = bound - q * (best + 1)
        if slack < 0:
            if other <= best:
                stats.optimum = best
            return answer
        if bound <= q * vl + p * (cap - wl):
            break
        if wc <= cap:
            wl, vl = wc, vc
        else:
            wh, vh = wc, vc
    pivot = scores[base[-1]]
    left = [
        (scores[i] - pivot, -items[i][0], -items[i][1], 1 << i)
        for i in reversed(base)
        if scores[i] - pivot <= slack
    ]
    right = [
        (pivot - scores[i], items[i][0], items[i][1], 1 << i)
        for i in ranked[k:]
        if pivot - scores[i] <= slack
    ]
    stats.variables = len(left) + len(right)
    best, change, done = _search(left, right, slack, q, cap - wc, vc, best, stats)
    if change:
        answer = _toggle(base, change, len(items))
    if done and other <= best:
        stats.optimum = best
    return answer


def exchange(case, incumbent, stats=None):
    current = knapsack.value(case, incumbent)
    stats = packing.Effort() if stats is None else stats
    stats.method = "balanced"
    stats.variables, stats.subsets, stats.optimum, stats.exhausted = 0, 0, None, False
    if len(case.items) > 128:
        return incumbent
    if sum(w for w, _ in case.items) <= case.capacity:
        stats.method = "all"
        stats.optimum = sum(v for _, v in case.items)
        return tuple(range(len(case.items)))
    offsets = [v - w for w, v in case.items]
    if min(offsets) == max(offsets):
        stats.method = "count_bits"
        return _constant(case, incumbent, current, offsets[0], stats)
    if min(offsets) <= 0:
        return incumbent
    stats.method = "priced_pairs"
    return _priced(case, incumbent, current, stats)
