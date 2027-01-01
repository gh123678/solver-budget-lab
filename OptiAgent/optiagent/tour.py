"""Symmetric traveling salesman. Tours start at 0 and omit the final return."""

from dataclasses import dataclass
from functools import cached_property
from heapq import heapify, heappop
from itertools import pairwise
from math import isqrt
from operator import itemgetter
from random import Random

from . import bridges

Route = tuple[int, ...]


@dataclass(frozen=True)
class Tour:
    distances: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        d = self.distances
        if type(d) is not tuple or not 3 <= len(d) <= 128:
            raise ValueError("expected a tuple of 3 to 128 distance rows")
        if any(type(row) is not tuple or len(row) != len(d) for row in d):
            raise ValueError("distance matrix must be square with tuple rows")
        for i, row in enumerate(d):
            for j, cost in enumerate(row):
                if type(cost) is not int or (cost != 0 if i == j else cost <= 0):
                    raise ValueError("expected positive integer distances and a zero diagonal")
                if j < i and cost != d[j][i]:
                    raise ValueError("distances must be symmetric")

    @cached_property
    def _near(self):
        d = self.distances
        n = len(d)
        cities = range(n)
        if n >= 44:
            # A sampled radius only selects rows for sorting. If ten
            # neighbors fit, every excluded city is strictly farther.
            # Handle dense ties cheaply with the ordinary full sort.
            rows = [sorted(row) for row in d[:: n // 8]]
            rank = 18 if n >= 88 else 16
            cutoff = sorted(row[rank] for row in rows)[len(rows) // 2]
            if 2 * sum(row[n // 2] <= cutoff for row in rows) < len(rows):
                return _near_prefix(d, cutoff)
        return tuple(tuple(sorted(cities, key=row.__getitem__)[1:11]) for row in d)

    @cached_property
    def _violations(self):
        # One local triangle per city. Allow 5% slack for rounded distances.
        d = self.distances
        return sum(
            20 * d[links[0]][links[1]] > 21 * (d[i][links[0]] + d[i][links[1]])
            for i, links in enumerate(self._near)
        )

    @cached_property
    def outgoing_bound(self) -> int:
        """One outgoing edge per city. No sort or spanning tree on a rushed pass."""
        return sum(min(row[:i] + row[i + 1 :]) for i, row in enumerate(self.distances))

    @cached_property
    def _neighbors(self):
        # Reuse a constructed neighbor list. A bound alone needs only two costs.
        if "_near" in vars(self):
            return tuple(
                (row[ids[0]], row[ids[1]])
                for row, ids in zip(self.distances, self._near, strict=True)
            )
        if len(self.distances) < 36:
            return tuple(tuple(sorted(row)[1:3]) for row in self.distances)
        pairs = []
        for i, row in enumerate(self.distances):
            edges = list(row)
            edges.pop(i)
            first = min(edges)
            edges.remove(first)
            pairs.append((first, min(edges)))
        return tuple(pairs)

    @cached_property
    def _half_cost(self):
        return tuple(pair[0] // 2 for pair in self._neighbors)

    @cached_property
    def _twice_bound(self) -> int:
        """Keep half units until after computing the scale-independent features."""
        d = self.distances
        # Each city has degree two and every tour edge is counted twice.
        pairs = [a + b for a, b in self._neighbors]
        # Deleting the depot and its two edges leaves a spanning path.
        tree = _indexed_tree(d, self._near) if "_near" in vars(self) else _dense_tree(d)
        return max(sum(pairs), 2 * (tree + pairs[0]))

    @property
    def lower_bound(self) -> int:
        """Combine a degree bound and the minimum 1-tree rooted at the depot."""
        return (self._twice_bound + 1) // 2


def _near_prefix(d, cutoff):
    """Exact ten-neighbor index using one scan of the upper triangle."""
    n = len(d)
    candidates = [[] for _ in d]
    rows = []
    for i, row in enumerate(d):
        current = candidates[i]
        # Smaller indices have already been appended in increasing order.
        # Appending larger ones in order keeps the full sort's tie break.
        for j in range(i + 1, n):
            if row[j] <= cutoff:
                current.append(j)
                candidates[j].append(i)
        if len(current) >= 10:
            current.sort(key=row.__getitem__)
            rows.append(tuple(current[:10]))
        else:
            rows.append(tuple(sorted(range(n), key=row.__getitem__)[1:11]))
    return tuple(rows)


def _indexed_tree(d, near):
    """Weight of an exact MST on 1..n-1, reusing sorted neighbor prefixes.

    Each step joins one component to a cheapest outgoing edge. City zero
    is outside this graph. A full neighbor list is never assumed.
    """
    n = len(d)
    groups = [[v] for v in range(n)]
    active = []
    total = 0
    # A singleton can always use its first neighbor other than the depot.
    # After this pass, active contains just the nonsingleton components.
    for v in range(1, n):
        if len(groups[v]) > 1:
            continue
        ids = near[v]
        j = ids[0] or ids[1]
        dest = groups[j]
        if len(dest) == 1:
            active.append(dest)
        dest.append(v)
        groups[v] = dest
        total += d[v][j]
    while len(active) > 1:
        part = min(active, key=len)
        active.remove(part)
        best = None
        outside = None
        for v in part:
            row = d[v]
            for j in near[v]:
                if j and groups[j] is not part:
                    if best is None or row[j] < best:
                        best, dest = row[j], groups[j]
                    break
            else:
                # All the listed neighbors were internal or the depot.
                # The last listed cost is a lower bound for the unseen ones.
                if best is None or row[near[v][-1]] < best:
                    if outside is None:
                        outside = [j for j in range(1, n) if groups[j] is not part]
                    j = min(outside, key=row.__getitem__)
                    if best is None or row[j] < best:
                        best, dest = row[j], groups[j]
        total += best
        for v in part:
            groups[v] = dest
        dest.extend(part)
    return total


def _dense_tree(d):
    """Prim's algorithm on the non-depot cities, with parallel compact lists."""
    cities = list(range(2, len(d)))
    costs = list(d[1][2:])
    total = 0
    while cities:
        best = min(costs)
        i = costs.index(best)
        total += best
        row = d[cities.pop(i)]
        costs.pop(i)
        for pos, j in enumerate(cities):
            if row[j] < costs[pos]:
                costs[pos] = row[j]
    return total


def length(case: Tour, solution: Route) -> int:
    """Verify every city exactly once and charge the implicit return edge."""
    n = len(case.distances)
    if type(solution) is not tuple or len(solution) != n or solution[0] != 0:
        raise ValueError("expected a tuple starting at 0 with one entry per city")
    seen = [False] * n
    d = case.distances
    previous = total = 0
    for city in solution:
        if type(city) is not int or city < 0 or city >= n:
            raise ValueError("invalid city index")
        if seen[city]:
            raise ValueError("a city was visited more than once")
        seen[city] = True
        total += d[previous][city]
        previous = city
    return total + d[previous][0]


def optimum(case: Tour) -> int:
    """Held-Karp reference for small offline benchmarks only."""
    d = case.distances
    n = len(d)
    if n > 14:
        raise ValueError("exact tour scoring supports at most 14 cities")
    # Bit zero denotes city 1. A state records the cheapest path from the depot
    # through exactly the given subset, ending at the indicated city.
    dp = {}
    for mask in range(1, 1 << (n - 1)):
        cities = [i for i in range(1, n) if mask & (1 << (i - 1))]
        for i in cities:
            rest = mask ^ (1 << (i - 1))
            if not rest:
                dp[mask, i] = d[0][i]
            else:
                dp[mask, i] = min(dp[rest, j] + d[j][i] for j in cities if j != i)
    full = (1 << (n - 1)) - 1
    return min(dp[full, i] + d[i][0] for i in range(1, n))


def generate(seed: int, shift: bool = False) -> Tour:
    """Sample uniform locations, or larger clustered networks with costly links."""
    rng = Random(f"tour:{seed}:{int(shift)}")
    n = rng.randint(10, 12) if shift else rng.randint(6, 10)
    points = [divmod(v, 100) for v in rng.sample(range(10_000), n)]
    if shift:
        points = [(x // 4 + (i % 2) * 80, y // 3) for i, (x, y) in enumerate(points)]
    d = [[0] * n for _ in range(n)]
    for i, (x, y) in enumerate(points):
        for j in range(i):
            u, v = points[j]
            cost = max(1, isqrt((x - u) ** 2 + (y - v) ** 2))
            if shift and rng.randrange(5) == 0:
                cost += rng.randint(15, 55)
            d[i][j] = d[j][i] = cost
    return Tour(tuple(tuple(row) for row in d))


def feature_names(case: Tour) -> tuple[str, ...]:
    return (
        "size",
        "mean_distance",
        "nearest_mean",
        "nearest_spread",
        "second_neighbor_gap",
        "depot_mean",
        "tree_degree_bound",
    )


def features(case: Tour) -> tuple[float, ...]:
    """Dimensionless descriptors available before constructing a tour."""
    d = case.distances
    n = len(d)
    far = max(map(max, d))
    neighbors = case._neighbors
    near = [a for a, _ in neighbors]
    return (
        n / (n + 8),
        sum(map(sum, d)) / (n * (n - 1) * far),
        sum(near) / (n * far),
        (max(near) - min(near)) / far,
        sum(b - a for a, b in neighbors) / (n * far),
        sum(d[0]) / ((n - 1) * far),
        case._twice_bound / (2 * n * far),
    )


def methods(case: Tour) -> tuple[str, ...]:
    return ("nearest", "farthest_insert", "cheapest_insert", "savings")


def _stressed_edges(case: Tour, cycle, positions):
    """Visit original high-excess edges, updating their orientation after reversals."""
    d, costs = case.distances, case._neighbors
    order = [(2 * d[v][w] - costs[v][1] - costs[w][1], v, w) for v, w in pairwise(cycle)]
    order.sort(reverse=True)
    for _, v, w in order:
        if cycle[positions[v] + 1] == w:
            yield positions[v]
        elif cycle[positions[w] + 1] == v:
            yield positions[w]


def _nearby(case: Tour, route: Route, limit: int, *, ranked: bool = False) -> tuple[Route, int]:
    """Inspect both directions of each edge with a short nearest-neighbor list.

    For an improving reversal the two new links together are cheaper than
    the two removed links. At least one link must beat its corresponding
    old cost. The neighbor cutoff and two passes make this a heuristic.
    """
    if limit <= 0:
        return route, 0
    d, near = case.distances, case._near
    n = len(route)
    cycle = [*route, 0]
    positions = [0] * n
    for i, v in enumerate(route):
        positions[v] = i
    used = 0
    for _ in range(2):
        old = used
        indices = _stressed_edges(case, cycle, positions) if ranked else range(n)
        for i in indices:
            a, b = cycle[i], cycle[i + 1]
            da, db = d[a], d[b]
            cost = da[b]
            best = 0
            for c in near[a]:
                if da[c] >= cost:
                    break
                j = positions[c]
                other = cycle[j + 1]
                value = cost - da[c] + d[c][other] - db[other]
                if value > best:
                    best, where = value, j
            for other in near[b]:
                if db[other] >= cost:
                    break
                j = positions[other] - 1 if other else n - 1
                c = cycle[j]
                value = cost - db[other] + d[c][other] - da[c]
                if value > best:
                    best, where = value, j
            if best:
                lo, hi = min(i, where) + 1, max(i, where) + 1
                cycle[lo:hi] = cycle[lo:hi][::-1]
                for j in range(lo, hi):
                    positions[cycle[j]] = j
                used += 1
                if used == limit:
                    return tuple(cycle[:-1]), used
        if old == used:
            break
    return (tuple(cycle[:-1]) if used else route), used


def _link_credits(case: Tour):
    """Estimate the connection cost of each endpoint without a trial solve."""
    d = case.distances
    n = len(d)
    near = case._near
    if case._violations * 8 > n:
        return [sum(d[i][j] for j in neighbors[:5]) // 5 for i, neighbors in enumerate(near)]
    return [sum(row) // n for row in d]


def _savings(case: Tour) -> Route:
    """Join path endpoints in order of estimated savings, forbidding early cycles."""
    d = case.distances
    compact = len(d) <= 18
    paths = [[v] for v in range(len(d))]
    credit = d[0] if compact else _link_credits(case)
    pairs = [
        (d[i][j] - credit[i] - credit[j], i, j)
        for i in range(int(compact), len(d))
        for j in range(i + 1, len(d))
    ]
    path = _join(paths, pairs, len(d) - int(compact))
    if path is None:
        raise RuntimeError("failed to join a complete graph")
    return (0, *path) if compact else _anchor(path)


def _join(paths, pairs, size: int) -> Route | None:
    """Merge path fragments, leaving unresolved endpoints in paths."""
    # Stable sorting preserves the generation order for equal gains.
    pairs.sort(key=itemgetter(0))
    for _, i, j in pairs:
        # Endpoints share a path object. A closed position has no path.
        left = paths[i]
        if left is None:
            continue
        right = paths[j]
        if right is None or left is right:
            continue
        paths[i] = paths[j] = None
        if left[-1] != i:
            left.reverse()
        if right[0] != j:
            right.reverse()
        combined = left + right
        if len(combined) == size:
            return tuple(combined)
        paths[combined[0]] = paths[combined[-1]] = combined
    return None


def _path_prices(case: Tour) -> list[int]:
    """Rank path endpoints. These prices are heuristic and never used as bounds."""
    d, near = case.distances, case._near
    if case._violations * 8 <= len(d):
        return _link_credits(case)
    # Every completed tour pays the price at a city exactly twice.
    # With the other prices fixed, a value between the second and
    # third smallest adjusted costs favours two incident links. Use
    # just ten neighbors for two simultaneous integer price updates.
    prices = [(d[i][ids[1]] + d[i][ids[2]]) // 4 for i, ids in enumerate(near)]
    for _ in range(2):
        updated = []
        for row, ids in zip(d, near, strict=True):
            ordered = [row[j] - prices[j] for j in ids]
            ordered.sort()
            updated.append((ordered[1] + ordered[2]) // 2)
        prices = updated
    return prices


def _priced_path(case: Tour, prices: list[int]) -> Route:
    """Match a full stable savings sort while dropping edges that can no longer fit."""
    d = case.distances
    n = len(d)
    paths = [[i] for i in range(n)]
    # Take a cheap prefix of the global ordering. Changing this threshold
    # can only change work. It includes every edge tied at the cutoff.
    hints = sorted(d[i][ids[1]] - 2 * prices[i] for i, ids in enumerate(case._near))
    cutoff = hints[3 * n // 4]
    pairs = []
    for i, row in enumerate(d):
        threshold = cutoff + prices[i]
        for j in range(i + 1, n):
            value = row[j] - prices[j]
            if value <= threshold:
                pairs.append((value - prices[i], i, j))
    path = _join(paths, pairs, n)
    if path is None:
        # Internal vertices can never be endpoints again. Already processed
        # edges between two live endpoints are on the same path forever.
        nodes = [v for v, fragment in enumerate(paths) if fragment is not None]
        pairs = [
            (d[i][j] - prices[i] - prices[j], i, j)
            for p, i in enumerate(nodes)
            for j in nodes[p + 1 :]
        ]
        path = _join(paths, pairs, n)
    if path is None:
        raise RuntimeError("failed to join a complete graph")
    return _anchor(path)


def _cheapest_insert(d) -> Route:
    """Reuse insertion costs on all gaps except the one just split."""
    route = [0]
    remaining = list(range(1, len(d)))
    taken = [False] * len(d)

    def gap(u, w):
        entries = [(d[u][v] + d[v][w] - d[u][w], v) for v in remaining]
        heapify(entries)
        return entries

    gaps = [gap(0, 0)]
    while remaining:
        best = None
        # Scanning in route order resolves equal (cost, city) ties by the
        # earliest current gap, even after previous insertions shifted it.
        for k, entries in enumerate(gaps):
            while taken[entries[0][1]]:
                heappop(entries)
            if best is None or entries[0] < best:
                best, pos = entries[0], k
        city = best[1]
        taken[city] = True
        remaining.remove(city)
        if remaining:
            u, w = route[pos], route[(pos + 1) % len(route)]
            gaps[pos : pos + 1] = [gap(u, city), gap(city, w)]
        route.insert(pos + 1, city)
    return tuple(route)


@dataclass(frozen=True, eq=False)
class CheckedBridge:
    """A paid bridge search found no improvement on this exact cycle."""

    case: Tour
    route: Route
    table: tuple | None


@dataclass
class Progress:
    """Changes already completed inside one route operation."""

    links: int = 0
    simple: int = 0
    crossings: int = 0
    checked: int = 0
    bridge_stalled: bool = False
    polished: bool = False
    misses: int = 0
    previous: CheckedBridge | None = None
    table: tuple | None = None


def _start_path(
    case: Tour, progress: Progress | None, *, cross: bool = False, spread: bool = False
) -> Route:
    """Spend at most nine changes on one path, beginning with the stressed links."""
    n = len(case.distances)
    if n <= 18:
        # A recipe exported from a large instance can be replayed on a
        # smaller one. Use the compact constructor for this input size.
        return _polish(case.distances, _savings(case))
    route = _farthest(case.distances) if spread else _priced_path(case, _path_prices(case))
    rounds = min(6, n // 14)
    width = 10 if n >= 56 else 8
    step = 1
    links = 0
    table = None
    for _ in range(rounds):
        if table is None:
            table = _cut_table(case, route)
        # On the same route an unsuccessful first pivot has already been
        # exhausted at this width. Only the rotating pivots are new.
        changed = _three_link_repair(
            case, route, step, width=width, table=table, skip_first=step > 1
        )
        if changed is route:
            step += 1
        else:
            step = 1
            table = None
            route = changed
            links += 1
    cuts = 0
    if cross:
        route, cuts = bridges.exchange(case, route)
    remaining = 9 - links - int(bool(cuts))
    # A failed bridge pass has already ruled out every improving reversal.
    settled = cross and cuts == 0
    used = 0
    if not settled:
        route, used = _nearby(case, route, remaining, ranked=True)
    if progress is not None:
        progress.links = links
        progress.simple = used + int(cuts == 2)
        progress.crossings = int(cuts == 4)
    out = _polish(
        case.distances, route, move_limit=remaining - used, progress=progress, settled=settled
    )
    if progress is not None and cross:
        # Each unsuccessful pass covers the first pivot and five more.
        # A successful change resets step, even if the next scan fails.
        progress.misses = step - 1
        progress.polished = bool(used) or out is not route
        progress.bridge_stalled = settled and out is route
        progress.checked = progress.misses if progress.bridge_stalled else 0
        if progress.bridge_stalled:
            progress.table = table
    return out


def _fast_join(d) -> Route:
    """A time-limited path built from short edges, without a full neighbor index.

    Sample a few rows for a distance scale. Rank only the selected edges
    using an estimate of the cost of connecting each endpoint. Any remaining
    fragments can always be joined on the complete graph of live endpoints.
    """
    n = len(d)
    if n <= 18:
        return _edge_polish(d, _nearest(d), 8)
    sample = sorted(sorted(row)[8] for row in d[:: max(1, n // 8)])
    cutoff = sample[len(sample) // 2]
    edges = [
        (row[j], i, j) for i, row in enumerate(d) for j in range(i + 1, n) if row[j] <= cutoff
    ]
    if len(edges) > 10 * n or len(edges) < n:
        # Ties or an unrepresentative sample. Use the inexpensive walk.
        return _edge_polish(d, _nearest(d), 8)
    costs = [[] for _ in d]
    for w, i, j in edges:
        costs[i].append(w)
        costs[j].append(w)
    for row in costs:
        row.sort()
    credit = [(row[1] + row[2] + row[3]) // 3 if len(row) >= 4 else cutoff for row in costs]
    paths = [[v] for v in range(n)]
    pairs = [(w - credit[i] - credit[j], i, j) for w, i, j in edges]
    path = _join(paths, pairs, n)
    if path is None:
        nodes = [v for v, fragment in enumerate(paths) if fragment is not None]
        pairs = [
            (d[i][j] - credit[i] - credit[j], i, j)
            for k, i in enumerate(nodes)
            for j in nodes[k + 1 :]
        ]
        path = _join(paths, pairs, n)
    if path is None:
        raise RuntimeError("Incomplete path after joining all endpoints")
    return _edge_polish(d, _anchor(path), 12)


def _nearest(d) -> Route:
    """Pick the first minimum in the live city order, preserving ties."""
    remaining = list(range(1, len(d)))
    route = [0]
    # On long rows itemgetter avoids a key callback per distance.
    while len(remaining) > 24:
        costs = itemgetter(*remaining)(d[route[-1]])
        route.append(remaining.pop(costs.index(min(costs))))
    while remaining:
        city = min(remaining, key=d[route[-1]].__getitem__)
        route.append(city)
        remaining.remove(city)
    return tuple(route)


def construct(case: Tour, method: str, *, progress: Progress | None = None) -> Route:
    if method == "fast_join":
        return _fast_join(case.distances)
    if method in ("nearest", "quick_path", "quick_turn"):
        route = _nearest(case.distances)
        if method == "nearest":
            return route
        return _edge_polish(case.distances, route, 8 if method == "quick_path" else 3)
    if method == "spread_path":
        return _start_path(case, progress, cross=True, spread=True)
    if method in ("priced_path", "cross_path"):
        return _start_path(case, progress, cross=method == "cross_path")
    if method not in methods(case):
        raise ValueError("unknown tour construction method")
    if method == "savings":
        route = _savings(case)
        if len(route) <= 18:
            return _polish(case.distances, route)
        route, moves = _nearby(case, route, 9)
        if progress is not None:
            progress.simple = moves
        return _polish(case.distances, route, move_limit=9 - moves, progress=progress)
    d = case.distances
    if method == "cheapest_insert":
        return _cheapest_insert(d)
    return _farthest(d)


def _farthest(d) -> Route:
    """Farthest insertion with the return edge present throughout."""
    remaining = list(range(1, len(d)))
    nearest = list(d[0])
    route = [0, 0]
    while remaining:
        city = max(remaining, key=nearest.__getitem__)
        remaining.remove(city)
        row = d[city]
        for v in remaining:
            if row[v] < nearest[v]:
                nearest[v] = row[v]
        # Strict comparison preserves the earliest gap on ties.
        left = route[1]
        best = row[0] + row[left] - d[0][left]
        gap = 1
        for k in range(2, len(route)):
            right = route[k]
            cost = row[left] + row[right] - d[left][right]
            if cost < best:
                best, gap = cost, k
            left = right
        route.insert(gap, city)
    return tuple(route[:-1])


def irregular(case: Tour, route: Route) -> bool:
    """Use incumbent triangles only. No index or alternate tour is constructed."""
    d = case.distances
    threshold = len(route) // 8
    for j, v in enumerate(route):
        a, b = route[j - 2], route[j - 1]
        if 20 * d[a][v] > 21 * (d[a][b] + d[b][v]):
            threshold -= 1
            if threshold < 0:
                return True
    return False


def _edge_polish(d, route: Route, steps: int) -> Route:
    """Try one long edge per scan on a rushed route, no neighbor index."""
    path = [*route, 0]
    costs = [d[v][path[i + 1]] for i, v in enumerate(route)]
    live = costs.copy()
    changed = False
    for _ in range(steps):
        old = max(live)
        if not old:
            break
        i = live.index(old)
        left, right = d[path[i]], d[path[i + 1]]
        best = 0
        for j, value in enumerate(costs):
            if j == i:
                continue
            gain = old + value - left[path[j]] - right[path[j + 1]]
            if gain > best:
                best, partner = gain, j
        if not best:
            # Skip this physical edge for the remainder of this operation.
            # Its actual cost is still needed when it is the other cut.
            live[i] = 0
            continue
        lo, hi = (i, partner) if i < partner else (partner, i)
        path[lo + 1 : hi + 1] = path[lo + 1 : hi + 1][::-1]
        # A symmetric reversal only changes two boundary costs. Interior
        # edges keep their costs and eligibility in the opposite order.
        costs[lo + 1 : hi] = costs[lo + 1 : hi][::-1]
        live[lo + 1 : hi] = live[lo + 1 : hi][::-1]
        live[lo] = costs[lo] = d[path[lo]][path[lo + 1]]
        live[hi] = costs[hi] = d[path[hi]][path[hi + 1]]
        changed = True
    return tuple(path[:-1]) if changed else route


def _check_step(step: int) -> None:
    if type(step) is not int or step <= 0:
        raise ValueError("step must be a positive integer")


def _pressure(case: Tour, route: Route) -> tuple[list[int], list[int], list[int]]:
    """Rank edges by length and movable blocks by their bypass savings."""
    d = case.distances
    closed = route + (0,)
    edges = [d[v][closed[i + 1]] for i, v in enumerate(route)]
    one = [
        edges[i - 1] + edges[i] - d[route[i - 1]][closed[i + 1]] for i in range(1, len(route))
    ]
    two = [
        edges[i - 1] + edges[i + 1] - d[route[i - 1]][closed[i + 2]]
        for i in range(1, len(route) - 1)
    ]
    return edges, one, two


def edits(case: Tour, incumbent: Route, step: int) -> tuple[str, ...]:
    """Recommend the type of local edit using the current route's bottlenecks."""
    _check_step(step)
    length(case, incumbent)
    edges, one, two = _pressure(case, incumbent)
    # Use excess above the average edge cost to prioritize conspicuous long
    # links. Two comparably large detours are a stronger cue for a swap.
    first, second = sorted(one, reverse=True)[:2]
    n = len(edges)
    weights = {
        "two_opt": 6 * (n * max(edges) - sum(edges)),
        "relocate": 3 * n * first,
        "swap": 2 * n * (first + second),
        "pair_move": 3 * n * max(two),
    }
    return tuple(sorted(weights, key=weights.__getitem__, reverse=True))


def _focus(scores: list[int], step: int) -> list[int]:
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    # Keep the worst bottleneck and rotate the next three search positions.
    other = ranked[1:]
    if len(other) <= 3:
        return ranked
    pos = ((step - 1) * 3) % len(other)
    return ranked[:1] + (other[pos:] + other[:pos])[:3]


def _two_opt(d, route: Route, step: int) -> Route:
    """Reverse a segment. Only the two links at its ends can change cost."""
    n = len(route)
    path = route + (0,)
    edges = [d[v][path[i + 1]] for i, v in enumerate(route)]
    gain = 0
    small = n <= 18
    for i in range(n - 2) if small else _focus(edges, step):
        left, right = d[path[i]], d[path[i + 1]]
        removed = edges[i]
        for j in range(i + 2 if small else 0, n):
            if i == j:
                continue
            saving = removed + edges[j] - left[path[j]] - right[path[j + 1]]
            if saving > gain:
                gain = saving
                start, stop = min(i, j) + 1, max(i, j) + 1
    if not gain:
        return route
    return route[:start] + route[start:stop][::-1] + route[stop:]


def _anchor(path: Route) -> Route:
    k = path.index(0)
    return path[k:] + path[:k]


def _relocate(d, route: Route, step: int, widths: tuple[int, ...]) -> Route:
    """Move a cyclic block to a different gap, optionally reversing its order."""
    n = len(route)
    path = route + route
    gain = 0
    for width in widths:
        if width > n - 2:
            continue
        # Breaks can straddle the depot. Re-anchor only the selected tour.
        starts = range(n)
        if n > 18:
            pressure = [
                d[path[i - 1]][path[i]]
                + d[path[i + width - 1]][path[i + width]]
                - d[path[i - 1]][path[i + width]]
                for i in range(n)
            ]
            starts = _focus(pressure, step)
        for i in starts:
            a, x = path[i - 1], path[i]
            y, b = path[i + width - 1], path[i + width]
            cut = d[a][x] + d[y][b]
            saved = cut - d[a][b]
            # The new a-b gap can only improve by reversing the block in place.
            if width > 1 and cut - d[a][y] - d[x][b] > gain:
                gain = cut - d[a][y] - d[x][b]
                move = i, width, i + n, True
            dx, dy = d[x], d[y]
            for k in range(i + width + 1, i + n):
                u, v = path[k - 1], path[k]
                credit = saved + d[u][v]
                candidate = credit - dx[u] - dy[v]
                if candidate > gain:
                    gain = candidate
                    move = i, width, k, False
                if width > 1:
                    candidate = credit - dy[u] - dx[v]
                    if candidate > gain:
                        gain = candidate
                        move = i, width, k, True
    if not gain:
        return route
    i, width, k, reverse = move
    block = path[i : i + width]
    if reverse:
        block = block[::-1]
    return _anchor(path[i + width : k] + block + path[k : i + n])


def _swap(d, route: Route, step: int) -> Route:
    """Exchange two stops, counting their shared edge only once if adjacent."""
    n = len(route)
    path = route + (0,)
    gain = 0
    indices = range(1, n)
    if n > 18:
        pressure = [
            d[path[i - 1]][path[i]] + d[path[i]][path[i + 1]] - d[path[i - 1]][path[i + 1]]
            for i in range(1, n)
        ]
        indices = [k + 1 for k in _focus(pressure, step)]
    for i in indices:
        a, x, b = path[i - 1], path[i], path[i + 1]
        for j in range(i + 1 if n <= 18 else 1, n):
            if i == j:
                continue
            u, y, v = path[j - 1], path[j], path[j + 1]
            if b == y:
                delta = d[a][x] + d[y][v] - d[a][y] - d[x][v]
            elif a == y:
                delta = d[u][y] + d[x][b] - d[u][x] - d[y][b]
            else:
                delta = (
                    d[a][x]
                    + d[x][b]
                    + d[u][y]
                    + d[y][v]
                    - d[a][y]
                    - d[y][b]
                    - d[u][x]
                    - d[x][v]
                )
            if delta > gain:
                gain = delta
                winner = i, j
    if not gain:
        return route
    i, j = winner
    moved = list(route)
    moved[i], moved[j] = moved[j], moved[i]
    return tuple(moved)


def _two_gaps(d, ring, city):
    """Find the two cheapest distinct gaps for inserting one stop in a cycle."""
    best = second = (float("inf"), -1)
    for k, b in enumerate(ring):
        a = ring[k - 1]
        cost = d[a][city] + d[city][b] - d[a][b]
        if cost < best[0]:
            best, second = (cost, k), best
        elif cost < second[0]:
            second = cost, k
    return best, second


def _bridge(d, route: Route, step: int) -> Route:
    """Detach both ends of a costly edge and reinsert them independently."""
    n = len(route)
    if n < 5:
        return route
    path = route + route
    edges = [d[v][path[i + 1]] for i, v in enumerate(route)]
    gain = 0
    for i in _focus(edges, step):
        x, y = path[i], path[i + 1]
        ring = path[i + 2 : i + n]
        remove = edges[i - 1] + edges[i] + edges[(i + 1) % n] - d[ring[-1]][ring[0]]
        # If both prefer the same gap, one takes its second best. Shared
        # insertions are already covered by the contiguous block move.
        gaps_x = _two_gaps(d, ring, x)
        gaps_y = _two_gaps(d, ring, y)
        for v, j in gaps_x:
            for w, k in gaps_y:
                if k != j and remove - v - w > gain:
                    gain = remove - v - w
                    placement = ring, j, x, k, y
    if not gain:
        return route
    ring, j, x, k, y = placement
    if k < j:
        x, y = y, x
        j, k = k, j
    return _anchor(ring[:j] + (x,) + ring[j:k] + (y,) + ring[k:])


def _cut_table(case: Tour, route: Route):
    """Reuse work on a route during a run of unsuccessful searches."""
    # The half-costs of two endpoints never exceed their link cost,
    # including on nonmetric integer inputs. Moving around the cycle lets
    # us carry the incoming allowance into the next position.
    n = len(route)
    d, dist = case.distances, case._neighbors
    path = route + route
    floor = case._half_cost
    incoming = d[route[-1]][route[0]] - floor[route[-1]]
    pos = [0] * n
    room = [0] * n
    costs = [0] * n
    excess = [0] * n
    for i, x in enumerate(route):
        pos[x] = i
        y = path[i + 1]
        w = d[x][y]
        costs[i] = w
        excess[i] = 2 * w - dist[x][1] - dist[y][1]
        outgoing = w - floor[y]
        room[i] = incoming if incoming > outgoing else outgoing
        incoming = w - floor[x]
    ranked = sorted(range(n), key=excess.__getitem__, reverse=True)
    return path, costs + costs, pos, ranked, room + room


def _three_link_repair(
    case: Tour,
    route: Route,
    step: int,
    *,
    width: int = 6,
    quick: bool = False,
    table=None,
    skip_first=False,
) -> Route:
    """Try three-link exchanges around six costly edges, or one in quick mode.

    Orient the first cut x-a at i. New destinations for x and a fix the
    other two cuts up to orientation. Cost deltas touch only three edges.
    Indices in the doubled path allow cuts on either side of the depot.
    """
    d = case.distances
    n = len(route)
    if quick:
        # A rushed pass visits a single cut. Obtain just the two lists
        # required for its endpoints, leaving the all-city index untouched.
        path = route + route
        costs = [d[x][path[i + 1]] for i, x in enumerate(route)]
        edges = costs + costs
        idx = sorted(range(n), key=costs.__getitem__, reverse=True)[(step - 1) % n]
        pivots = (idx,)
        room = None
    else:
        near = case._near
        path, edges, pos, ranked, room = table if table is not None else _cut_table(case, route)
        start = 5 * (step - 1) % (n - 1)
        others = ranked[1:]
        pivots = (others[start:] + others[:start])[:5]
        if not skip_first:
            pivots.insert(0, ranked[0])
    gain = 0
    for i in pivots:
        x, a = path[i], path[i + 1]
        dx, da = d[x], d[a]
        right = []
        ceiling = None
        if quick:
            # Sort by the distance at each offset, preserving cyclic
            # position on ties without a separate key call for each city.
            window = path[i + 2 : i + n]
            lx = [dx[v] for v in window]
            la = [da[v] for v in window]
            ids = range(n - 2)
            left = [t + i + 2 for t in sorted(ids, key=lx.__getitem__)[:width]]
            for t in sorted(ids, key=la.__getitem__)[:width]:
                q = t + i + 2
                dv = la[t]
                extra = max(edges[q - 1], edges[q]) - dv
                right.append((q, dv, extra))
                if ceiling is None or extra > ceiling:
                    ceiling = extra
        else:
            left = [pos[u] if pos[u] > i else pos[u] + n for u in near[x][:width] if u != a]
            for v in near[a][:width]:
                if v == x:
                    continue
                q = pos[v]
                if q < i:
                    q += n
                dv = da[v]
                extra = room[q] - dv
                right.append((q, dv, extra))
                if ceiling is None or extra > ceiling:
                    ceiling = extra
        if not right:
            continue
        removed = edges[i]
        for p in left:
            credit = removed - dx[path[p]]
            upper = credit + (room[p] if room is not None else max(edges[p - 1], edges[p]))
            if upper + ceiling <= gain:
                continue
            # The two cuts adjacent to p share their cost and their
            # remaining endpoint with every choice of the third cut.
            prev, nxt = d[path[p - 1]], d[path[p + 1]]
            enter, leave = credit + edges[p - 1], credit + edges[p]
            for q, dv, extra in right:
                if upper + extra <= gain:
                    continue
                if p <= q:
                    if p < q:
                        saving = leave + edges[q] - dv - nxt[path[q + 1]]
                        if saving > gain:
                            gain, move = saving, (i, p, q, 0)
                        saving = enter + edges[q - 1] - dv - prev[path[q - 1]]
                        if saving > gain:
                            gain, move = saving, (i, p - 1, q - 1, 3)
                    saving = enter + edges[q] - dv - prev[path[q + 1]]
                    if saving > gain:
                        gain, move = saving, (i, p - 1, q, 1)
                else:
                    saving = leave + edges[q - 1] - dv - nxt[path[q - 1]]
                    if saving > gain:
                        gain, move = saving, (i, q - 1, p, 2)
    if not gain:
        return route
    i, j, k, variant = move
    segment = _reordered(path[i + 1 : j + 1], path[j + 1 : k + 1], variant)
    return _anchor(segment + path[k + 1 : i + n + 1])


def _reordered(a: Route, b: Route, variant: int) -> Route:
    if variant == 0:
        return a[::-1] + b[::-1]
    return (b[::-1] if variant == 2 else b) + (a[::-1] if variant == 3 else a)


def _reconnect(d, route: Route) -> Route:
    """Check four genuine three-cut reconnects on nonadjacent cycle edges."""
    n = len(route)
    path = route + (0,)
    edges = [d[v][path[i + 1]] for i, v in enumerate(route)]
    gain = 0
    for i in range(n - 4):
        dx, da = d[path[i]], d[path[i + 1]]
        end = n - (i == 0)
        for j in range(i + 2, end - 2):
            b, c = path[j], path[j + 1]
            db, dc = d[b], d[c]
            credit = edges[i] + edges[j]
            left, middle, right = credit - dx[b], credit - dx[c], credit - da[c]
            for k in range(j + 2, end):
                e, y = path[k], path[k + 1]
                cost = edges[k]
                saving = left + cost - da[e] - dc[y]
                if saving > gain:
                    gain, move = saving, (i, j, k, 0)
                saving = middle + cost - da[e] - db[y]
                if saving > gain:
                    gain, move = saving, (i, j, k, 1)
                saving = right + cost - dx[e] - db[y]
                if saving > gain:
                    gain, move = saving, (i, j, k, 2)
                saving = middle + cost - db[e] - da[y]
                if saving > gain:
                    gain, move = saving, (i, j, k, 3)
    if not gain:
        return route
    i, j, k, variant = move
    a, b = route[i + 1 : j + 1], route[j + 1 : k + 1]
    return route[: i + 1] + _reordered(a, b, variant) + route[k + 1 :]


def _polish(d, route, step=1, move_limit=9, *, progress=None, settled=False):
    for offset in range(min(move_limit, 6) if len(route) <= 18 else move_limit):
        changed = route if settled and offset == 0 else _two_opt(d, route, step + offset)
        if changed is route:
            changed = _relocate(d, route, step + offset, (1,))
        if changed is route:
            break
        if progress is not None:
            progress.simple += 1
        route = changed
    return route


def _cross_links(
    case: Tour, route: Route, step: int, progress: Progress | None, *, resume=False
) -> Route:
    """Try a bridge between two short three-cut searches. At most four changes."""
    previous = progress.previous if progress is not None else None
    checked = previous is not None and previous.case is case and previous.route is route
    table = (
        previous.table if checked and previous.table is not None else _cut_table(case, route)
    )
    # A resumed recipe advances the rotating pivots, keeping the eight
    # neighbors used in the previous pass. Record this choice for replay.
    first = _three_link_repair(
        case, route, step, table=table, width=8 if resume else 6, skip_first=resume
    )
    # A replay has no previous check and evaluates the full recipe.
    if checked and first is route:
        middle, cuts = first, 0
    else:
        middle, cuts = bridges.exchange(case, first)
    if middle is route:
        second = _three_link_repair(
            case, middle, step + 1, width=8, table=table, skip_first=resume
        )
    else:
        second = _three_link_repair(case, middle, 1, width=8)
    links = int(first is not route) + int(second is not middle)
    if progress is not None:
        progress.links = links
        progress.crossings = int(cuts == 4)
        progress.simple = int(cuts == 2)
    remaining = min(2, 4 - links - int(bool(cuts)))
    settled = cuts == 0 and second is middle
    if 2 * case._violations > len(route):
        if settled:
            out = second
        else:
            out, moves = _nearby(case, second, remaining)
            if progress is not None:
                progress.simple += moves
    else:
        out = _polish(
            case.distances,
            second,
            1 if resume else step,
            move_limit=remaining,
            progress=progress,
            settled=settled,
        )
    if progress is not None:
        progress.misses = int(first is route)
        progress.polished = out is not second
        progress.bridge_stalled = out is middle and cuts == 0
        if progress.bridge_stalled and out is route:
            progress.table = table
        # After the route changed, we restarted at group one with
        # eight neighbors. Only this final failed scan carries over.
        progress.checked = int(out is middle and middle is not route)
    return out


def improve(
    case: Tour, incumbent: Route, edit: str, step: int, *, progress: Progress | None = None
) -> Route:
    """Bound the number of moves, validating the input once per repair."""
    _check_step(step)
    length(case, incumbent)
    d = case.distances
    if edit in ("cross_links", "resume_links"):
        resume = edit == "resume_links"
        if resume and not 2 <= step <= 7:
            raise ValueError("Invalid continuation group")
        if len(incumbent) > 18:
            return _cross_links(case, incumbent, step, progress, resume=resume)
        # Replaying a saved recipe on a smaller map uses its compact repair.
        edit = "pair_move"
    if edit == "pivot_polish":
        if step > 8:
            raise ValueError("Invalid number of pivot scans")
        route = incumbent
        target = 1
        for _ in range(step):
            changed = _three_link_repair(case, route, target, quick=True)
            target = target + 1 if changed is route else 1
            route = changed
        return route
    if edit == "edge_polish":
        if step > 8:
            raise ValueError("Invalid number of edge scans")
        return _edge_polish(d, incumbent, step)
    if edit == "short_polish":
        if step > 8:
            raise ValueError("Invalid number of short route reversals")
        route = incumbent
        for index in range(1, step + 1):
            changed = _two_opt(d, route, index)
            if changed is route:
                break
            route = changed
        return route
    if edit == "two_opt":
        return _polish(d, incumbent, step)
    if edit == "swap":
        candidate = _swap(d, incumbent, step)
    elif edit == "relocate":
        candidate = _relocate(d, incumbent, step, (1,))
    elif edit == "pair_move":
        if len(incumbent) <= 14:
            candidate = _reconnect(d, incumbent)
            if candidate is incumbent:
                candidate = _two_opt(d, candidate, step)
            else:
                candidate = _polish(d, candidate, step)
            split = _bridge(d, candidate, step)
            return candidate if split is candidate else _polish(d, split, step)
        if len(incumbent) > 18:
            # Keep the previous four-move bound for large repairs.
            first = _three_link_repair(case, incumbent, step)
            candidate = _three_link_repair(case, first, step + 1)
            if progress is not None:
                progress.links = int(first is not incumbent) + int(candidate is not first)
            if 2 * case._violations > len(candidate):
                result, moves = _nearby(case, candidate, 2)
                if progress is not None:
                    progress.simple = moves
                return result
            return _polish(d, candidate, step, move_limit=2, progress=progress)
        # Avoid cubic work as the network grows. Move one short block
        # and let the endpoints of a costly edge move independently.
        candidate = _relocate(d, incumbent, step, (2, 3))
        candidate = _bridge(d, _two_opt(d, candidate, step), step)
        return _two_opt(d, candidate, step + 1)
    else:
        raise ValueError("unknown tour edit")
    return _two_opt(d, candidate, step)
