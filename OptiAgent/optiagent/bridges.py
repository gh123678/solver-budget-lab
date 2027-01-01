"""Bounded double and twisted bridges for symmetric cycles.

For i < j < k < l the two switches on (i,k) and (j,l) interleave.
One splits the cycle, the other joins its two pieces. This is a
restricted search among Glover's type 1 and 2 moves (1996). The
intermediate disconnected graphs are never proposals to the judge.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tour import Route, Tour


def _openings(case: Tour, route: Route):
    """Find all strictly profitable splits and the best single reversal."""
    d, near = case.distances, case._near
    n = len(route)
    path = route + (0,)
    costs = [d[u][path[i + 1]] for i, u in enumerate(route)]
    pos = [0] * n
    for i, u in enumerate(route):
        pos[u] = i
    best, arc = 0, None
    splits = {}
    for i, x in enumerate(route):
        y, z = path[i + 1], route[i - 1]
        row = d[x]
        outgoing, incoming = costs[i], costs[i - 1]
        # If the combined replacement is cheaper, at least one new edge
        # costs less than its assigned old edge. Visit all such neighbors,
        # falling back to a full row whenever the short index is insufficient.
        limit = outgoing if outgoing > incoming else incoming
        choices = near[x]
        if row[choices[-1]] < limit:
            choices = [v for v, cost in enumerate(row) if 0 < cost < limit]
        after_y = (i + 2) % n
        for v in choices:
            cost = row[v]
            if cost >= limit:
                break
            j = pos[v]
            if cost < outgoing:
                # Swap successors of x and the predecessor of v. Adjacent
                # cuts would isolate a single point and cannot interleave.
                if j != after_y:
                    saving = outgoing - cost + costs[j - 1] - d[y][route[j - 1]]
                    if saving > 0:
                        k = j - 1 if j else n - 1
                        splits[(i, k) if i < k else (k, i)] = saving
                saving = outgoing - cost + costs[j] - d[y][path[j + 1]]
                if saving > best:
                    best, arc = saving, (min(i, j), max(i, j))
            if cost < incoming:
                saving = incoming - cost + costs[j - 1] - d[z][route[j - 1]]
                if saving > best:
                    a, b = (i - 1) % n, (j - 1) % n
                    best, arc = saving, (min(a, b), max(a, b))
    return costs, pos, best, arc, splits


def exchange(case: Tour, route: Route) -> tuple[Route, int]:
    """Return one improving cycle and the number of cuts (0, 2 or 4).

    To beat the best ordinary reversal, some disconnecting switch must
    save strictly positive cost. For two disconnecting switches at least
    one must save cost as well. Rank those possible openings, then try to
    reconnect across the cut using neighbors of the shorter piece.
    """
    d, near = case.distances, case._near
    n = len(route)
    costs, pos, best, arc, splits = _openings(case, route)
    chosen = None
    if splits:
        path = route + route
        edges = costs + costs
        ranked = sorted(((v, i, k) for (i, k), v in splits.items()), reverse=True)
        bound = max(ranked[0][0], best)
        remaining = 2 * n
        for first, i, k in ranked[:12]:
            if not remaining or first + bound <= best:
                break
            if 2 * (k - i) > n:
                i, k = k, i + n
            stop = i + n
            peak = max(edges[k + 1 : stop])
            for j in range(i + 1, min(k, i + 1 + remaining)):
                remaining -= 1
                credit = first + edges[j]
                # Two more distances must sum to less than credit plus
                # the cost of the last cut minus the best saving so far.
                limit = credit + peak - best
                half = (limit + 1) // 2
                a, b = path[j], path[j + 1]
                for u, w, twist in ((a, b, True), (b, a, False)):
                    left, right = d[u], d[w]
                    # If both new links are in the two short lists, one is
                    # below half the limit. Otherwise the unlisted distance
                    # is at least the last listed cost at the other endpoint.
                    cutoff = limit - right[near[w][-1]]
                    if cutoff < half:
                        cutoff = half
                    for v in near[u]:
                        # Most short links stay inside the segment.
                        # Skipping them before checking the sorted cost
                        # can delay the cutoff, never advance it.
                        end = pos[v]
                        if end <= i:
                            end += n
                        if end <= k:
                            continue
                        cost = left[v]
                        if cost >= cutoff:
                            break
                        # The fourth cut may follow or precede v.
                        if end < stop:
                            saving = credit + edges[end] - cost - right[path[end + 1]]
                            if saving > best:
                                best, chosen = saving, (i, j, k, end, twist)
                        if end > k + 1:
                            saving = credit + edges[end - 1] - cost - right[path[end - 1]]
                            if saving > best:
                                best, chosen = saving, (i, j, k, end - 1, not twist)
    if chosen:
        i, j, k, end, twist = chosen
        x, y = path[i + 1 : j + 1], path[j + 1 : k + 1]
        middle = x[::-1] + y[::-1] if twist else y + x
        result = path[k + 1 : end + 1] + middle + path[end + 1 : i + n + 1]
        start = result.index(0)
        return result[start:] + result[:start], 4
    if arc:
        i, k = arc
        return route[: i + 1] + route[i + 1 : k + 1][::-1] + route[k + 1 :], 2
    return route, 0
