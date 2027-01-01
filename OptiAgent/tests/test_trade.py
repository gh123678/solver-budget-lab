"""Compare the fast scheduling choices with full searches, including exact ties."""

from itertools import combinations, combinations_with_replacement
from random import Random
from unittest import TestCase

from optiagent import portfolio, repack, scheduling


def brute(case, assignment, src, kind):
    # Deliberately recompute the two loads instead of using the search pivot.
    p = case.jobs
    load = portfolio._loads(case, assignment)
    best = load[src]
    result = None
    jobs = [i for i, k in enumerate(assignment) if k == src]
    partners = [(k, i, p[i]) for i, k in enumerate(assignment) if k != src]
    if kind == "move":
        partners = [(load.index(min(load)), None, 0)]
    for block in combinations(jobs, 2 if kind == "two_for_one" else 1):
        sent = sum(p[i] for i in block)
        for dest, item, back in partners:
            peak = max(load[src] - sent + back, load[dest] + sent - back)
            if peak < best:
                best = peak
                result = block, dest, item, sent - back
    return result


class TradeTests(TestCase):
    def test_exchange_frontier_including_dense_ties(self):
        rng = Random(1656)
        for n in (1, 10, 18, 37, 81):
            for m in (1, 2, 4, 17):
                for scale in (2, 5, 35, 10**9):
                    for skew in (0, n // 2):
                        c = scheduling.Instance(
                            m, tuple(rng.randint(1, scale) for _ in range(n))
                        )
                        a = (0,) * skew + tuple(rng.randrange(m) for _ in range(n - skew))
                        load = portfolio._loads(c, a)
                        src = load.index(max(load))
                        inside = [i for i in range(n) if a[i] == src]
                        rest = [i for i in range(n) if a[i] != src]
                        for kind in ("move", "swap", "two_for_one"):
                            self.assertEqual(
                                portfolio._trade(c.jobs, a, load, src, inside, rest, kind),
                                brute(c, a, src, kind),
                            )

    def test_blocked_move_does_not_discard_an_improvement(self):
        rng = Random(234)
        blocked = 0
        allowed = 0
        for _ in range(900):
            m = rng.randint(2, 12)
            n = rng.randint(3, 70)
            c = scheduling.Instance(m, tuple(rng.randint(1, 50) for _ in range(n)))
            a = (
                scheduling.longest_first(c)
                if n % 2
                else tuple(rng.randrange(m) for _ in range(n))
            )
            peak = scheduling.makespan(c, a)
            if repack.blocked_move(c, a, peak):
                blocked += 1
                new = portfolio.improve(c, a, "move", 1)
                self.assertEqual(scheduling.makespan(c, new), peak)
            else:
                allowed += 1
        self.assertGreater(min(blocked, allowed), 0)

    def test_short_fill_keeps_first_discovery_and_integer_rounding(self):
        def compare(p, goal):
            order = sorted(range(len(p)), key=p.__getitem__, reverse=True)
            self.assertEqual(
                portfolio._ordered_fill(p, order, goal), portfolio._fill_machine(p, order, goal)
            )

        for n in range(1, 8):
            for p in combinations_with_replacement(range(1, 6), n):
                for gap in range(-1, 13):
                    compare(p, max(p) + gap)
        rng = Random(501)
        for _ in range(600):
            base = rng.choice((8192, 8193, 100000, 10**9))
            p = tuple(rng.randint(base // 2, base) for _ in range(rng.randint(2, 64)))
            compare(p, max(p) + rng.randint(1, 2 * base))
