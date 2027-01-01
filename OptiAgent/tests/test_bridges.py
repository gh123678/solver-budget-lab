"""Verify the bridge neighborhood by closing and reopening actual subcycles."""

from itertools import combinations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, bridges, domain, pacing, search, tour
from optiagent.agents import Program, State


def graph(n, rng, high):
    d = [[0] * n for _ in range(n)]
    for i, j in combinations(range(n), 2):
        d[i][j] = d[j][i] = rng.randint(1, high)
    return tour.Tour(tuple(map(tuple, d)))


def cycle(d, path):
    return sum(d[path[i - 1]][u] for i, u in enumerate(path))


def pieces(route, i, k):
    return route[i + 1 : k + 1], route[k + 1 :] + route[: i + 1]


def openings(case, route):
    d = case.distances
    n = len(route)
    before = cycle(d, route)
    best = before
    table = {}
    for i in range(n):
        for k in range(i + 2, n):
            x, y = pieces(route, i, k)
            if len(y) == 1:
                continue
            best = min(best, cycle(d, x[::-1] + y))
            gain = before - cycle(d, x) - cycle(d, y)
            if gain > 0:
                table[i, k] = gain
    return before - best, table


def rejoin(case, route):
    """Exhaust all allowed joins, without any distance or gain pruning."""
    d = case.distances
    n = len(route)
    near = [
        set(sorted((v for v in range(n) if v != u), key=row.__getitem__)[:10])
        for u, row in enumerate(d)
    ]
    ordinary, table = openings(case, route)
    best = cycle(d, route) - ordinary
    cuts = 2 if ordinary else 0
    ranked = sorted(((gain, i, k) for (i, k), gain in table.items()), reverse=True)
    remaining = 2 * n
    for _, i, k in ranked[:12]:
        x, y = pieces(route, i, k)
        if len(x) > len(y):
            x, y = y, x
        for j in range(1, len(x)):
            if not remaining:
                return best, cuts
            remaining -= 1
            left = x[j:] + x[:j]
            for h in range(1, len(y)):
                other = y[h:] + y[:h]
                for right in (other, other[::-1]):
                    if right[0] not in near[left[-1]] and right[-1] not in near[left[0]]:
                        continue
                    cost = cycle(d, left + right)
                    if cost < best:
                        best, cuts = cost, 4
    return best, cuts


class BridgeTests(TestCase):
    def test_profitable_splits_and_best_reversal_match_full_cycles(self):
        r = Random(7342)
        for n in (3, 4, 5, 8, 11, 12, 18, 19, 29, 52, 73):
            for high in (1, 2, 6, 10**9):
                c = graph(n, r, high)
                route = (0, *r.sample(range(1, n), n - 1))
                costs, pos, saving, arc, table = bridges._openings(c, route)
                self.assertEqual((saving, table), openings(c, route))
                self.assertEqual(sum(costs), tour.length(c, route))
                self.assertEqual([route[i] for i in pos], list(range(n)))
                if saving:
                    x, y = pieces(route, *arc)
                    self.assertEqual(sum(costs) - cycle(c.distances, x[::-1] + y), saving)
                else:
                    self.assertIsNone(arc)

    def test_rejoin_both_orientations_and_allow_ties_and_wraparound(self):
        r = Random(9241)
        counts = set()
        for n in (*range(3, 14), 18, 19, 33, 54):
            for high in (1, 2, 9, 10**9):
                c = graph(n, r, high)
                for route in ((0, *r.sample(range(1, n), n - 1)), tour.construct(c, "nearest")):
                    new, cuts = bridges.exchange(c, route)
                    counts.add(cuts)
                    self.assertEqual((tour.length(c, new), cuts), rejoin(c, route))
                    if cuts:
                        self.assertLess(tour.length(c, new), tour.length(c, route))
                    else:
                        self.assertIs(new, route)
        self.assertEqual(counts, {0, 2, 4})

    def test_each_attempt_uses_at_most_one_bridge_and_counts_every_change(self):
        r = Random(6784)
        observed = set()
        for n in (19, 28, 55, 56, 84, 97, 128):
            for high in (1, 9, 10**8):
                c = graph(n, r, high)
                route = tour._priced_path(c, tour._path_prices(c))
                for limit in (9, 4, 4):
                    with patch.object(bridges, "exchange", wraps=bridges.exchange) as scan:
                        p = tour.Progress()
                        if limit == 9:
                            new = tour.construct(c, "cross_path", progress=p)
                        else:
                            new = tour.improve(c, route, "cross_links", 1, progress=p)
                    self.assertEqual(scan.call_count, 1)
                    observed.add(p.crossings)
                    total = p.crossings + p.links + p.simple
                    self.assertLessEqual(total, limit)
                    self.assertEqual(bool(total), new != route)
                    self.assertLessEqual(tour.length(c, new), tour.length(c, route))
                    route = new
        self.assertEqual(observed, {0, 1})

    def test_no_redundant_reversal_passes_on_settled_routes(self):
        c = graph(63, Random(6785), 1)
        with (
            patch.object(tour, "_nearby", side_effect=AssertionError),
            patch.object(tour, "_two_opt", side_effect=AssertionError),
            patch.object(tour, "_cut_table", wraps=tour._cut_table) as cuts,
        ):
            start = tour.construct(c, "cross_path")
            self.assertEqual(cuts.call_count, 1)
            self.assertIs(tour.improve(c, start, "cross_links", 2), start)

    def test_fixed_policy_for_rushed_standard_and_roomy_visits(self):
        c = graph(60, Random(888), 10000)
        _, full, polish = pacing.hints(c)
        for funds, op, edit in (
            (full // 2, "quick_path", "pair_move"),
            (full + polish + 1, "priced_path", "pair_move"),
            (full + polish + 225000, "cross_path", "cross_links"),
        ):
            state = State(domain.Task("tour", c), None)
            pace = pacing.Pace([state], funds)
            action = pace.propose(state, funds, lambda: 0)
            self.assertEqual(action.operation, op)
            search.Judge(feedback=True).trial(state, action, funds, lambda: 0)
            self.assertEqual(allocation.next_action(state).operation, edit)
            self.assertEqual("bridge_moves" in state.history[0], op == "cross_path")

    def test_late_and_rejected_edits_cannot_commit_or_report_a_success(self):
        c = graph(65, Random(691), 1000)
        s = State(domain.Task("tour", c), None)
        judge = search.Judge(feedback=True)
        judge.trial(s, allocation.next_action(s), None, lambda: 0)
        before = s.solution, s.best, s.program
        action = allocation.next_action(s)
        self.assertEqual(action.operation, "cross_links")
        times = iter((0, 5))
        late = judge.trial(s, action, 4, times.__next__)
        with patch.object(tour, "improve", return_value=(0, 0)):
            invalid = judge.trial(s, action, None, lambda: 0)
        self.assertEqual((late["verdict"], invalid["verdict"]), ("late", "rejected"))
        for row in (late, invalid):
            self.assertNotIn("bridge_moves", row)
        self.assertEqual((s.solution, s.best, s.program), before)
        self.assertEqual(s.program.replay(c), s.solution)

    def test_small_recipes_and_legacy_programs_do_not_call_bridges(self):
        new = Program("cross_path", (("cross_links", 1),))
        old = Program("priced_path", (("pair_move", 1),))
        with patch.object(bridges, "exchange", side_effect=AssertionError):
            for size in (3, 9, 14, 17, 18):
                c = graph(size, Random(845), 103)
                self.assertEqual(new.replay(c), old.replay(c))
            c = graph(75, Random(205), 1000)
            self.assertGreaterEqual(tour.length(c, old.replay(c)), c.lower_bound)
