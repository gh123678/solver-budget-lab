"""Independent fast-route and restricted knapsack optimizers for regression tests."""

from fractions import Fraction
from itertools import combinations, permutations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import domain, export, knapsack, portfolio, search, tour
from optiagent.agents import Proposal, State


def board(n, r, width=100):
    d = [[0] * n for _ in range(n)]
    for i, j in combinations(range(n), 2):
        d[i][j] = d[j][i] = r.randint(1, width)
    return tour.Tour(tuple(map(tuple, d)))


def all_moves(c, current, mode):
    """Enumerate each valid drop/fill set. Break ties independently."""
    chosen = set(current)
    outside = sorted(
        set(range(len(c.items))) - chosen,
        key=lambda i: (-Fraction(c.items[i][1], c.items[i][0]), i),
    )
    top = knapsack.value(c, current)
    answer = current
    left, right = (1, 2) if mode == "pair_in" else (2, 1)
    spans = range(len(current))
    for size in range(left + 1):
        for lost in combinations(spans, size):
            kept = tuple(i for j, i in enumerate(current) if j not in lost)
            choices = []
            for length in range(1, right + 1):
                for incoming in combinations(outside, length):
                    candidate = kept + incoming
                    if sum(c.items[i][0] for i in candidate) > c.capacity:
                        continue
                    total = knapsack.value(c, candidate)
                    choices.append((-total, sum(c.items[i][0] for i in incoming), incoming))
            if choices:
                neg, _, best = min(choices)
                if -neg > top:
                    top, answer = -neg, kept + best
    return answer


class PairSearchTests(TestCase):
    def test_all_feasible_additions_and_removals_match_including_order(self):
        r = Random(1444)
        for n in range(1, 13):
            for high in (1, 2, 5, 10**9):
                for _ in range(5):
                    pairs = tuple((r.randint(1, high), r.randint(1, high)) for i in range(n))
                    limit = r.randint(max(w for w, v in pairs), sum(w for w, v in pairs))
                    case = knapsack.Bag(limit, pairs)
                    incumbent = knapsack._fill(case, r.sample(range(n), n))[1]
                    random_subset = tuple(r.sample(incumbent, r.randint(0, len(incumbent))))
                    for x in (incumbent, random_subset):
                        for op in ("pair_in", "pair_out"):
                            t = all_moves(case, x, op)
                            self.assertEqual(portfolio.improve(case, x, op, 1), t)
                            self.assertGreaterEqual(
                                knapsack.value(case, t), knapsack.value(case, x)
                            )

    def test_equal_prices_and_duplicate_items_with_different_insertion_orders(self):
        cases = [
            (knapsack.Bag(11, ((7, 7), (4, 4), (7, 7), (4, 4), (6, 5), (5, 4))), (5, 4)),
            (
                knapsack.Bag(15, ((4, 5), (3, 3), (2, 2), (9, 13), (9, 13), (4, 5))),
                (5, 1, 2, 0),
            ),
            (knapsack.Bag(11, ((3, 8), (6, 11), (8, 11), (4, 11), (4, 11), (3, 8))), (2, 0)),
        ]
        for c, x in cases:
            for order in permutations(x):
                for op in ("pair_in", "pair_out"):
                    self.assertEqual(
                        portfolio.improve(c, order, op, 4), all_moves(c, order, op)
                    )

    def test_singleton_is_never_used_twice(self):
        c = knapsack.Bag(18, ((2, 99), (6, 3), (4, 3), (8, 6), (5, 6)))
        result = portfolio.improve(c, (), "pair_in", 1)
        self.assertEqual(result, (0, 4))
        self.assertEqual(knapsack.value(c, result), 105)


def edge_scans(case, route, count):
    """Recompute every candidate tour. Track skipped edges by city IDs."""
    n = len(route)
    blocked = set()
    for _ in range(count):
        key = [frozenset((v, route[(j + 1) % n])) for j, v in enumerate(route)]
        available = [j for j in range(n) if key[j] not in blocked]
        if not available:
            break
        i = max(available, key=lambda i: case.distances[route[i]][route[(i + 1) % n]])
        best = tour.length(case, route)
        target = None
        for j in range(n):
            if j == i:
                continue
            start, stop = sorted((i + 1, j + 1))
            y = route[:start] + route[start:stop][::-1] + route[stop:]
            value = tour.length(case, y)
            if value < best:
                best = value
                target = j, y
        if target is None:
            blocked.add(key[i])
        else:
            j, route = target
            blocked.discard(key[j])
    return route


class FastRouteTests(TestCase):
    def test_reversals_and_skips_follow_physical_edges(self):
        r = Random(778)
        for n in (3, 4, 7, 19, 27, 54, 99, 128):
            for width in (1, 3, 10**9):
                c = board(n, r, width)
                start = (0, *r.sample(range(1, n), n - 1))
                for depth in (1, 3, 5, 8):
                    self.assertEqual(
                        tour.improve(c, start, "edge_polish", depth),
                        edge_scans(c, start, depth),
                    )
                self.assertNotIn("_near", vars(c))

    def test_quick_starts_are_single_passes(self):
        c = board(93, Random(4102))
        start = tour.construct(c, "nearest")
        with patch.object(tour, "_edge_polish", wraps=tour._edge_polish) as scan:
            for j, (op, levels) in enumerate((("quick_turn", 3), ("quick_path", 8)), 1):
                route = tour.construct(c, op)
                self.assertEqual(scan.call_count, j)
                self.assertEqual(route, edge_scans(c, start, levels))
                self.assertLessEqual(tour.length(c, route), tour.length(c, start))
        self.assertNotIn("_near", vars(c))

    def test_saved_repairs_replay_on_other_sizes(self):
        from optiagent.agents import Program

        r = Random(1551)
        operations = [
            ("quick_path", "edge_polish"),
            ("quick_turn", "pivot_polish"),
            ("nearest", "short_polish"),
        ]
        for base, edit in operations:
            task = domain.Task("cities", board(83, r))
            program = Program(base, ((edit, 8),))
            route = program.replay(task.case)
            state = State(task, None, tour.length(task.case, route), route, program)
            result = search.Run([state], "learned", 2, 0, "budget", [], {})
            exported = {"__name__": "reusable"}
            exec(export.render(result), exported)
            self.assertEqual(exported["RECIPES"], (("cities", "tour", base, ((edit, 8),)),))
            for n in (3, 4, 18, 19, 128):
                c = board(n, r)
                raw = {
                    "tasks": [
                        {
                            "name": "cities",
                            "case": {"distances": [list(row) for row in c.distances]},
                        }
                    ]
                }
                actual = exported["solve"](raw)["cities"]
                self.assertEqual(actual, program.replay(c))
                self.assertLessEqual(
                    tour.length(c, actual), tour.length(c, tour.construct(c, "nearest"))
                )

    def test_irregular_signal_uses_strict_thresholds_and_wraps(self):
        n = 16
        route = tuple(range(n))
        d = [[0 if i == j else 10 for j in route] for i in route]
        for i in (0, 4, 7):
            d[i - 1][i + 1] = d[i + 1][i - 1] = 21
        self.assertFalse(tour.irregular(tour.Tour(tuple(map(tuple, d))), route))
        for i in (4, 7):
            d[i - 1][i + 1] = d[i + 1][i - 1] = 22
        self.assertFalse(tour.irregular(tour.Tour(tuple(map(tuple, d))), route))
        d[-1][1] = d[1][-1] = 22
        c = tour.Tour(tuple(map(tuple, d)))
        self.assertTrue(tour.irregular(c, route))
        self.assertNotIn("_near", vars(c))

    def test_starts_never_double_charge_a_constructor(self):
        for base in ("quick_path", "quick_turn", "nearest"):
            task = domain.Task("cities", board(84, Random(11025)))
            s = State(task, None)
            with patch.object(tour, "construct", wraps=tour.construct) as create:
                with patch.object(tour, "_nearest", wraps=tour._nearest) as make:
                    row = search.Judge().trial(
                        s, Proposal("coverage", base, False, 0.0), None, lambda: 0
                    )
                    create.assert_called_once()
                    make.assert_called_once()
            self.assertEqual(row["verdict"], "accepted")
            self.assertEqual(s.program.replay(task.case), s.solution)

    def test_rushed_pivots_use_local_rows_and_no_full_index(self):
        r = Random(88012)
        for n in (3, 9, 19, 73, 128):
            c = board(n, r)
            incumbent = tour.construct(c, "quick_path")
            best = tour.length(c, incumbent)
            for steps in range(1, 9):
                proposal = tour.improve(c, incumbent, "pivot_polish", steps)
                self.assertLessEqual(tour.length(c, proposal), best)
                best = tour.length(c, proposal)
            self.assertNotIn("_near", vars(c))
            self.assertNotIn("_neighbors", vars(c))

    def test_limits_and_late_trials_leave_the_answer_untouched(self):
        c = board(82, Random(32))
        task = domain.Task("trial", c)
        judge = search.Judge()
        s = State(task, None)
        s.quick_route = "unit_edges"
        judge.trial(s, Proposal("coverage", "quick_path", False, 0.0), None, lambda: 0)
        kept = s.best, s.program, s.solution
        for operation in ("edge_polish", "pivot_polish", "short_polish"):
            for bad in (0, True, -1, 2.0, 9):
                with self.assertRaises(ValueError):
                    tour.improve(c, s.solution, operation, bad)
            row = judge.trial(
                s, Proposal("refiner", operation, True, 0.0, 3), 5, iter([3, 6]).__next__
            )
            self.assertEqual(row["verdict"], "late")
            self.assertEqual(kept, (s.best, s.program, s.solution))

    def test_controller_budget_choices_and_export(self):
        c = board(66, Random(5101))
        job = domain.Task("r", c)
        chosen = set()
        for us in range(100, 1800, 25):
            receipt = search.run(
                (job,),
                None,
                mode="learned",
                budget=2,
                time_ms=us / 1000,
                clock=iter(range(0, 10**7, 1000)).__next__,
            ).checked()
            text = export.render(receipt)
            for state in receipt.states:
                self.assertIn(state.program.base, text)
                chosen.add(state.program.base)
                for op, step in state.program.edits:
                    self.assertIn(op, text)
                    if op in ("pivot_polish", "edge_polish"):
                        self.assertTrue(1 <= step <= 8)
        self.assertIn("nearest", chosen)
        self.assertIn("fast_join", chosen)

        # On a smaller tour there is also room for the cheaper polished walk
        # between a turn and a full partial-edge join.
        small = domain.Task("s", board(20, Random(5102)))
        for us, op in ((210, "quick_turn"), (220, "quick_path"), (230, "fast_join")):
            receipt = search.run(
                (small,),
                None,
                mode="learned",
                budget=1,
                time_ms=us / 1000,
                clock=iter(range(0, 10**7, 1000)).__next__,
            ).checked()
            self.assertEqual(receipt.states[0].program.base, op)
            self.assertIn(op, export.render(receipt))
