from itertools import permutations
from math import isfinite
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import tour


def uniform(n: int) -> tour.Tour:
    return tour.Tour(tuple(tuple(int(i != j) for j in range(n)) for i in range(n)))


def exhaustive_insertion(case, method):
    d = case.distances
    remaining = list(range(1, len(d)))
    route = [0]
    while remaining:
        candidates = remaining
        if method == "farthest_insert":
            candidates = [max(remaining, key=lambda v: min(d[v][u] for u in route))]
        _, city, gap = min(
            (d[u][v] + d[v][w] - d[u][w], v, k)
            for k, (u, w) in enumerate(zip(route, route[1:] + [0], strict=True))
            for v in candidates
        )
        route.insert(gap + 1, city)
        remaining.remove(city)
    return tuple(route)


class TourTests(TestCase):
    def test_incremental_insertion_preserves_city_and_gap_ties(self):
        rng = Random(788233)
        for n in (*range(3, 17), 24, 40, 64, 97, 127, 128):
            matrix = [[0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i):
                    matrix[i][j] = matrix[j][i] = rng.randint(1, 4)
            for case in (uniform(n), tour.Tour(tuple(map(tuple, matrix)))):
                for method in ("cheapest_insert", "farthest_insert"):
                    self.assertEqual(
                        tour.construct(case, method), exhaustive_insertion(case, method)
                    )

    def test_rejects_bad_matrices(self):
        for invalid in (
            None,
            ((0, 1), (1, 0)),
            ((0, 1, 1), (1, 0), (1, 1, 0)),
            ((0, 1, 1), (1, 0, 1), [1, 1, 0]),
            ((0, 1, 1), (1, 0, 1), (2, 1, 0)),
            ((0, 0, 1), (0, 0, 1), (1, 1, 0)),
            ((0, -1, 1), (-1, 0, 1), (1, 1, 0)),
            ((0, 1, 1), (1, 1, 1), (1, 1, 0)),
            ((0, 1, 1), (True, 0, 1), (1, 1, 0)),
            ((0, 1, 1), (1.0, 0, 1), (1, 1, 0)),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                tour.Tour(invalid)
        with self.assertRaises(ValueError):
            uniform(129)

    def test_cost_includes_the_return_and_rejects_invalid_routes(self):
        case = tour.Tour(((0, 3, 10), (3, 0, 2), (10, 2, 0)))
        self.assertEqual(tour.length(case, (0, 1, 2)), 15)
        self.assertEqual(tour.length(case, (0, 2, 1)), 15)
        self.assertEqual(case.lower_bound, 15)
        for bad in (
            None,
            [0, 1, 2],
            (),
            (0, 2),
            (0, 1, 2, 0),
            (1, 0, 2),
            (0, 2, 2),
            (0, 1, -1),
            (0, 3, 2),
            (False, 1, 2),
            (0, True, 2),
            (0, 1.0, 2),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tour.length(case, bad)

    def test_held_karp_and_bounds_against_permutations(self):
        rng = Random(7392)
        for n in range(3, 9):
            for _ in range(5):
                d = [[0] * n for _ in range(n)]
                for i in range(n):
                    for j in range(i):
                        d[i][j] = d[j][i] = rng.randint(1, 100)
                case = tour.Tour(tuple(map(tuple, d)))
                expected = min(
                    sum(d[a][b] for a, b in zip((0, *tail), (*tail, 0), strict=True))
                    for tail in permutations(range(1, n))
                )
                self.assertEqual(tour.optimum(case), expected)
                self.assertLessEqual(case.lower_bound, expected)
                self.assertGreater(case.lower_bound, 0)
        self.assertEqual(tour.optimum(uniform(14)), 14)
        with self.assertRaises(ValueError):
            tour.optimum(uniform(15))

    def test_features_and_generation(self):
        for shift in (False, True):
            for seed in range(12):
                case = tour.generate(seed, shift)
                self.assertEqual(case, tour.generate(seed, shift))
                self.assertIn(len(case.distances), range(10, 13) if shift else range(6, 11))
                features = tour.features(case)
                self.assertEqual(len(features), len(tour.feature_names(case)))
                self.assertTrue(
                    all(type(x) is float and isfinite(x) and 0 <= x <= 1 for x in features)
                )
                scaled = tour.Tour(
                    tuple(tuple(10**350 * x for x in row) for row in case.distances)
                )
                self.assertEqual(tour.features(scaled), features)

    def test_construction_and_feedback_run_without_the_reference(self):
        rankings = set()
        with patch.object(tour, "optimum", side_effect=AssertionError):
            for case in [
                uniform(3),
                uniform(128),
                *(tour.generate(i, bool(i % 2)) for i in range(8)),
            ]:
                for method in tour.methods(case):
                    route = tour.construct(case, method)
                    self.assertEqual(route, tour.construct(case, method))
                    cost = tour.length(case, route)
                    self.assertGreaterEqual(cost, case.lower_bound)
                    options = tour.edits(case, route, 2)
                    rankings.add(options)
                    self.assertCountEqual(options, ("two_opt", "relocate", "swap", "pair_move"))
                    for move in options:
                        new = tour.improve(case, route, move, 2)
                        new_cost = tour.length(case, new)
                        self.assertLessEqual(new_cost, cost)
                        self.assertGreaterEqual(new_cost, case.lower_bound)
                        if new_cost == cost:
                            self.assertEqual(new, route)
        self.assertGreater(len(rankings), 1)

    def test_crossing_and_bad_actions(self):
        case = tour.Tour(((0, 3, 5, 4), (3, 0, 4, 5), (5, 4, 0, 3), (4, 5, 3, 0)))
        route = (0, 2, 1, 3)
        for edit in tour.edits(case, route, 1):
            fixed = tour.improve(case, route, edit, 1)
            self.assertEqual(tour.length(case, fixed), 14)
        for step in (0, -1, True, 0.2):
            with self.assertRaises(ValueError):
                tour.edits(case, route, step)
            with self.assertRaises(ValueError):
                tour.improve(case, route, "swap", step)
        with self.assertRaises(ValueError):
            tour.construct(case, "invalid")
        with self.assertRaises(ValueError):
            tour.improve(case, route, "invalid", 1)

    def test_edge_deltas_match_rebuilding_every_small_neighbor(self):
        rng = Random(13706)
        for n in range(3, 11):
            for _ in range(6):
                rows = [[0] * n for _ in range(n)]
                for i in range(n):
                    for j in range(i):
                        rows[i][j] = rows[j][i] = rng.randint(1, 250)
                d = tuple(map(tuple, rows))
                case = tour.Tour(d)
                route = (0, *rng.sample(range(1, n), n - 1))
                base = tour.length(case, route)

                def cost(candidate, case=case):
                    root = candidate.index(0)
                    return tour.length(case, candidate[root:] + candidate[:root])

                reverse = swap = base
                for i in range(1, n):
                    for j in range(i + 1, n):
                        reverse = min(
                            reverse, cost(route[:i] + route[i : j + 1][::-1] + route[j + 1 :])
                        )
                        moved = list(route)
                        moved[i], moved[j] = moved[j], moved[i]
                        swap = min(swap, cost(tuple(moved)))
                self.assertEqual(tour.length(case, tour._two_opt(d, route, 1)), reverse)
                self.assertEqual(tour.length(case, tour._swap(d, route, 1)), swap)

                for widths in ((1,), (2, 3)):
                    best = base
                    for width in widths:
                        if width > n - 2:
                            continue
                        for i in range(n):
                            cycle = route[i:] + route[:i]
                            block, rest = cycle[:width], cycle[width:]
                            for j in range(len(rest)):
                                for chunk in (block, block[::-1]):
                                    best = min(best, cost(rest[:j] + chunk + rest[j:]))
                    result = tour._relocate(d, route, 1, widths)
                    self.assertEqual(tour.length(case, result), best)

                if n >= 5:
                    best = base
                    edges = [d[x][route[(i + 1) % n]] for i, x in enumerate(route)]
                    for i in sorted(range(n), key=edges.__getitem__, reverse=True)[:4]:
                        x, y, *rest = route[i:] + route[:i]
                        for j, k in permutations(range(len(rest)), 2):
                            candidate = rest.copy()
                            for pos, city in sorted(((j, x), (k, y)), reverse=True):
                                candidate.insert(pos, city)
                            best = min(best, cost(tuple(candidate)))
                    self.assertEqual(tour.length(case, tour._bridge(d, route, 1)), best)

    def test_three_cut_deltas_match_independent_cycle_enumeration(self):
        def links(route):
            return {frozenset((route[i - 1], city)) for i, city in enumerate(route)}

        rng = Random(71297)
        for n in range(3, 9):
            for _ in range(3):
                matrix = [[0] * n for _ in range(n)]
                for i in range(n):
                    for j in range(i):
                        matrix[i][j] = matrix[j][i] = rng.randint(1, 17)
                case = tour.Tour(tuple(map(tuple, matrix)))
                route = (0, *rng.sample(range(1, n), n - 1))
                original = links(route)
                best = tour.length(case, route)
                for rest in permutations(range(1, n)):
                    candidate = (0, *rest)
                    removed = original - links(candidate)
                    if len(removed) == 3 and len(set().union(*removed)) == 6:
                        best = min(best, tour.length(case, candidate))
                result = tour._reconnect(case.distances, route)
                self.assertEqual(tour.length(case, result), best)

    def test_pair_move_can_escape_a_short_block_local_minimum(self):
        n = 12
        matrix = [[100 * int(i != j) for j in range(n)] for i in range(n)]
        for i in range(n):
            matrix[i - 1][i] = matrix[i][i - 1] = 5
        # Only reversing both four-stop segments at once avoids the
        # expensive links between the three original paths.
        for i, j in ((0, 4), (1, 8), (5, 9)):
            matrix[i][j] = matrix[j][i] = 1
        case = tour.Tour(tuple(map(tuple, matrix)))
        route = tuple(range(n))
        self.assertEqual(tour._relocate(case.distances, route, 1, (1, 2, 3)), route)
        self.assertEqual(tour._two_opt(case.distances, route, 1), route)
        improved = tour.improve(case, route, "pair_move", 1)
        self.assertEqual(tour.length(case, improved), 48)

    def test_repairs_are_bounded_and_replayable_for_large_cases(self):
        rng = Random(1387)
        d = [[0] * 64 for _ in range(64)]
        for i in range(64):
            for j in range(i):
                d[i][j] = d[j][i] = rng.randint(1, 10000)
        case = tour.Tour(tuple(map(tuple, d)))
        route = tuple(range(64))
        for step in (1, 2, 137):
            for move in tour.edits(case, route, step):
                with patch.object(tour, "length", wraps=tour.length) as validate:
                    result = tour.improve(case, route, move, step)
                    self.assertEqual(validate.call_count, 1)
                self.assertEqual(result, tour.improve(case, route, move, step))
                self.assertLessEqual(tour.length(case, result), tour.length(case, route))
