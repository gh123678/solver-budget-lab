"""Agreement with simple full-scan definitions, including exact tie ordering."""

from fractions import Fraction
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import knapsack, scheduling, tour


def matrix(n, seed, limit, scale=1):
    r = Random(seed)
    rows = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            rows[i][j] = rows[j][i] = r.randint(1, limit) * scale
    return tuple(map(tuple, rows))


def exhaustive_index(d):
    return tuple(
        tuple(sorted((v for v in range(len(d)) if i != v), key=row.__getitem__)[:10])
        for i, row in enumerate(d)
    )


class IndexTests(TestCase):
    def test_any_cutoff_preserves_the_full_neighbor_order(self):
        for n in (19, 43, 44, 45, 87, 88, 127, 128):
            for bound in (1, 3, 19, 20_000):
                d = matrix(n, n * bound, bound)
                expected = exhaustive_index(d)
                for radius in (0, 1, bound // 4, bound):
                    self.assertEqual(tour._near_prefix(d, radius), expected)
                self.assertEqual(tour.Tour(d)._near, expected)

    def test_regular_shortlist_and_dense_tie_fallback(self):
        for limit, expected in ((1, 0), (10_000, 1)):
            case = tour.Tour(matrix(89, 31205, limit, 10**51))
            with patch.object(tour, "_near_prefix", wraps=tour._near_prefix) as partial:
                self.assertEqual(case._near, exhaustive_index(case.distances))
                self.assertEqual(partial.call_count, expected)

    def test_short_rows_and_clusters_in_the_same_graph(self):
        # One dense group and one sparse group. A large global edge count
        # cannot justify truncating the latter's short rows.
        d = tuple(
            tuple(0 if i == j else 1 if max(i, j) < 19 else i + j + 3 for j in range(91))
            for i in range(91)
        )
        self.assertEqual(tour._near_prefix(d, 1), exhaustive_index(d))

    def test_cost_table_against_each_adjacency_individually(self):
        r = Random(15931)
        for n in (19, 46, 80, 128):
            for seed in range(8):
                d = matrix(n, seed, 7 if seed % 2 else 1009)
                c = tour.Tour(d)
                cycle = (0, *r.sample(range(1, n), n - 1))
                path, edges, pos, ranked, space = tour._cut_table(c, cycle)
                self.assertEqual(path, cycle * 2)
                self.assertEqual(len(space), 2 * n)
                self.assertEqual(len(edges), 2 * n)
                self.assertEqual(pos, [cycle.index(i) for i in range(n)])
                floors = [sorted(row)[1] // 2 for row in d]
                second = [sorted(row)[2] for row in d]
                excess = []
                for j, x in enumerate(path):
                    a, b = path[j - 1], path[(j + 1) % len(path)]
                    self.assertEqual(edges[j], d[x][b])
                    self.assertEqual(space[j], max(d[x][a] - floors[a], d[x][b] - floors[b]))
                    excess.append(2 * d[x][b] - second[x] - second[b])
                self.assertEqual(ranked, sorted(range(n), key=excess.__getitem__, reverse=True))

    def test_fused_route_check_includes_the_return_and_rejects_bad_ids(self):
        c = tour.Tour(((0, 5, 13), (5, 0, 7), (13, 7, 0)))
        self.assertEqual(tour.length(c, (0, 2, 1)), 25)
        for bad in ((0, 1, 1), (0, 2, -1), (0, 1, 3), (0, True, 2), (0, 1, None)):
            with self.assertRaises(ValueError):
                tour.length(c, bad)


class FirstPassTests(TestCase):
    def test_machine_queue_keeps_the_lowest_index_at_every_tie(self):
        r = Random(5135)
        for n in (1, 2, 5, 16, 37, 83, 128):
            for m in (1, 2, 4, 17, 64, 160):
                jobs = tuple(r.randint(1, 7) * 10**29 for _ in range(n))
                c = scheduling.Instance(m, jobs)
                order = list(range(n))
                r.shuffle(order)
                for ids in (order, sorted(range(n), key=lambda i: -jobs[i])):
                    expected = [0] * n
                    loads = [0] * m
                    for i in ids:
                        worker = min(range(m), key=loads.__getitem__)
                        expected[i] = worker
                        loads[worker] += jobs[i]
                    self.assertEqual(scheduling._list_schedule(c, ids), tuple(expected))
                    if ids is not order:
                        self.assertEqual(scheduling.longest_first(c), tuple(expected))

    def test_integer_price_keys_match_rationals_and_the_first_best_singleton(self):
        r = Random(25781)
        for n in (3, 8, 45, 100):
            for scale in (1, 10**50):
                items = tuple(
                    (r.randint(1, 7) * scale, r.randint(1, 9) * scale) for _ in range(n)
                )
                for reverse in (False, True):
                    wanted = sorted(
                        range(n), key=lambda i: Fraction(*items[i][::-1]), reverse=reverse
                    )
                    self.assertEqual(knapsack._density_order(items, reverse=reverse), wanted)
        c = knapsack.Bag(10, ((10, 15), (2, 4), (10, 15), (9, 15)))
        self.assertEqual(knapsack.density(c), (0,))
        c = knapsack.Bag(10, ((2, 8), (8, 7), (10, 15)))
        self.assertEqual(knapsack.density(c), (0, 1))
