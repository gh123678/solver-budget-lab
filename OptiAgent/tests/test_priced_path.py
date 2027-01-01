"""Full sorted-edge oracle and independent budgets for the ranked constructor."""

from itertools import combinations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, domain, search, tour
from optiagent.scenarios import scenario


def sample(n, r, high):
    d = [[0] * n for _ in range(n)]
    for i, j in combinations(range(n), 2):
        d[i][j] = d[j][i] = r.randint(1, high)
    return tour.Tour(tuple(map(tuple, d)))


def links(route):
    return {tuple(sorted((route[i - 1], v))) for i, v in enumerate(route)}


def forest(case, prices):
    """Independent greedy path using vertex degrees and component labels."""
    d = case.distances
    n = len(d)
    costs = sorted(
        (d[i][j] - prices[i] - prices[j], i, j) for i, j in combinations(range(n), 2)
    )
    labels = list(range(n))
    degree = [0] * n
    solution = set()
    for _, i, j in costs:
        a, b = labels[i], labels[j]
        if a == b or degree[i] == 2 or degree[j] == 2:
            continue
        labels = [a if v == b else v for v in labels]
        degree[i] += 1
        degree[j] += 1
        solution.add((i, j))
        if len(solution) == n - 1:
            break
    solution.add(tuple(i for i, v in enumerate(degree) if v == 1))
    return solution


class PricedPathTests(TestCase):
    def test_complete_sort_matches_both_phases_under_ties_and_extreme_prices(self):
        r = Random(7378)
        passes = set()
        for n in (19, 41, 56, 99, 128):
            for high in (1, 2, 7, 400, 10**9):
                c = sample(n, r, high)
                for values in (
                    tour._path_prices(c),
                    [0] * n,
                    [r.randrange(-high, high + 1) for _ in range(n)],
                ):
                    with patch.object(tour, "_join", wraps=tour._join) as scan:
                        path = tour._priced_path(c, values)
                    passes.add(scan.call_count)
                    self.assertGreaterEqual(tour.length(c, path), c.lower_bound)
                    self.assertEqual(links(path), forest(c, values))
        self.assertEqual(passes, {1, 2})

    def test_price_updates_use_the_previous_vector_and_keep_tour_cost_differences(self):
        r = Random(4572)
        c = sample(82, r, 10000)
        d = c.distances
        n = len(d)
        self.assertGreater(8 * c._violations, n)
        near = [sorted(range(n), key=row.__getitem__)[1:11] for row in d]
        p = [sum(sorted(row)[2:4]) // 4 for row in d]
        for _ in range(2):
            p = [
                sum(sorted(row[j] - p[j] for j in group)[1:3]) // 2
                for row, group in zip(d, near, strict=True)
            ]
        self.assertEqual(tour._path_prices(c), p)
        for _ in range(12):
            path = (0, *r.sample(range(1, n), n - 1))
            cost = sum(d[i][j] - p[i] - p[j] for i, j in links(path))
            self.assertEqual(cost + 2 * sum(p), tour.length(c, path))
        regular = sample(28, r, 1)
        self.assertEqual(tour._path_prices(regular), tour._link_credits(regular))

    def test_stressed_edges_follow_reversals_and_skip_missing_links(self):
        r = Random(873)
        c = sample(30, r, 900)
        d = c.distances
        path = list(range(30))
        pos = path[:]
        closed = path + [0]
        pressure = [
            (2 * d[i][j] - sorted(d[i])[2] - sorted(d[j])[2], i, j)
            for i, j in enumerate(closed[1:])
        ]
        expected = sorted(pressure, reverse=True)
        visits = tour._stressed_edges(c, closed, pos)
        self.assertEqual(next(visits), expected[0][1])
        closed[4:19] = closed[4:19][::-1]
        for i, v in enumerate(closed[:-1]):
            pos[v] = i
        before = links(path)
        after = links(closed[:-1])
        found = [frozenset(closed[k : k + 2]) for k in visits]
        want = [
            frozenset((i, j))
            for _, i, j in expected[1:]
            if tuple(sorted((i, j))) in before & after
        ]
        self.assertEqual(found, want)

    def test_zero_moves_is_an_exact_no_op_for_either_sweep(self):
        c = sample(37, Random(131), 1000)
        seed = tuple(range(len(c.distances)))
        for option in (True, False):
            for k in (-1, 0):
                unchanged, used = tour._nearby(c, seed, k, ranked=option)
                self.assertIs(unchanged, seed)
                self.assertEqual(used, 0)
        self.assertNotIn("_near", vars(c))

    def test_one_construction_uses_at_most_nine_changes_without_hidden_restarts(self):
        r = Random(926)
        for n in (19, 27, 28, 55, 56, 84, 103, 128):
            for high in (1, 7, 10**7):
                c = sample(n, r, high)
                progress = tour.Progress()
                seed = tour._priced_path(c, tour._path_prices(c))
                with (
                    patch.object(tour, "_priced_path", wraps=tour._priced_path) as start,
                    patch.object(
                        tour, "_three_link_repair", wraps=tour._three_link_repair
                    ) as triple,
                    patch.object(tour, "_nearby", wraps=tour._nearby) as sweep,
                    patch.object(tour, "_polish", wraps=tour._polish) as polish,
                ):
                    answer = tour.construct(c, "priced_path", progress=progress)
                self.assertEqual(start.call_count, 1)
                self.assertEqual(triple.call_count, min(6, n // 14))
                self.assertEqual(sweep.call_count, 1)
                self.assertEqual(sweep.call_args.args[2], 9 - progress.links)
                self.assertEqual(polish.call_count, 1)
                self.assertGreaterEqual(polish.call_args.kwargs["move_limit"], 0)
                self.assertLessEqual(progress.links + progress.simple, 9)
                self.assertLessEqual(tour.length(c, answer), tour.length(c, seed))
                self.assertEqual(answer, tour.construct(c, "priced_path"))

    def test_full_move_limit_is_reached_by_a_shifted_route(self):
        c = next(t.case for t in scenario("probe", 0, "shifted") if t.name == "tour-2")
        p = tour.Progress()
        with patch.object(tour, "_polish", wraps=tour._polish) as polish:
            path = tour.construct(c, "priced_path", progress=p)
        self.assertEqual(p.links + p.simple, 9)
        self.assertEqual(polish.call_args.kwargs["move_limit"], 0)
        self.assertIs(polish.call_args.args[1], path)

    def test_large_route_is_shared_by_all_four_allocators_and_small_recipes_still_work(self):
        r = Random(9789)
        for n in (3, 12, 18, 19, 70):
            c = sample(n, r, 80)
            t = domain.Task("tour", c)
            expected = tour.construct(c, "cross_path")
            self.assertNotIn("cross_path", tour.methods(c))
            self.assertNotIn("priced_path", tour.methods(c))
            for mode in allocation.ALLOCATORS:
                run = search.run((t,), None, mode=mode, budget=1).checked()
                self.assertEqual(
                    run.trace[0]["operation"], "cross_path" if n > 18 else "savings"
                )
                self.assertEqual(run.states[0].solution, expected)
