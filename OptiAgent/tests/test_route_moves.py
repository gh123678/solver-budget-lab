"""Verify the bounded route moves against independent complete small neighborhoods."""

from itertools import permutations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, domain, search, tour
from optiagent.agents import State
from optiagent.scenarios import scenario


def matrix(n, r, top=50):
    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            d[i][j] = d[j][i] = r.randint(1, top)
    return tour.Tour(tuple(map(tuple, d)))


def links(route):
    return {tuple(sorted((route[i - 1], v))) for i, v in enumerate(route)}


class BoundedRouteTests(TestCase):
    def test_exhaustive_three_link_replacement_including_adjacent_cuts(self):
        r = Random(6451)
        for n in range(4, 8):
            routes = [(0, *p) for p in permutations(range(1, n))]
            options = [(p, links(p)) for p in routes]
            for i in range(24):
                case = matrix(n, r, 9)
                origin = r.choice(routes)
                original = links(origin)
                best = min(
                    tour.length(case, p) for p, edges in options if len(edges - original) <= 3
                )
                changed = tour._three_link_repair(case, origin, i + 1)
                self.assertEqual(tour.length(case, changed), best)

    def test_first_nearby_reversal_by_full_reconstruction(self):
        r = Random(2877)
        for n in (8, 19, 37, 62):
            for _ in range(15):
                case = matrix(n, r)
                route = (0, *r.sample(range(1, n), n - 1))
                best = tour.length(case, route)
                d = case.distances
                for i, a in enumerate(route):
                    b = route[(i + 1) % n]
                    for j, c in enumerate(route):
                        v = route[(j + 1) % n]
                        if i == j:
                            continue
                        if not (
                            (c in case._near[a] and d[a][c] < d[a][b])
                            or (v in case._near[b] and d[b][v] < d[a][b])
                        ):
                            continue
                        lo, hi = sorted((i + 1, j + 1))
                        alt = route[:lo] + tuple(reversed(route[lo:hi])) + route[hi:]
                        best = min(best, tour.length(case, alt))
                    if best < tour.length(case, route):
                        break
                changed, steps = tour._nearby(case, route, 1)
                self.assertEqual(tour.length(case, changed), best)
                self.assertEqual(steps, int(changed != route))
                self.assertEqual(tour._nearby(case, route, 0), (route, 0))

    def test_large_reconnections_preserve_anchors_and_unchanged_links(self):
        r = Random(1210)
        for n in (19, 20, 33, 75, 128):
            for step in (1, 2, 3, 9, 86):
                case = matrix(n, r, 10**9)
                route = (0, *r.sample(range(1, n), n - 1))
                limit = tour.length(case, route)
                q = tour._three_link_repair(case, route, step)
                self.assertLessEqual(len(links(q) - links(route)), 3)
                self.assertLessEqual(tour.length(case, q), limit)
                improved = tour.improve(case, route, "pair_move", step)
                self.assertLessEqual(tour.length(case, improved), limit)
                self.assertEqual(improved, tour.improve(case, route, "pair_move", step))
                self.assertEqual(
                    case._neighbors, tuple(tuple(sorted(row)[1:3]) for row in case.distances)
                )

    def test_ties_and_two_credit_branches(self):
        equal = matrix(32, Random(7), 1)
        self.assertEqual(equal._violations, 0)
        route = tour.construct(equal, "savings")
        self.assertEqual(tour.length(equal, route), 32)
        self.assertEqual(tour.improve(equal, route, "pair_move", 1), route)
        for case in (matrix(60, Random(752)), equal):
            n = len(case.distances)
            local = case._violations * 8 > n
            self.assertEqual(local, case is not equal)
            credits = tour._link_credits(case)
            for row, v in zip(case.distances, credits, strict=True):
                expected = sum(sorted(row)[1:6]) // 5 if local else sum(row) // n
                self.assertEqual(v, expected)

    def test_only_remaining_polish_moves_are_available(self):
        case = matrix(62, Random(4))
        original = tour._nearby
        steps = []

        def record(case, route, limit):
            answer, used = original(case, route, limit)
            steps.append(used)
            return answer, used

        with (
            patch.object(tour, "_nearby", side_effect=record),
            patch.object(tour, "_polish", wraps=tour._polish) as tail,
        ):
            answer = tour.construct(case, "savings")
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0] + tail.call_args.kwargs["move_limit"], 9)
        self.assertGreater(tour.length(case, answer), 0)

    def test_small_stalls_allow_one_paid_restart(self):
        case = domain.synthetic("tour", "dev", 289)
        task = domain.Task("small", case)
        state = State(task, None)
        judge = search.Judge()
        judge.trial(state, allocation.next_action(state), None, lambda: 0)
        stalled = judge.trial(state, allocation.next_action(state), None, lambda: 0)
        self.assertEqual(stalled["verdict"], "unchanged")
        restart = allocation.next_action(state)
        self.assertEqual((restart.edit, restart.operation), (False, "farthest_insert"))
        judge.trial(state, restart, None, lambda: 0)
        self.assertEqual(len(state.history), 3)
        self.assertLess(state.best, stalled["best"])
        self.assertNotEqual(allocation.next_action(state).operation, restart.operation)

    def test_coverage_defers_route_index_and_the_stronger_bound(self):
        case = matrix(90, Random(123))
        t = domain.Task("large", case)
        fast = search.run((t,), None, mode="learned", budget=1, time_ms=0.001, clock=lambda: 0)
        self.assertEqual(fast.trace[0]["bound_used"], "outgoing")
        self.assertIn("outgoing_bound", vars(case))
        self.assertNotIn("_twice_bound", vars(case))
        self.assertNotIn("_near", vars(case))
        self.assertFalse(fast.states[0].quick_route)
        fast.checked()
        self.assertLessEqual(case.outgoing_bound, case.lower_bound)
        self.assertIn("_twice_bound", vars(case))
        self.assertNotIn("_near", vars(case))
        self.assertEqual(fast.record()["results"][0]["bound"], case.lower_bound)

    def test_fast_bound_is_safe_and_upgraded_before_repairs(self):
        r = Random(717171)
        for n in (7, 19, 40, 128):
            case = matrix(n, r, 1000)
            self.assertLessEqual(case.outgoing_bound, case.lower_bound)
            self.assertNotIn("_near", vars(case))
            self.assertLessEqual(
                case.lower_bound, tour.length(case, tour.construct(case, "savings"))
            )
        case = matrix(52, r)
        task = domain.Task("path", case)
        result = search.run(
            (task,), None, mode="learned", budget=2, time_ms=0.001, clock=lambda: 0
        )
        self.assertEqual([v["operation"] for v in result.trace], ["nearest", "two_opt"])
        self.assertIn("_twice_bound", vars(case))
        self.assertNotIn("bound_used", result.trace[-1])
        self.assertEqual(result.states[0].limit, case.lower_bound)
        result.checked()

    def test_real_large_runs_dont_call_exact_references(self):
        with patch.object(tour, "optimum", side_effect=AssertionError):
            for group in ("balanced", "shifted", "noisy"):
                result = search.run(
                    scenario("probe", 13, group), None, mode="learned", budget=22
                ).checked()
                self.assertTrue(
                    all(row["verdict"] in ("accepted", "unchanged") for row in result.trace)
                )
