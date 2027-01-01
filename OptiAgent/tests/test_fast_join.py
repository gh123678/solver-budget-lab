"""The intermediate route constructor uses a deterministic partial ordering."""

from itertools import combinations, count
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import agents, domain, export, search, tour


def graph(n, seed=4210, high=10000):
    rng = Random(seed)
    d = [[0] * n for _ in range(n)]
    for i, j in combinations(range(n), 2):
        d[i][j] = d[j][i] = rng.randint(1, high)
    return tour.Tour(tuple(tuple(row) for row in d))


def cycle_edges(route):
    return {tuple(sorted((route[i - 1], j))) for i, j in enumerate(route)}


def reference(d):
    """Full edge sort with independent component labels and degree counters."""
    n = len(d)
    rows = sorted(sorted(d[i])[8] for i in range(0, n, max(1, n // 8)))
    cap = rows[len(rows) // 2]
    credit = []
    for row in d:
        kept = sorted(w for w in row if 0 < w <= cap)
        credit.append(sum(kept[1:4]) // 3 if len(kept) >= 4 else cap)
    order = sorted(
        (d[i][j] > cap, d[i][j] - credit[i] - credit[j], i, j)
        for i, j in combinations(range(n), 2)
    )
    if not n <= sum(not skipped for skipped, *_ in order) <= 10 * n:
        return None
    parts = list(range(n))
    degree = [0] * n
    edges = set()
    for _, _, i, j in order:
        a, b = parts[i], parts[j]
        if a != b and degree[i] < 2 and degree[j] < 2:
            degree[i] += 1
            degree[j] += 1
            edges.add((i, j))
            parts = [a if v == b else v for v in parts]
    tips = tuple(i for i, v in enumerate(degree) if v == 1)
    assert len(tips) == 2
    edges.add(tips)
    return edges


class FastJoinTests(TestCase):
    def test_two_pass_chain_agrees_with_a_full_two_tier_sort(self):
        checks = 0
        for n in (19, 32, 46, 80, 128):
            for seed in range(7):
                c = graph(n, seed, 20 if seed % 2 else 10**9)
                expected = reference(c.distances)
                if expected is None:
                    continue
                with patch.object(tour, "_edge_polish", lambda d, x, k: x):
                    chain = tour.construct(c, "fast_join")
                self.assertEqual(cycle_edges(chain), expected)
                value = tour.length(c, chain)
                route = tour.construct(c, "fast_join")
                self.assertLessEqual(tour.length(c, route), value)
                self.assertNotIn("_near", vars(c))
                self.assertNotIn("_twice_bound", vars(c))
                checks += 1
        self.assertGreaterEqual(checks, 29)

    def test_merge_disconnected_groups_and_replay_at_a_different_size(self):
        n = 60
        d = tuple(
            tuple(0 if i == j else 1 if i // 15 == j // 15 else 500 for j in range(n))
            for i in range(n)
        )
        c = tour.Tour(d)
        with patch.object(tour, "_join", wraps=tour._join) as join:
            route = tour.construct(c, "fast_join")
        self.assertEqual(join.call_count, 2)
        self.assertEqual(tour.length(c, route), 56 + 4 * 500)
        plan = agents.Program("fast_join")
        self.assertEqual(plan.replay(c), route)
        for n in (3, 10, 18, 47, 128):
            c = graph(n, high=1)
            self.assertEqual(plan.replay(c), tour.construct(c, "quick_path"))

    def test_quick_start_under_a_deadline_stays_replayable(self):
        tasks = (domain.Task("north", graph(64)), domain.Task("south", graph(64, 71)))
        run = search.run(
            tasks, None, mode="learned", budget=2, time_ms=1.2, clock=count(0, 1000).__next__
        )
        self.assertEqual([e["operation"] for e in run.trace], ["fast_join"] * 2)
        self.assertTrue(all(e["bound_used"] == "unit_edges" for e in run.trace))
        for state in run.states:
            self.assertNotIn("_near", vars(state.case))
            self.assertNotIn("_twice_bound", vars(state.case))
        self.assertIn("fast_join", export.render(run.checked()))

    def test_late_join_cannot_replace_a_solution(self):
        c = graph(65)
        state = agents.State(domain.Task("road", c), None)
        judge = search.Judge()
        judge.trial(state, agents.Proposal("coverage", "nearest", False, 0), None, lambda: 1)
        old = state.solution, state.best, state.program
        proposal = agents.Proposal("coverage", "fast_join", False, 0)
        event = judge.trial(state, proposal, 2, iter((1, 3)).__next__)
        self.assertEqual(event["verdict"], "late")
        self.assertEqual((state.solution, state.best, state.program), old)

    def test_reserve_first_pass_before_committing_to_join(self):
        tasks = tuple(domain.Task(str(j), graph(64, j)) for j in range(9))
        with patch.object(tour, "_fast_join", side_effect=AssertionError):
            result = search.run(
                tasks, None, mode="learned", budget=9, time_ms=1, clock=count(0, 1000).__next__
            ).checked()
        self.assertEqual(len(result.trace), len(tasks))
        self.assertTrue(all(s.best is not None for s in result.states))

    def test_short_schedule_guard_catches_expensive_subset_fills(self):
        from optiagent import pacing, scheduling

        c = scheduling.Instance(27, tuple(2108 + j for j in range(111)))
        state = agents.State(domain.Task("job", c), None, use_counts=True)
        timer = pacing.Pace([state], 3_400_000)
        action = timer.propose(state, 3_400_000, lambda: 0)
        self.assertEqual(action.operation, "pair_balance")
        self.assertFalse(state.use_counts)
        row = search.Judge().trial(state, action, None, lambda: 0)
        self.assertEqual(row["verdict"], "accepted")
        self.assertEqual(state.solution, scheduling.balanced_start(c))
        self.assertEqual(state.solution, state.program.replay(c))
        self.assertNotIn("load_proof", row)

    def test_shorter_deadline_keeps_the_cheaper_schedule(self):
        from optiagent import scheduling

        c = scheduling.Instance(27, tuple(2108 + j for j in range(111)))
        task = domain.Task("job", c)
        for ms, expected in (
            (0.5, "quick_balance"),
            (3.4, "pair_balance"),
            (20, "partition_fit"),
        ):
            run = search.run(
                (task,),
                None,
                mode="learned",
                budget=1,
                time_ms=ms,
                clock=count(0, 1000).__next__,
            ).checked()
            self.assertEqual(run.trace[0]["operation"], expected)
            self.assertIn(expected, export.render(run))
