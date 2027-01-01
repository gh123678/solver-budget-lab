"""Select a different start once, after a failed repair with sufficient budget."""

from itertools import combinations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation, export, pacing, search, tour
from optiagent.scenarios import scenario


def example():
    return scenario("probe", 0, "balanced")[2]


def stalled():
    return search.run((example(),), None, mode="learned", budget=2).checked().states[0]


def reference(d):
    """Farthest city and cheapest gap by exhaustive route length."""
    cycle = [0]
    left = set(range(1, len(d)))

    def length(p):
        return sum(d[p[i - 1]][v] for i, v in enumerate(p))

    while left:
        city = max(sorted(left), key=lambda i: min(d[i][j] for j in cycle))
        candidates = [cycle[:k] + [city] + cycle[k:] for k in range(1, len(cycle) + 1)]
        cycle = min(candidates, key=length)
        left.remove(city)
    return tuple(cycle)


class RestartTests(TestCase):
    def test_gap_and_city_ties(self):
        rng = Random(1827)
        for n in (3, 7, 19, 31):
            for high in (1, 2, 5, 10**9):
                d = [[0] * n for _ in range(n)]
                for i, j in combinations(range(n), 2):
                    d[j][i] = d[i][j] = rng.randint(1, high)
                case = tour.Tour(tuple(map(tuple, d)))
                self.assertEqual(tour.construct(case, "farthest_insert"), reference(d))

    def test_complete_restart_costs_a_single_trial_and_replaces_the_program(self):
        task = example()
        start = stalled()
        self.assertEqual(start.best, 26413)
        self.assertEqual(
            tour.length(task.case, tour.construct(task.case, "farthest_insert")), 27253
        )
        self.assertEqual(allocation.next_action(start).operation, "spread_path")
        with patch.object(tour, "_farthest", wraps=tour._farthest) as ran:
            r = search.run((task,), None, mode="learned", budget=3)
            self.assertEqual(ran.call_count, 1)
        self.assertEqual(
            [e["operation"] for e in r.trace], ["cross_path", "cross_links", "spread_path"]
        )
        self.assertEqual(r.trace[-1]["actor"], "restart")
        self.assertEqual(r.states[0].best, 26149)
        self.assertEqual(r.states[0].program.edits, ())
        self.assertIn("spread_path", export.render(r.checked()))

    def test_unprofitable_restart_keeps_previous_recipe_and_skips_duplicate(self):
        task = scenario("probe", 1, "balanced")[5]
        state = search.run((task,), None, mode="learned", budget=2).checked().states[0]
        before = state.best, state.program, state.solution
        run = search.run((task,), None, mode="learned", budget=24).checked()
        ops = [e["operation"] for e in run.trace]
        self.assertEqual(ops.count("spread_path"), 1)
        self.assertNotIn("farthest_insert", ops)
        self.assertEqual(run.trace[2]["verdict"], "unchanged")
        self.assertEqual(
            before, (run.states[0].best, run.states[0].program, run.states[0].solution)
        )

    def test_no_alternate_start_on_irregular_map(self):
        task = scenario("probe", 1, "balanced")[1]
        self.assertGreater(task.case._violations, 0)
        run = search.run((task,), None, mode="learned", budget=15).checked()
        ops = [e["operation"] for e in run.trace]
        self.assertNotIn("spread_path", ops)
        self.assertIn("farthest_insert", ops)

    def test_late_or_rejected_restart_provides_no_measurements(self):
        for late in (False, True):
            state = stalled()
            before = state.best, state.program, state.solution
            effect = tour.construct if late else ValueError
            with patch.object(tour, "construct", side_effect=effect):
                note = search.Judge(feedback=True).trial(
                    state,
                    allocation.next_action(state),
                    4,
                    iter((1, 5 if late else 3)).__next__,
                )
            self.assertEqual(note["verdict"], "late" if late else "rejected")
            self.assertEqual(before, (state.best, state.program, state.solution))
            self.assertNotIn("checked_groups", note)
            self.assertNotIn("bridge_moves", note)
            self.assertFalse(any(allocation._trace_features(state)))
            self.assertEqual(allocation.next_action(state).operation, "two_opt")

    def test_time_pressure_uses_the_regular_edit_or_defers(self):
        state = stalled()
        controller = pacing.Pace([state])
        controller.samples = 1
        cheap = pacing.repair_ns(state.case, "two_opt")
        full = pacing.repair_ns(state.case, "spread_path")
        self.assertLess(cheap, full)
        for ns, expected in ((0, None), (cheap, "two_opt"), (full, "spread_path")):
            p = controller.propose(state, ns + 33000, lambda: 0)
            self.assertEqual(p.operation if p else None, expected)
        self.assertNotIn("spread_path", state.tried)

    def test_status_uses_only_existing_measurements(self):
        state = stalled()
        with patch.object(tour, "_farthest", side_effect=AssertionError):
            x = allocation.features(state, feedback=True, detailed=True)
            self.assertEqual(x[-1], 1)
            self.assertEqual(allocation.next_action(state).operation, "spread_path")
            self.assertEqual(
                allocation.next_action(state, allow_spread=False).operation, "two_opt"
            )

    def test_exported_restart_remains_a_cycle_at_other_sizes(self):
        recipe = (
            search.run((example(),), None, mode="learned", budget=3).checked().states[0].program
        )
        for n in (3, 6, 15, 18, 19, 45, 128):
            case = tour.Tour(tuple(tuple(abs(i - j) for i in range(n)) for j in range(n)))
            result = recipe.replay(case)
            self.assertGreaterEqual(tour.length(case, result), case.lower_bound)
