"""Check the timing, provenance, numerical model and effects of ranking feedback."""

from copy import deepcopy
from itertools import count
from math import exp, inf, log, nan
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation as al
from optiagent import domain, experiment, learning, ranking, search, tour
from optiagent.scenarios import scenario


def fixed_prior():
    return al.validate(
        {
            "format": "optia-gain-1",
            "fields": list(al.FIELDS),
            "depth": 12,
            "horizon": 1,
            "trees": {k: 0.01 for k in domain.FAMILIES},
            "training_ids": [al.digest("earlier training")],
        }
    )


def synthetic(index, outcome):
    x = (0.2, 1, 0, 0.0, 0.0, 30, 0.1, 0.2, 1.0, 0, 0, 0, outcome, 0, 0, 0)
    return learning.Stream("tour", al.digest((index, outcome)), (x,), (0.05 * outcome,), 2)


def differentiate():
    # Two identical initial scores. A progress feature separates the labels.
    rows = [[synthetic(i, 0), synthetic(i, 1)] for i in range(64)]
    return ranking.prepare(rows, fixed_prior())


def network():
    prior = al.base_allocator()
    return al.validate(
        {
            **prior,
            "format": al.RANK_FORMAT,
            "fields": list(al.RANK_FIELDS),
            "layers": {
                k: [[12, 0.5, -0.9, 0.7], [16, 0.001, -0.8, 0.2]] for k in domain.FAMILIES
            },
        }
    )


class PairwiseTests(TestCase):
    def test_first_option_competes_against_each_available_alternative(self):
        choices = list(ranking._contests([[[0, 1], [2, 3], [4]]], [0.5, 0.5, 0.5, 0.6, 0.5]))
        # The same score favours fewer visits and then lower input index.
        self.assertEqual(choices, [(0, 0, [2, 4]), (1, 2, [1, 4]), (2, 3, [1, 4]), (3, 4, [1])])
        self.assertEqual(list(ranking._contests([[[], [0, 1]]], [1, 1])), [])

    def test_relative_gradient_checked_independently(self):
        y = [0.02, 0.09]
        for z in ((0.03, 0.02), (0.075, 0.075), (0.8, 0.002)):
            g, w = ranking._weights([[[0], [1]]], y, z, True)

            def loss(dx, z=z):
                x = z[0] * exp(dx)
                return -y[0] * log(x / (x + z[1])) - y[1] * log(z[1] / (x + z[1]))

            delta = 1e-5
            self.assertAlmostEqual(g[0], (loss(-delta) - loss(delta)) / (2 * delta), places=8)
            self.assertAlmostEqual(sum(g), 0)
            self.assertEqual(w[0], w[1])
            self.assertGreater(w[0], 0)
        self.assertEqual(
            ranking._weights([[[0], [1]]], [0.0, 0.0], [0.0, 0.0], True)[0], [0.0, 0.0]
        )

    def test_balanced_signed_residuals_can_split_even_at_zero_mean(self):
        data = differentiate()
        via_pairs = ranking.fit(data, horizon=1)
        via_visits = ranking.fit(data, pairwise=False)
        for policy in (via_pairs, via_visits):
            self.assertEqual(policy["trees"], fixed_prior()["trees"])
            self.assertEqual(len(policy["training_ids"]), 129)
            self.assertEqual(policy["layers"]["knapsack"], [0.0] * 6)

            def rank(v, policy=policy):
                return al.priority("learned", "tour", synthetic(0, v).observations[0], policy)

            self.assertGreater(rank(1), rank(0))
        self.assertEqual(via_pairs, ranking.fit(data, horizon=1))
        self.assertNotEqual(via_pairs["layers"], via_visits["layers"])

    def test_empty_states_and_bad_inputs(self):
        base = fixed_prior()
        row = synthetic(0, 1)
        empty = learning.Stream("tour", al.digest("solved"), (), (), 1)
        model = ranking.fit(ranking.prepare([[empty]], base))
        self.assertTrue(all(not any(v) for v in model["layers"].values()))
        bad = [
            (row, row),
            (learning.Stream("tour", base["training_ids"][0], (), (), 1),),
            (learning.Stream("tour", row.case_id, ((1.0, 1.0),), (0.1,), 2),),
            (learning.Stream("tour", row.case_id, row.observations, (nan,), 2),),
            (learning.Stream("tour", row.case_id, row.observations, (), 2),),
        ]
        for batch in bad:
            with self.assertRaises(ValueError):
                ranking.prepare([batch], base)
        with self.assertRaises(ValueError):
            ranking.prepare([[row]], network())
        for option in ({"horizon": True}, {"horizon": 0}, {"depth": 7}, {"pairwise": 1}):
            with self.assertRaises(ValueError):
                ranking.fit(differentiate(), **option)

    def test_late_or_rejected_trials_cannot_supply_feedback(self):
        task = route_task()
        judge = search.Judge(feedback=True)
        for late in (False, True):
            s = search.State(task, None, use_counts=True)
            with patch.object(
                tour, "construct", side_effect=tour.construct if late else ValueError
            ):
                event = judge.trial(
                    s, al.next_action(s), 1, iter([0, 2 if late else 1]).__next__
                )
            self.assertEqual(event["verdict"], "late" if late else "rejected")
            self.assertIsNone(s.solution)
            for key in ("link_moves", "simple_moves"):
                self.assertNotIn(key, event)
                self.assertNotIn(key, s.history[-1])

    def test_corrected_model_rejects_oversized_or_ill_typed_layers(self):
        model = network()
        deep = 0.0
        for _ in range(5):
            deep = [0, 0.0, deep, 0.0]
        for layer in (
            deep,
            [17, 1, 0, 0],
            [-1, 0.0, 0.0, 0.0],
            [0, inf, 0.0, 0.0],
            [0, -0.01, 0.0, 0.0],
            [0, 1.0, True, 0.0],
            True,
            nan,
            inf,
            -3.01,
            3.01,
        ):
            bad = {**model, "layers": {k: [layer] for k in domain.FAMILIES}}
            with self.assertRaises(ValueError):
                al.validate(bad)
        for invalid in (
            {},
            {"tour": []},
            {k: [0] * 9 for k in domain.FAMILIES},
            {**model["layers"], "tour": [0]},
        ):
            with self.assertRaises(ValueError):
                al.validate({**model, "layers": invalid})
        with self.assertRaises(ValueError):
            al.validate({**model, "trees": {**model["trees"], "tour": [12, 1, 0, 0]}})
        x = synthetic(1, 1).observations[0][:12]
        with self.assertRaisesRegex(ValueError, "feedback"):
            al.priority("learned", "tour", x, model)
        self.assertEqual(
            al.priority("learned", "tour", x, model, prior_only=True),
            al.priority("learned", "tour", x, al.base_allocator()),
        )


def route_task():
    return next(t for t in scenario("probe", 33, "shifted") if domain.family(t.case) == "tour")


class FeedbackTests(TestCase):
    def test_no_extra_candidate_when_observing_a_paid_start(self):
        task = route_task()
        with (
            patch.object(tour, "_nearby", wraps=tour._nearby) as nearby,
            patch.object(tour, "_three_link_repair", wraps=tour._three_link_repair) as repairs,
        ):
            result = search.run((task,), None, mode="learned", budget=1, allocator=network())
            self.assertEqual(nearby.call_count, 1)
            x = al.features(result.states[0], feedback=True)
            self.assertEqual(len(x), len(al.FEEDBACK_FIELDS))
            self.assertEqual(x[12], result.trace[0]["link_moves"])
            self.assertLessEqual(x[12], repairs.call_count)
            trials = repairs.call_count
            self.assertEqual(x[13], result.trace[0]["simple_moves"])
            self.assertTrue(0 <= x[13] <= 9)
            self.assertLessEqual(x[12] + x[13], 9)
            path = result.states[0].solution
            d = task.case.distances
            excess = max(
                2 * d[v][path[i - 1]] - sorted(d[v])[2] - sorted(d[path[i - 1]])[2]
                for i, v in enumerate(path)
            )
            self.assertEqual(x[15], max(0, excess) / (2 * result.states[0].best))
            self.assertEqual(trials, repairs.call_count)
            self.assertEqual(nearby.call_count, 1)
        result.checked()

    def test_ranking_uses_only_the_fixed_prior_in_a_rushed_batch(self):
        tasks = scenario("probe", 51, "shifted")
        with (
            patch.object(al, "adjust", side_effect=AssertionError),
            patch.object(al, "_feedback", side_effect=AssertionError),
        ):
            r = search.run(
                tasks,
                None,
                mode="learned",
                time_ms=0.2,
                budget=18,
                allocator=network(),
                clock=count(0, 200).__next__,
            ).checked()
        self.assertGreater(len(r.trace), len(tasks))
        self.assertFalse(any("simple_moves" in row for row in r.trace))

    def test_ranking_prefixes_match_independent_online_solves(self):
        model = network()
        for group in experiment.GROUPS:
            tasks = scenario("probe", 93, group)
            paths = [learning.observe(t) for t in deepcopy(tasks)]
            v = learning.replay(paths, "learned", model)
            first = search.run(
                deepcopy(tasks), None, mode="learned", budget=9, allocator=model
            ).checked()
            for b, expected in zip(experiment.BUDGETS, v, strict=True):
                full = search.run(
                    deepcopy(tasks), None, mode="learned", budget=b, allocator=model
                ).checked()
                gain = sum(
                    log(s.best / o.best) * (1 if t.kind == "knapsack" else -1)
                    for s, o, t in zip(full.states, first.states, paths, strict=True)
                )
                self.assertAlmostEqual(gain, expected, places=11)

    def test_one_task_gets_the_same_operations_for_different_priorities(self):
        t = route_task()

        def path(policy):
            r = search.run(
                (deepcopy(t),), None, mode="learned", budget=14, allocator=policy
            ).checked()
            return [(x["operation"], x["best"], x["verdict"]) for x in r.trace]

        self.assertEqual(path(network()), path(al.base_allocator()))
