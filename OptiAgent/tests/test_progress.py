"""New trace columns are derived from paid work only. Older policies retain their inputs."""

from copy import deepcopy
from itertools import count
from math import exp, log
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation as al
from optiagent import comparison, experiment, learning, ranking, search, tour
from optiagent.scenarios import scenario


def policy(*, extended=True):
    base = al.base_allocator()
    leaf = [len(al.RANK_FIELDS) + 2, 1.0, -0.3, 0.8] if extended else [16, 0.001, -0.2, 0.7]
    return al.validate(
        {
            **base,
            "format": al.PROGRESS_FORMAT if extended else al.RANK_FORMAT,
            "fields": list(al.EXTENDED_FIELDS if extended else al.RANK_FIELDS),
            "layers": {k: [leaf] for k in base["trees"]},
        }
    )


def cases():
    return scenario("probe", 141, "balanced")


class ProgressTests(TestCase):
    def test_progress_is_read_only_without_a_probe(self):
        task = cases()[3]
        m = policy()
        state = search.run((task,), None, mode="learned", allocator=m, budget=1).states[0]
        before = deepcopy(state.history)
        with (
            patch.object(tour, "construct", side_effect=AssertionError),
            patch.object(tour, "improve", side_effect=AssertionError),
            patch.object(tour, "_cut_table", side_effect=AssertionError),
        ):
            old = al.features(state, feedback=True)
            x = al.features(state, feedback=True, detailed=True)
            self.assertEqual(x, (*old, 2, 0, 2, 1, 0, 2, 0))
            base = al.priority("learned", "tour", x, m, prior_only=True)
            self.assertAlmostEqual(
                al.priority("learned", "tour", x, m), base * exp(0.8 * al.RATE)
            )
        self.assertEqual(state.history, before)

    def test_old_models_keep_their_positions(self):
        previous = policy(extended=False)
        new = policy()
        z = (0.05, 1, 0, 0.0, 0.0, 30, 0.1, 0.3, 0.5, 0, 0, 0, 2, 1, 0.03, 0.4)
        x = (*z, 3, 0, 1, 0, 1, 0, 0)
        base = al.priority("learned", "tour", z, al.base_allocator())
        self.assertEqual(al.rank_inputs(x, base), (*z, base, *x[len(z) :]))
        self.assertEqual(
            al.priority("learned", "tour", x, previous),
            al.priority("learned", "tour", z, previous),
        )
        with self.assertRaisesRegex(ValueError, "feedback"):
            al.priority("learned", "tour", z, new)
        for fields in (list(al.RANK_FIELDS), list(reversed(al.EXTENDED_FIELDS))):
            with self.assertRaises(ValueError):
                al.validate({**new, "fields": fields})
        with self.assertRaises(ValueError):
            al.validate(
                {
                    **new,
                    "layers": {**new["layers"], "tour": [[len(al.EXTENDED_FIELDS), 1, 0, 1]]},
                }
            )
        with self.assertRaises(ValueError):
            al.validate({**new, "format": al.RANK_FORMAT})

    def test_training_and_live_search_put_prior_score_in_the_same_column(self):
        m = policy()
        paths = tuple(learning.observe(t) for t in cases())
        self.assertTrue(
            all(len(x) == len(al.PROGRESS_FIELDS) for p in paths for x in p.observations)
        )
        data = ranking.prepare([paths], al.base_allocator())
        flat = [x for p in paths for x in p.observations]
        for x, score, info in zip(flat, data.prior, data.inputs, strict=True):
            self.assertEqual(info, al.rank_inputs(x, score))
        fitted = ranking.fit(data)
        self.assertTrue(al.has_progress(fitted))
        self.assertTrue(al.has_ranking(fitted))
        short = learning.Stream(
            "tour", al.digest("short measurements"), (tuple(flat[0][:16]),), (0.05,), 2
        )
        with self.assertRaisesRegex(ValueError, "feedback"):
            ranking.prepare([(*paths, short)], al.base_allocator())
        self.assertEqual(m["fields"], fitted["fields"])

    def test_no_measurements_on_unrelated_tasks(self):
        paths = [learning.observe(t) for t in scenario("probe", 1, "structured")]
        self.assertEqual(
            {p.kind for p in paths if p.observations}, {"knapsack", "schedule", "tour"}
        )
        for path in paths:
            if path.kind != "tour":
                self.assertTrue(
                    all(not any(x[len(al.FEEDBACK_FIELDS) :]) for x in path.observations)
                )

    def test_both_policy_formats_play_independently_in_either_order(self):
        tasks = cases()
        choices = [policy(), policy(extended=False), al.base_allocator()]
        game = comparison.Comparison(tasks)
        for m in (*choices, *reversed(choices)):
            expected = experiment._solve(tasks, "learned", None, m)
            self.assertEqual(game.play("learned", m, 21), expected)
        with patch.object(al, "_trace_features", side_effect=AssertionError):
            search.run(tasks, None, mode="learned", allocator=choices[1], budget=18).checked()
            search.run(
                tasks,
                None,
                mode="learned",
                allocator=choices[0],
                budget=18,
                time_ms=0.2,
                clock=count(0, 100).__next__,
            ).checked()

    def test_actual_traces_are_prefixes_and_match_measured_streams(self):
        m = policy()
        for group in ("shifted", "single", "structured", "noisy", "balanced"):
            tasks = scenario("probe", 241, group)
            streams = [learning.observe(t) for t in deepcopy(tasks)]
            first = search.run(
                deepcopy(tasks), None, mode="learned", budget=9, allocator=m
            ).checked()
            whole = experiment._solve(tasks, "learned", None, m)
            estimates = learning.replay(streams, "learned", m)
            for budget, expected in zip(experiment.BUDGETS, estimates, strict=True):
                result = search.run(
                    deepcopy(tasks), None, mode="learned", budget=budget, allocator=m
                ).checked()
                self.assertEqual(
                    [(e["task"], e["operation"], e["step"], e["best"]) for e in result.trace],
                    [(e.task, e.operation, e.step, e.best) for e in whole[:budget]],
                )
                score = sum(
                    log(s.best / f.best) * (1 if p.kind == "knapsack" else -1)
                    for s, f, p in zip(result.states, first.states, streams, strict=True)
                )
                self.assertAlmostEqual(score, expected, places=10)
