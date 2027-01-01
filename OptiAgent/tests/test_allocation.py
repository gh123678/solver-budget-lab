"""Causal controller tests, including exact replay of offline alternatives."""

import io
import json
import math
from contextlib import redirect_stdout
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from optiagent import allocation as al
from optiagent import domain, evaluate, experiment, learning, model, search
from optiagent.__main__ import main
from optiagent.scenarios import scenario


class AllocationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = scenario("probe", 19)
        cls.traces = tuple(learning.observe(t) for t in cls.tasks)
        cls.policy = learning.fit([cls.traces], horizon=3)
        cls.legacy = model.read_model()

    def live(self, tasks, mode, budget, **kw):
        return search.run(
            tasks,
            None,
            mode=mode,
            budget=budget,
            allocator=self.policy if mode == "learned" else None,
            **kw,
        ).checked()

    def test_equal_action_stream_and_no_forecast_or_oracle(self):
        with (
            patch.object(search, "predict", side_effect=AssertionError),
            patch.object(evaluate, "reference", side_effect=AssertionError),
        ):
            for task in self.tasks:
                runs = [self.live((task,), tag, 13) for tag in al.ALLOCATORS]

                def path(answer):
                    return [(x["operation"], x["step"], x["best"]) for x in answer.trace]

                for other in runs[1:]:
                    self.assertEqual(path(other), path(runs[0]))

    def test_exact_prefix_simulation_matches_individual_runs(self):
        # Replay is permitted for offline development only.
        for group in experiment.GROUPS:
            tasks = scenario("probe", 14, group)
            paths = tuple(learning.observe(t) for t in tasks)
            bound = learning.ceiling(paths)
            first = [s.best for s in self.live(tasks, "focus", 9).states]
            for m in al.ALLOCATORS:
                predicted = learning.replay(paths, m, self.policy)
                full = self.live(tasks, m, 21)
                values, _ = experiment._prefixes(
                    tasks, m, None, self.policy if m == "learned" else None
                )
                for k, budget in enumerate(experiment.BUDGETS):
                    out = self.live(tasks, m, budget)
                    self.assertEqual(values[k], [s.best for s in out.states])
                    self.assertEqual(len(out.trace), min(budget, len(full.trace)))
                    self.assertEqual(
                        [v["task"] for v in out.trace], [v["task"] for v in full.trace[:budget]]
                    )
                    gain = sum(
                        math.log(s.best / x) * (1 if t.kind == "knapsack" else -1)
                        for s, x, t in zip(out.states, first, paths, strict=True)
                    )
                    self.assertAlmostEqual(gain, predicted[k], places=11)
                    self.assertLessEqual(gain, bound[k] + 1e-10)

    def test_dynamic_program_compared_with_exhaustion_including_plateaus(self):
        paths = [
            learning.Stream("tour", "", (), gains, len(gains) + 1)
            for gains in ((0.0, 0.5, 0.1), (0.1, 0.08), (), (0.12, 0.09, 0.1))
        ]
        slots = tuple(range(10))
        expected = []
        for b in slots:
            scores = [
                sum(sum(t.rewards[:n]) for t, n in zip(paths, counts, strict=True))
                for counts in product(*(range(len(t.rewards) + 1) for t in paths))
                if sum(counts) <= b
            ]
            expected.append(max(scores))
        for actual, target in zip(learning.ceiling(paths, slots), expected, strict=True):
            self.assertAlmostEqual(actual, target, places=12)

    def test_features_are_causal_and_independent_of_names(self):
        s = search.State(self.tasks[0], None)
        judge = search.Judge()
        for i in range(3):
            action = al.next_action(s)
            if not action:
                break
            judge.trial(s, action, None, lambda: 0)
            x = al.features(s)
            self.assertEqual(len(x), len(al.FIELDS))
            self.assertEqual(x[1], i + 1)
            old = s.history[i - 1]["best"] if i else s.best
            self.assertAlmostEqual(x[3], abs(s.best - old) / old)
            self.assertEqual(x[:6], al.features(s, structure=False))
        remapped = tuple(domain.Task(str(i), t.case) for i, t in enumerate(self.tasks))
        for tag in al.ALLOCATORS:
            left = self.live(self.tasks, tag, 24)
            right = self.live(remapped, tag, 24)
            self.assertEqual(
                [s.program for s in left.states], [s.program for s in right.states]
            )

    def test_time_coverage_and_invalid_proposals_consume_budget(self):
        for mode in al.ALLOCATORS:
            fast = self.live(self.tasks, mode, 9, time_ms=0.001, clock=lambda: 0)
            self.assertTrue(all(row["actor"] == "coverage" for row in fast.trace))
            self.assertTrue(all(s.best for s in fast.states))
            task = next(t for t in self.tasks if domain.family(t.case) == "tour")
            api = domain.library(task.case)
            original = api.construct

            def fail_once(case, method, original=original, **kwargs):
                if method in ("savings", "priced_path", "cross_path"):
                    return ()
                return original(case, method, **kwargs)

            with patch.object(api, "construct", side_effect=fail_once):
                r = self.live((task,), mode, 2)
            self.assertEqual([x["verdict"] for x in r.trace], ["rejected", "accepted"])

    def test_new_controls_do_not_steal_the_advisor_or_custom_policy(self):
        with self.assertRaises(ValueError):
            self.live(self.tasks, "learned", 12, advisor=object())
        with self.assertRaises(ValueError):
            search.run(self.tasks, self.legacy, mode="D", allocator=self.policy)

    def test_training_only_and_duplicate_exclusion(self):
        with self.assertRaises(ValueError):
            learning.fit([self.traces, self.traces])
        with (
            patch.object(evaluate, "batch", return_value=self.tasks),
            self.assertRaises(ValueError),
        ):
            evaluate.benchmark(self.legacy, count=1, allocator=self.policy)
        with patch.object(learning, "features", wraps=al.features) as tracked:
            observed = learning.observe(self.tasks[0])
            self.assertEqual(len(observed.rewards), tracked.call_count)
        with self.assertRaises(ValueError):
            learning.fit([self.traces], horizon=0)

    def test_corrupt_and_nonfinite_models_refused(self):
        for field, invalid in (
            ("format", 1),
            ("fields", []),
            ("depth", True),
            ("horizon", 0),
            ("training_ids", [1]),
            ("training_ids", ["a" * 64] * 2),
            ("trees", None),
        ):
            with self.assertRaises(ValueError):
                al.validate({**self.policy, field: invalid})
        for invalid in (
            [True, 0.2, 0, 0],
            [1, 1, -0.1, 0.3],
            [len(al.FIELDS), 1, 0, 0],
            math.nan,
            math.inf,
            True,
            {},
            None,
        ):
            broken = deepcopy(self.policy)
            broken["trees"]["tour"] = invalid
            with self.assertRaises(ValueError):
                al.validate(broken)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "allocator.json"
            p.write_text('{"x":0,"x":2}', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                al.read_allocator(p)
            p.write_bytes(b" " * 2_000_001)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                al.read_allocator(p)

    def test_custom_model_cli_and_extended_exact_benchmark(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            base = Path(tmp)
            path = base / "allocator.json"
            path.write_text(al.canonical(self.policy), encoding="utf8")
            for cmd in ("demo", "bench"):
                out = base / (cmd + ".json")
                args = [cmd, "--allocator", str(path), "--out", str(out)]
                if cmd == "bench":
                    args += ["--batches", "2"]
                self.assertEqual(main(args), 0)
                answer = json.loads(out.read_bytes())
                self.assertEqual(answer["allocator_id"], al.digest(self.policy))
                if cmd == "demo":
                    self.assertEqual(answer["mode"], "learned")
                else:
                    self.assertEqual(set(answer["summary"]), set(search.RUN_MODES))
                    self.assertTrue(
                        all(x["feasible"] == 18 for x in answer["summary"].values())
                    )
