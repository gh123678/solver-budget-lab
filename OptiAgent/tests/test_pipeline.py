"""End-to-end tests for the public runner, controls and evaluation protocol."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from optiagent import advisor, domain, evaluate, model, search
from optiagent.__main__ import main, read_batch
from optiagent.agents import STATIC


class WorkflowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = model.read_model()

    def test_equal_first_pass_and_identical_inputs(self):
        report = evaluate.benchmark(self.model, count=3, budget=9)
        for row in report["records"]:
            forecasts = row["runs"]["A"]["values"]
            for k in search.MODES[1:]:
                self.assertEqual(forecasts, row["runs"][k]["values"])
            for case in row["runs"].values():
                self.assertEqual(case["attempts"], 9)
                self.assertEqual(case["edits"], 0)
        self.assertEqual(report["cases"], 27)

    def test_all_policies_run_before_oracle_and_no_credit_for_missing(self):
        order = []

        def tracked(*args, **kwargs):
            order.append(kwargs["mode"])
            return search.run(*args, **kwargs)

        def oracle(case):
            self.assertCountEqual(order, search.STRATEGIES)
            return evaluate.reference_original(case)

        with (
            patch.object(evaluate, "run", side_effect=tracked),
            patch.object(evaluate, "reference_original", evaluate.reference, create=True),
            patch.object(evaluate, "reference", side_effect=oracle),
        ):
            report = evaluate.benchmark(self.model, count=1, budget=3)
        for result in report["summary"].values():
            self.assertEqual(result["feasible"], 3)
            self.assertLessEqual(result["mean"], 33.333334)
        for k in domain.FAMILIES:
            case = domain.synthetic(k, "dev", 0)
            self.assertCountEqual(STATIC[k], domain.library(case).methods(case))

    def test_duplicate_case_blocks_benchmark(self):
        tasks = domain.batch("dev", 0)
        with patch.object(evaluate, "batch", return_value=tasks):
            with self.assertRaises(ValueError):
                evaluate.benchmark(self.model, count=2)
        with patch.object(evaluate, "batch", return_value=domain.batch("train", 0)):
            with self.assertRaises(ValueError):
                evaluate.benchmark(self.model, count=1)

    def test_adviser_tokens_and_timeout_per_run(self):
        instance = advisor.LocalAdvisor(8080)

        def reply(client, body):
            self.assertLessEqual(client.timeout, 1.0)
            return {
                "choices": [{"message": {"content": '{"choice":0}'}}],
                "usage": {"total_tokens": 8},
            }

        with patch.object(advisor.LocalAdvisor, "_post", reply):
            for _ in range(2):
                r = search.run(
                    domain.batch("sample", 0),
                    self.model,
                    advisor=instance,
                    time_ms=1000,
                    call_limit=1,
                )
                self.assertEqual(r.advisor_stats, dict(calls=1, fallbacks=0, tokens=8))
        self.assertEqual(instance.tokens, 16)
        self.assertEqual(instance.timeout, 3)

    def test_partial_replay_is_rejected(self):
        run = search.run(domain.batch("sample", 0), self.model)
        run.states[0].program = None
        with self.assertRaises(ValueError):
            run.record()

    def test_output_review_and_no_overwrite(self):
        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            loc = Path(tmp)
            src = loc / "set.json"
            raw = '{"tasks":[{"name":"work","case":{"jobs":[8,7,6,5,4],"machines":2}}]}'
            src.write_text(raw, encoding="utf-8-sig")
            result = loc / "trace.json"
            script = loc / "solver.py"
            args = ["solve", str(src), "--out", str(result), "--emit", str(script)]
            self.assertEqual(main(args), 0)
            self.assertEqual(json.loads(result.read_bytes())["results"][0]["objective"], 15)
            self.assertIn("def solve(", script.read_text(encoding="utf-8"))
            before = script.read_bytes(), result.read_bytes()
            with self.assertRaises(SystemExit):
                main(args)
            self.assertEqual(before, (script.read_bytes(), result.read_bytes()))
            src.write_text('{"tasks":[],"tasks":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_batch(src)

    def test_short_budget_returns_partial_without_export(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "solve.py"
            self.assertEqual(main(["demo", "--budget", "1", "--emit", str(path)]), 2)
            self.assertFalse(path.exists())
