"""Run actual exported files in fresh interpreters."""

import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns
from unittest import TestCase

from optiagent.agents import Program, Proposal
from optiagent.domain import parse_batch
from optiagent.export import render
from optiagent.search import Judge, run


class ExportTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.raw = {
            "tasks": [
                {"name": "x' + str(1 / 0) + '", "case": {"machines": 2, "jobs": [3, 2, 6, 5]}},
                {
                    "name": '包"); raise SystemExit(5) #',
                    "case": {
                        "capacity": 12,
                        "items": [[8, 11], [6, 8], [10, 2], [5, 8], [9, 10], [2, 7]],
                    },
                },
                {
                    "name": "路线 \\n #1",
                    "case": {"distances": [[0, 2, 4], [2, 0, 3], [4, 3, 0]]},
                },
            ]
        }
        self.run = run(parse_batch(self.raw), None, mode="baseline", budget=3)
        note = Judge().trial(
            self.run.states[1],
            Proposal("refiner", "pair_in", True, 0.1, 3),
            None,
            perf_counter_ns,
        )
        self.assertEqual(note["verdict"], "accepted")
        self.program = self.folder / "solver.py"
        self.program.write_text(render(self.run), encoding="utf-8")

    def invoke(self, raw, *, import_api=False):
        path = self.folder / "示例 inputs.json"
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        command = [sys.executable, "-B", "-X", "utf8"]
        if import_api:
            command.extend(
                [
                    "-c",
                    """
import json, sys
from pathlib import Path
from solver import solve

result = solve(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
assert all(type(x) is tuple for x in result.values())
print(json.dumps(result))
""",
                ]
            )
        else:
            command.append(str(self.program))
        return subprocess.run(
            [*command, str(path)],
            cwd=self.folder,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
            capture_output=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )

    def test_export_replays_saved_edits_with_quoted_names(self):
        self.assertEqual(render(self.run), self.program.read_text(encoding="utf-8"))
        self.assertIn("('pair_in', 3)", render(self.run))
        proc = self.invoke(self.raw)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            json.loads(proc.stdout), {s.task.name: list(s.solution) for s in self.run.states}
        )

    def test_exported_large_route_accepts_new_smaller_maps(self):
        n = 65
        d = [[abs(i - j) for j in range(n)] for i in range(n)]
        batch = {"tasks": [{"name": "path", "case": {"distances": d}}]}
        attempt = run(parse_batch(batch), None, mode="learned", budget=1)
        plan = attempt.states[0].program
        self.assertEqual(plan.base, "priced_path")
        self.program.write_text(render(attempt), encoding="utf-8")
        for size in (3, 18, 19, 65):
            new = {
                "tasks": [
                    {"name": "path", "case": {"distances": [row[:size] for row in d[:size]]}}
                ]
            }
            result = self.invoke(new)
            self.assertEqual(result.returncode, 0, result.stderr)
            path = json.loads(result.stdout)["path"]
            self.assertEqual(sorted(path), list(range(size)))
            self.assertEqual(path, list(plan.replay(parse_batch(new)[0].case)))

    def test_same_names_allow_new_cases_and_order(self):
        revised = deepcopy(self.raw)
        revised["tasks"][0]["case"] = {"machines": 3, "jobs": [7, 11, 9, 4, 3, 1]}
        revised["tasks"][1]["case"] = {"capacity": 6, "items": [[2, 5], [6, 12]]}
        revised["tasks"].reverse()
        new = {t.name: t.case for t in parse_batch(revised)}
        expected = {
            s.task.name: list(s.program.replay(new[s.task.name])) for s in self.run.states
        }
        proc = self.invoke(revised, import_api=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), expected)

    def test_missing_extra_duplicate_and_changed_family_rejected(self):
        first, second, third = self.raw["tasks"]
        new = dict(first, name="extra")
        for tasks in (
            [first, second],
            [first, second, third, new],
            [first, first, second, third],
            [dict(first, case=second["case"]), second, third],
        ):
            with self.subTest(tasks=tasks):
                proc = self.invoke({"tasks": tasks})
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("error:", proc.stderr)
                self.assertEqual(proc.stdout, "")

    def test_export_requires_complete_verified_replay(self):
        partial = run(parse_batch(self.raw), None, mode="baseline", budget=1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            render(partial)
        state = self.run.states[0]
        state.best += 1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            render(self.run)
        state.best -= 1
        state.program = Program("not-a-solver")
        with self.assertRaises(ValueError):
            render(self.run)
        state.program = Program("longest", (("move", False),))
        with self.assertRaises(ValueError):
            render(self.run)
