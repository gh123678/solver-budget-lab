"""Input, regression model and train/test isolation checks."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from optiagent import domain, knapsack, model, scheduling, tour


class DomainTests(TestCase):
    def test_json_round_trip_preserves_signatures_and_score_direction(self):
        cases = (
            ({"machines": 2, "jobs": [8, 4, 3]}, (0, 1, 1), 8, 10, 8),
            ({"capacity": 4, "items": [[3, 7], [2, 2]]}, (0,), 7, 2, 8),
            ({"distances": [[0, 4, 5], [4, 0, 1], [5, 1, 0]]}, (0, 2, 1), 10, 12, 10),
        )
        data = {"tasks": [{"name": str(i), "case": row[0]} for i, row in enumerate(cases)]}
        batch = domain.parse_batch(data)
        self.assertEqual(tuple(domain.family(t.case) for t in batch), domain.FAMILIES)
        for task, (_, answer, expected, worse, bound) in zip(batch, cases, strict=True):
            case = task.case
            copy = domain.parse_case(json.loads(json.dumps(asdict(case))))
            self.assertEqual(domain.signature(copy), domain.signature(case))
            self.assertEqual(domain.measure(case, answer), expected)
            self.assertEqual(domain.bound(case), bound)
            self.assertTrue(domain.better(case, expected, worse))
            self.assertFalse(domain.better(case, expected, expected))
            self.assertEqual(domain.quality(case, expected, expected), 1)
            self.assertLess(domain.quality(case, worse, expected), 1)

    def test_case_limits_and_invalid_structures(self):
        limit = domain.MAX_NUMBER
        domain.parse_case({"machines": 128, "jobs": [limit] * 128})
        domain.parse_case({"capacity": limit, "items": [[limit, limit]] * 128})
        for bad in (
            None,
            {},
            [],
            {"machines": 1},
            {"machines": 1, "jobs": [3], "extra": 0},
            {"machines": True, "jobs": [1]},
            {"machines": 129, "jobs": [1]},
            {"machines": 1, "jobs": [0]},
            {"machines": 1, "jobs": [1.0]},
            {"machines": 1, "jobs": [limit + 1]},
            {"machines": 1, "jobs": [1] * 129},
            {"capacity": 5, "items": []},
            {"capacity": 2, "items": [[3, 1]]},
            {"capacity": 4, "items": [[3, False]]},
            {"capacity": 2, "items": [[1, 2, 3]]},
            {"distances": [[0, 1], [1]]},
            {"distances": [[0, 1, 1], [1, 0, True], [1, 1, 0]]},
            {"distances": [[0, 1, 1], [1, 0, limit + 1], [1, limit + 1, 0]]},
        ):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                domain.parse_case(bad)

    def test_batch_rejects_duplicate_names_and_unknown_fields(self):
        row = {"name": "A", "case": {"machines": 1, "jobs": [4]}}
        for bad in (
            [],
            [row, row],
            [None],
            [dict(row, score=1)],
            [{"name": "A"}],
            [dict(row, name=" ")],
            [dict(row, name="a\nb")],
            [dict(row, name="x" * 101)],
            [dict(row, name=i) for i in ("one", False)],
            [dict(row, name=str(i)) for i in range(129)],
        ):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                domain.parse_batch({"tasks": bad})
        with self.assertRaises(ValueError):
            domain.parse_batch({"tasks": [row], "reference": 1})
        for args in (("unknown", "dev", 0), ("tour", "unknown", 0)):
            with self.assertRaises(ValueError):
                domain.synthetic(*args)


class ModelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # Big enough for actual splits. The minimum sample only yields leaves.
        cls.policy = model.train(64)

    def test_training_and_predictions_do_not_query_exact_references(self):
        with (
            patch.object(scheduling, "optimum", side_effect=AssertionError),
            patch.object(knapsack, "optimum", side_effect=AssertionError),
            patch.object(tour, "optimum", side_effect=AssertionError),
            patch.object(model, "synthetic", wraps=domain.synthetic) as sampled,
        ):
            policy = model.train(32)
            self.assertEqual(
                [call.args for call in sampled.call_args_list],
                [(family, "train", i) for family in domain.FAMILIES for i in range(32)],
            )
            for task in domain.batch("test", 7):
                model.predict(task.case, policy)

    def test_packaged_training_ids_exclude_evaluation_examples(self):
        policy = model.read_model()
        for kind in domain.FAMILIES:
            ids = set(policy["families"][kind]["training_ids"])
            expected = {
                domain.signature(domain.synthetic(kind, "train", i))
                for i in range(policy["per_family"])
            }
            self.assertEqual(ids, expected)
            groups = [ids]
            for split in ("dev", "test", "shift"):
                groups.append(
                    {domain.signature(domain.synthetic(kind, split, i)) for i in range(192)}
                )
            for a, b in combinations(groups, 2):
                self.assertTrue(a.isdisjoint(b), kind)

    def test_forest_is_reproducible_across_interpreter_hash_seeds(self):
        code = """
import hashlib
import json
from optiagent import model
raw = json.dumps(model.train(64),sort_keys=True,allow_nan=False).encode()
print(hashlib.sha256(raw).hexdigest())
"""
        results = []
        for seed in ("15", "6047"):
            result = subprocess.check_output(
                [sys.executable, "-B", "-S", "-c", code],
                cwd=Path(__file__).resolve().parents[1],
                env=dict(os.environ, PYTHONHASHSEED=seed),
                timeout=30,
            )
            results.append(result.strip())
        self.assertEqual(results[0], results[1])
        self.assertEqual(model.train(64), self.policy)

    def test_forecast_columns_and_pairwise_identity(self):
        for split in ("dev", "test", "shift"):
            for task in domain.batch(split, 2):
                case = task.case
                prediction = model.predict(case, self.policy)
                api = domain.library(case)
                methods = api.methods(case)
                moves = api.edits(case, api.construct(case, methods[0]), 1)
                self.assertEqual(
                    prediction.ranked, tuple(sorted(methods, key=prediction.regret.get))
                )
                self.assertEqual(set(prediction.switch), set(product(methods, methods)))
                self.assertEqual(set(prediction.repair), set(product(methods, moves)))
                for table in (prediction.regret, prediction.switch, prediction.repair):
                    self.assertTrue(all(0 <= x <= 1 for x in table.values()))
                for a, b in product(methods, methods):
                    self.assertEqual(prediction.switch[a, a], 0)
                    # Positive and negative parts recover the mean gain.
                    self.assertAlmostEqual(
                        prediction.switch[a, b] - prediction.switch[b, a],
                        prediction.regret[a] - prediction.regret[b],
                        delta=3e-9,
                    )

    def test_rejects_invalid_counts_and_portfolio_drift(self):
        for count in (False, 64.0, 31, 5001, None):
            with self.assertRaises(ValueError):
                model.train(count)
        for field in ("methods", "features", "edits"):
            changed = deepcopy(self.policy)
            changed["families"]["tour"][field].reverse()
            with self.subTest(field=field), self.assertRaises(ValueError):
                model.predict(tour.generate(5), changed)

    def test_model_file_validates_all_paths_and_column_order(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "model.json"
            path.write_text(json.dumps(self.policy), encoding="utf-8")
            self.assertEqual(model.read_model(path), self.policy)
            for field, value in (
                ("format", True),
                ("format", 0),
                ("per_family", 3),
                ("families", {}),
            ):
                path.write_text(json.dumps({**self.policy, field: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    model.read_model(path)
            spec = self.policy["families"]["tour"]
            n = len(spec["methods"])
            width = n * (1 + n + len(spec["edits"]))
            leaf = [0] * width
            node = {"feature": 0, "cut": 0.4, "low": leaf, "high": leaf}
            deep = leaf
            for _ in range(5):
                deep = dict(node, high=deep)
            for field in ("features", "methods", "edits", "training_ids", "trees"):
                invalid = [[], spec[field][:-1]]
                if field != "trees":
                    invalid.extend([spec[field][::-1], ["unknown"] * len(spec[field])])
                else:
                    invalid.extend(
                        [
                            [leaf] * 8 + [bad]
                            for bad in (
                                {},
                                None,
                                [float("nan")] + leaf[1:],
                                [True] + leaf[1:],
                                [0.1] + leaf[1:],
                                leaf[:-1] + [-1],
                                leaf + [0],
                                deep,
                                dict(node, feature=-1),
                                dict(node, feature=len(spec["features"])),
                                dict(node, feature=True),
                                dict(node, cut=float("inf")),
                                dict(node, cut=-1),
                                dict(node, high=leaf[:-1]),
                            )
                        ]
                    )
                for val in invalid:
                    changed = deepcopy(self.policy)
                    changed["families"]["tour"][field] = val
                    path.write_text(json.dumps(changed), encoding="utf-8")
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        model.read_model(path)
            for text in ('{"format":1,"format":1}', "[" * 5000 + "]" * 5000, "null"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    model.read_model(path)
            with patch.object(model, "_MAX_POLICY_BYTES", 1), self.assertRaises(ValueError):
                model.read_model(path)
