"""Tests use artificial predictions only. They produce no benchmark artifacts."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluate import TEST, metrics, read_rows, score_file
from report import report


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_rows(TEST)
        self.gold = {r["id"]:r["expected"] for r in self.rows}

    def test_perfect(self):
        result = metrics(self.rows, self.gold)
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["invalid_rate"], 0)
        self.assertTrue(all(g["total"] == 20 for g in result["by_language"].values()))

    def test_constant(self):
        result = metrics(self.rows, dict.fromkeys(self.gold,"billing"))
        self.assertAlmostEqual(result["accuracy"], .2)
        self.assertAlmostEqual(result["macro_f1"], 1/15)
        self.assertEqual(result["confusion"]["return"]["billing"],12)

    def test_format(self):
        for key, answer in zip(self.gold, ["Billing","billing.","","label: billing"," billing "]):
            self.gold[key] = answer
        result = metrics(self.rows, self.gold)
        self.assertEqual(result["invalid_rate"], 4/60)
        self.assertEqual(result["confusion"]["billing"]["invalid"], 4)
        self.assertAlmostEqual(result["accuracy"],56/60)
        self.assertEqual(result["by_language"]["en"]["correct"],16)

    def test_missing(self):
        self.gold.pop("01")
        with self.assertRaises(ValueError):
            metrics(self.rows, self.gold)

    def test_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meta = {"test_sha256":hashlib.sha256(TEST.read_bytes()).hexdigest(),
                    "adapters":{"v1":{}, "v2":{}}}
            (root / "run.json").write_text(json.dumps(meta))
            for model, error in [("base","01"), ("v1","02"), ("v2","")]:
                lines = [f"{k},{v if k != error else 'invalid'}" for k,v in self.gold.items()]
                (root / (model+".csv")).write_text("id,prediction\n"+"\n".join(lines))
            text = report(root)
            self.assertIn("| en | 01 | 02 |", text)
            self.assertIn("## v2 compared with v1", text)
            self.assertIn("| en | 02 | — |", text)
            self.assertIn("| v2 | 60/60 |", text)

    def test_reorder_and_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "answers.csv"
            lines = [f"{k},{v}" for k,v in reversed(self.gold.items())]
            path.write_text("id,prediction\n" + "\n".join(lines))
            self.assertEqual(score_file(self.rows,path)["accuracy"],1)
            with path.open("a") as f:
                f.write("\n01,billing")
            with self.assertRaises(ValueError):
                score_file(self.rows,path)


if __name__ == "__main__":
    unittest.main()
