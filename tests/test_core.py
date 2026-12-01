import json
import tempfile
import unittest
from pathlib import Path

from llmbench.core import digest, load_config, plan, weighted_mmlu, write_json
from llmbench.report import compare, package_run, summarize, wilson


class CoreTests(unittest.TestCase):
    def test_weighted_mmlu_is_not_subject_macro(self):
        result = weighted_mmlu(
            {"mmlu_a": {"acc,none": 1.0}, "mmlu_b": {"acc,none": 0.0}},
            {"mmlu_a": {"effective": 10}, "mmlu_b": {"effective": 90}},
        )
        self.assertEqual(result["score"], 0.1)
        self.assertEqual(result["subject_macro"], 0.5)
        self.assertEqual(result["n"], 100)

    def test_config_rejects_typos_and_cpu_fp16(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.toml"
            for text in ('[model]\ndevcie="cpu"', '[model]\ndevice="cpu"'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_config(path)
            path.write_text('[model]\ndevice="cpu"\ndtype="float32"')
            cfg = load_config(path)
            self.assertTrue(plan(cfg, "smoke")["partial"])
            self.assertFalse(plan(cfg, "full")["partial"])
            self.assertEqual(plan(cfg, "quick")["benchmarks"][0]["subtasks"], 57)

    def test_wilson_extremes(self):
        self.assertGreater(wilson(0, 10)[1], 0)
        self.assertLess(wilson(1, 10)[0], 1)
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))

    def make_run(self, root):
        from llmbench.core import file_hash

        root.mkdir()
        completed = {}
        for name, task in (
            ("mmlu", "mmlu_abstract_algebra"),
            ("hellaswag", "hellaswag"),
            ("arc_challenge", "arc_challenge"),
        ):
            write_json(
                root / f"{name}.json",
                {
                    "results": {task: {"acc,none": 0.5, "acc_norm,none": 0.5}},
                    "n-samples": {task: {"effective": 2}},
                },
            )
            samples = root / "samples" / f"{task}.jsonl"
            samples.parent.mkdir(exist_ok=True)
            samples.write_text(
                json.dumps({"doc_id": 0, "doc_hash": "abc", "acc": 0, "acc_norm": 0}) + "\n"
            )
            completed[name] = {
                "seconds": 1.0,
                "peak_allocated_gib": None,
                "files": {
                    f"{name}.json": file_hash(root / f"{name}.json"),
                    f"samples/{task}.jsonl": file_hash(samples),
                },
            }
        write_json(
            root / "manifest.json",
            {
                "stage": "smoke",
                "partial": True,
                "completed": completed,
                "pins": {"model": "sha", "datasets": {"test": "sha"}},
                "config": {"model": {"id": "fixture"}, "evaluation": {"num_fewshot": 0}},
            },
        )

    def test_summary_export_compare_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = root / "a", root / "b"
            self.make_run(a)
            self.make_run(b)
            summary = summarize(a)
            self.assertEqual(len(summary["rows"]), 3)
            self.assertTrue(summary["partial"])
            self.assertTrue((a / "summary.csv").is_file())
            result = compare(a, b, root / "comparison.json")
            self.assertEqual(result["rows"][0]["delta_percentage_points"], 0)
            package_run(a, root / "submission")
            self.assertTrue((root / "submission" / "manifest.json").exists())
            (a / "hellaswag.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "modified"):
                summarize(a)


if __name__ == "__main__":
    unittest.main()
