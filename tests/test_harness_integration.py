"""Optional CPU integration test. Offline, random tiny Llama; never a model benchmark."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HAS_RUNTIME = all(importlib.util.find_spec(x) for x in ("torch", "transformers", "lm_eval"))


@unittest.skipUnless(HAS_RUNTIME, "Install .[eval] for the offline CPU integration test")
class HarnessIntegrationTests(unittest.TestCase):
    def test_tiny_llama_scores_choices_and_protects_context(self):
        import torch
        from lm_eval import simple_evaluate
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        from llmbench.core import load_config, write_json
        from llmbench.report import extract_errors, package_run
        from llmbench.runner import make_model, run, task_configs

        torch.manual_seed(42)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tok = Tokenizer(
                WordLevel(
                    {
                        "[UNK]": 0,
                        "[PAD]": 1,
                        "[BOS]": 2,
                        "[EOS]": 3,
                        "Question": 4,
                        "Answer": 5,
                        "A": 6,
                        "B": 7,
                        "cat": 8,
                        "dog": 9,
                        ":": 10,
                    },
                    unk_token="[UNK]",
                )
            )
            tok.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=tok,
                unk_token="[UNK]",
                pad_token="[PAD]",
                bos_token="[BOS]",
                eos_token="[EOS]",
            )
            tokenizer.chat_template = (
                "{% for message in messages %}{{ message['content'] }}{% endfor %}"
                "{% if add_generation_prompt %} Answer: {% endif %}"
            )
            tokenizer.save_pretrained(root / "model")
            model = LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=11,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    max_position_embeddings=256,
                    bos_token_id=2,
                    eos_token_id=3,
                    pad_token_id=1,
                )
            )
            model.save_pretrained(root / "model")
            config = {
                "model": {
                    "id": str(root / "model"),
                    "device": "cpu",
                    "dtype": "float32",
                    "quantization": "none",
                    "max_length": 128,
                },
                "evaluation": {"batch_size": 1},
            }
            wrapped = make_model(config, "main")
            fixture = root / "fixture.json"
            write_json(
                fixture,
                [
                    {"question": "Question: cat Answer:", "choices": [" A", " B"], "gold": 0},
                    {"question": "Question: dog Answer:", "choices": [" A", " B"], "gold": 1},
                ],
            )
            cfg = {
                "task": "tiny_fixture",
                "dataset_path": "json",
                "dataset_kwargs": {"data_files": {"test": str(fixture)}},
                "test_split": "test",
                "output_type": "multiple_choice",
                "doc_to_text": "{{question}}",
                "doc_to_choice": "choices",
                "doc_to_target": "gold",
                "metric_list": [
                    {"metric": "acc", "aggregation": "mean", "higher_is_better": True},
                    {"metric": "acc_norm", "aggregation": "mean", "higher_is_better": True},
                ],
            }
            result = simple_evaluate(
                model=wrapped,
                tasks=[cfg],
                num_fewshot=0,
                apply_chat_template=True,
                log_samples=True,
                bootstrap_iters=0,
                random_seed=42,
                numpy_random_seed=42,
                torch_random_seed=42,
                fewshot_random_seed=42,
            )
            self.assertEqual(result["n-samples"]["tiny_fixture"]["effective"], 2)
            self.assertIn("acc_norm,none", result["results"]["tiny_fixture"])
            self.assertEqual(len(result["samples"]["tiny_fixture"]), 2)
            with self.assertRaisesRegex(ValueError, "max_length"):
                wrapped._loglikelihood_tokens([(("ctx", "cont"), [1] * 128, [2] * 4)])
            pins = {
                "datasets": {"cais/mmlu": "sha", "Rowan/hellaswag": "sha", "allenai/ai2_arc": "sha"}
            }
            self.assertEqual(len(task_configs("mmlu", "full", pins)), 57)
            for name in ("mmlu", "hellaswag", "arc_challenge"):
                self.assertEqual(
                    task_configs(name, "smoke", pins)[0]["dataset_kwargs"], {"revision": "sha"}
                )
            # Exercise the complete wrapper with real HF scoring and small local fixture data.
            # The fixture explicitly replaces the real datasets; these are not capability scores.
            config_path = root / "cpu.toml"
            config_path.write_text('[model]\ndevice="cpu"\ndtype="float32"')
            pipeline_config = load_config(config_path)
            pipeline_config["model"].update(id=str(root / "model"), max_length=128)

            def fixture_tasks(name, stage, pins):
                del stage, pins
                task = "mmlu_abstract_algebra" if name == "mmlu" else name
                return [{**cfg, "task": task}]

            with (
                patch("llmbench.runner.resolve_pins", return_value={"model": "local", **pins}),
                patch("llmbench.runner.make_model", return_value=wrapped) as loader,
                patch("llmbench.runner.task_configs", side_effect=fixture_tasks),
            ):
                run_out = root / "run"
                summary = run(pipeline_config, "smoke", run_out)
                self.assertTrue(summary["complete"])
                self.assertTrue(summary["partial"])
                self.assertEqual([r["n"] for r in summary["rows"]], [2, 2, 2])
                self.assertEqual(loader.call_count, 1)
                run(pipeline_config, "smoke", run_out, resume=True)
                self.assertEqual(loader.call_count, 1)  # all completed: no model reload
                changed = {
                    **pipeline_config,
                    "evaluation": {**pipeline_config["evaluation"], "seed": 7},
                }
                with self.assertRaisesRegex(ValueError, "changed"):
                    run(changed, "smoke", run_out, resume=True)
                self.assertFalse((run_out / ".running.lock").exists())
                counts = extract_errors(run_out, limit=5)
                self.assertTrue(all(n >= 0 for n in counts.values()))
                package_run(run_out, root / "submission")
                self.assertTrue((root / "submission" / "summary.md").exists())
                self.assertTrue((root / "submission" / "REPORT.md").exists())
                self.assertFalse((root / "submission" / "run.log").exists())
                with self.assertRaisesRegex(ValueError, "already exists"):
                    extract_errors(run_out)
            del loader
            # Release safetensors memory maps before TemporaryDirectory cleans up on Windows.
            import gc

            del wrapped, model
            gc.collect()


if __name__ == "__main__":
    unittest.main()
