import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_multi_adapter_inference import (
    AdapterSpec,
    ExtractedAdapter,
    comparison_row,
    evaluate_all_adapters,
    extract_and_validate_adapters,
    load_manifest,
    score_predictions,
    write_comparison_csv,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return f"templated:{messages[0]['content']}"


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeLoRARequest:
    def __init__(self, lora_name, lora_int_id, lora_path):
        self.lora_name = lora_name
        self.lora_int_id = lora_int_id
        self.lora_path = lora_path


class FakeLLM:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.requests = []
        FakeLLM.instances.append(self)

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, prompts, *, sampling_params, lora_request):
        self.requests.append(lora_request.lora_name)
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=r"\boxed{42}")])
            for _ in prompts
        ]


class KaggleMultiAdapterInferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        FakeLLM.instances = []

    def _write_adapter_zip(self, path: Path, rank: int = 32) -> None:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("adapter/adapter_config.json", json.dumps({"r": rank}))
            archive.writestr("adapter/adapter_model.safetensors", "placeholder")

    def test_load_manifest_validates_names_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {"name": "good_adapter", "submission": "/tmp/a.zip"},
                        {"name": "good_adapter", "submission": "/tmp/b.zip"},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate adapter name"):
                load_manifest(manifest)

            manifest.write_text(
                json.dumps([{"name": "../bad", "submission": "/tmp/a.zip"}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "unsafe"):
                load_manifest(manifest)

    def test_extract_and_validate_all_adapters_before_model_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_zip = root / "first.zip"
            second_zip = root / "second.zip"
            self._write_adapter_zip(first_zip, rank=16)
            self._write_adapter_zip(second_zip, rank=32)

            adapters = extract_and_validate_adapters(
                [
                    AdapterSpec(name="first", submission=first_zip),
                    AdapterSpec(name="second", submission=second_zip),
                ],
                extract_root=root / "extract",
                max_lora_rank=32,
            )

            self.assertEqual(
                [adapter.name for adapter in adapters], ["first", "second"]
            )
            self.assertEqual([adapter.rank for adapter in adapters], [16, 32])
            self.assertTrue(all(adapter.adapter_dir.is_dir() for adapter in adapters))

    def test_score_predictions_and_comparison_row_reuse_scorer_semantics(self) -> None:
        benchmark_rows = [
            {"id": "a", "category": "bit_manipulation", "answer": "0010"},
            {"id": "b", "category": "gravity", "answer": "1.0"},
            {"id": "c", "category": "gravity", "answer": "2.0"},
        ]
        prediction_rows = [
            {"id": "a", "output": r"\boxed{10}"},
            {"id": "b", "output": r"\boxed{1.004}"},
            {"id": "c", "output": "no box"},
        ]

        summary = score_predictions(
            benchmark_rows=benchmark_rows,
            prediction_rows=prediction_rows,
        )
        row = comparison_row(
            adapter=ExtractedAdapter(
                name="adapter",
                submission=Path("/tmp/adapter.zip"),
                adapter_dir=Path("/tmp/adapter"),
                rank=32,
            ),
            summary=summary,
            categories=["bit_manipulation", "gravity"],
        )

        self.assertEqual(summary["overall"]["correct"], 1)
        self.assertEqual(summary["overall"]["parsed"], 2)
        self.assertEqual(row["weighted_overall_accuracy"], "0.333333")
        self.assertEqual(row["parse_rate"], "0.666667")
        self.assertEqual(row["accuracy_bit_manipulation"], "0.000000")
        self.assertEqual(row["accuracy_gravity"], "0.500000")

    def test_write_comparison_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "comparison.csv"
            write_comparison_csv(
                path=output,
                categories=["cipher"],
                rows=[
                    {
                        "adapter_name": "a",
                        "prompt_count": 1,
                        "weighted_overall_accuracy": "1.000000",
                        "parse_rate": "1.000000",
                        "overall_accuracy": "1.000000",
                        "correct": 1,
                        "parsed": 1,
                        "missing_predictions": 0,
                        "accuracy_cipher": "1.000000",
                    }
                ],
            )
            with output.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["adapter_name"], "a")
            self.assertEqual(rows[0]["accuracy_cipher"], "1.000000")

    @patch("kaggle_multi_adapter_inference.shutdown_llm")
    @patch("kaggle_multi_adapter_inference.logged_import")
    @patch("kaggle_multi_adapter_inference.activate_metric_runtime")
    @patch("kaggle_multi_adapter_inference.check_metric_runtime", return_value=True)
    def test_evaluate_all_adapters_loads_base_model_once(
        self,
        _check_mock,
        _activate_mock,
        logged_import_mock,
        _shutdown_mock,
    ) -> None:
        logged_import_mock.side_effect = [
            SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeSamplingParams),
            SimpleNamespace(LoRARequest=FakeLoRARequest),
        ]
        benchmark_rows = [
            {
                "id": "a",
                "category": "cipher",
                "family": "cipher",
                "prompt": "A",
                "answer": "42",
            },
            {
                "id": "b",
                "category": "gravity",
                "family": "gravity",
                "prompt": "B",
                "answer": "42",
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_path = root / "model"
            model_path.mkdir()
            first_dir = root / "first"
            second_dir = root / "second"
            first_dir.mkdir()
            second_dir.mkdir()

            evaluate_all_adapters(
                adapters=[
                    ExtractedAdapter("first", root / "first.zip", first_dir, 32),
                    ExtractedAdapter("second", root / "second.zip", second_dir, 32),
                ],
                benchmark_rows=benchmark_rows,
                model_path=model_path,
                output_dir=root / "out",
                max_lora_rank=32,
                max_tokens=32,
                top_p=1.0,
                temperature=0.0,
                max_num_seqs=2,
                gpu_memory_utilization=0.8,
                max_model_len=128,
                tensor_parallel_size=1,
                metric_runtime_target=root,
                subprocess_timeout_seconds=5,
            )

            self.assertEqual(len(FakeLLM.instances), 1)
            self.assertEqual(FakeLLM.instances[0].requests, ["first", "second"])
            self.assertTrue((root / "out" / "first_predictions.jsonl").is_file())
            self.assertTrue((root / "out" / "second_summary.json").is_file())
            self.assertTrue((root / "out" / "comparison.csv").is_file())


if __name__ == "__main__":
    unittest.main()
