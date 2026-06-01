import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kaggle_inference import (
    PROMPT_SUFFIX,
    extract_submission_zip,
    find_adapter_dir,
    format_prompt,
    load_benchmark,
    validate_adapter_config,
    write_predictions,
)


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return f"templated:{messages[0]['content']}:{kwargs['enable_thinking']}"


class BrokenTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        raise RuntimeError("template unavailable")


class KaggleInferenceTest(unittest.TestCase):
    def _write_adapter_zip(self, path: Path, rank: int = 32) -> None:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("nested/adapter_config.json", json.dumps({"r": rank}))
            archive.writestr("nested/adapter_model.safetensors", "placeholder")

    def test_extract_and_find_nested_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "submission.zip"
            extracted = root / "extracted"
            self._write_adapter_zip(archive_path)

            extract_submission_zip(archive_path, extracted)
            adapter_dir = find_adapter_dir(extracted)
            config = validate_adapter_config(adapter_dir, max_lora_rank=32)

            self.assertEqual(adapter_dir, extracted / "nested")
            self.assertEqual(config["r"], 32)

    def test_extract_rejects_parent_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "submission.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../adapter_config.json", json.dumps({"r": 32}))

            with self.assertRaisesRegex(ValueError, "Unsafe path"):
                extract_submission_zip(archive_path, root / "extracted")

    def test_rank_limit_is_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            adapter_dir = Path(temp_dir)
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps({"r": 64}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "exceeds --max-lora-rank"):
                validate_adapter_config(adapter_dir, max_lora_rank=32)

    def test_prompt_uses_chat_template_and_boxed_suffix(self) -> None:
        prompt = format_prompt(FakeTokenizer(), "Solve this")
        self.assertEqual(prompt, f"templated:Solve this{PROMPT_SUFFIX}:True")

    def test_prompt_falls_back_to_plain_text(self) -> None:
        prompt = format_prompt(BrokenTokenizer(), "Solve this")
        self.assertEqual(prompt, f"Solve this{PROMPT_SUFFIX}")

    def test_load_benchmark_filters_category(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            benchmark = Path(temp_dir) / "benchmark.jsonl"
            benchmark.write_text(
                '{"id":"a","category":"cipher","prompt":"A"}\n'
                '{"id":"b","category":"gravity","prompt":"B"}\n',
                encoding="utf-8",
            )
            rows = load_benchmark(benchmark, ["gravity"])
            self.assertEqual([row["id"] for row in rows], ["b"])

    def test_write_predictions_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "predictions.jsonl"
            write_predictions(output, [{"id": "a", "output": r"\boxed{42}"}])
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")),
                {"id": "a", "output": r"\boxed{42}"},
            )


if __name__ == "__main__":
    unittest.main()
