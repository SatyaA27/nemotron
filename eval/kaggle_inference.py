#!/usr/bin/env python3
"""Run Kaggle vLLM inference for a Nemotron LoRA submission archive.

This script intentionally imports vLLM only when inference starts. Local
``--validate-only`` runs can therefore inspect an archive and benchmark without
installing GPU dependencies or loading the base model.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
DEFAULT_MODEL_PATH = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)
DEFAULT_OUTPUT_PATH = Path("/kaggle/working/predictions.jsonl")
DEFAULT_METRIC_RUNTIME_SOURCE = Path(
    "/kaggle/usr/lib/notebooks/metric/nvidia_metric_utility_script"
)
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file and reject malformed rows."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def load_benchmark(path: Path, categories: Sequence[str]) -> list[dict[str, Any]]:
    """Load benchmark prompts, optionally filtering to exact categories."""
    rows = load_jsonl(path)
    requested_categories = set(categories)
    seen_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    for row in rows:
        missing = [key for key in ("id", "category", "prompt") if key not in row]
        if missing:
            raise ValueError(
                f"Benchmark row is missing required fields {missing}: {row}"
            )

        problem_id = str(row["id"])
        if problem_id in seen_ids:
            raise ValueError(f"Duplicate benchmark id: {problem_id}")
        seen_ids.add(problem_id)

        category = str(row["category"])
        if not requested_categories or category in requested_categories:
            selected.append(row)

    if requested_categories:
        available_categories = {str(row["category"]) for row in rows}
        unknown = sorted(requested_categories - available_categories)
        if unknown:
            raise ValueError(
                f"Requested categories are absent from the benchmark: {unknown}"
            )

    if not selected:
        raise ValueError("No benchmark rows selected")
    return selected


def _validate_archive_member(info: zipfile.ZipInfo) -> None:
    """Reject archive members that could escape the extraction directory."""
    normalized_name = info.filename.replace("\\", "/")
    path = PurePosixPath(normalized_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe path in submission archive: {info.filename}")

    file_type = (info.external_attr >> 16) & 0o170000
    if file_type == stat.S_IFLNK:
        raise ValueError(
            f"Symlink is not allowed in submission archive: {info.filename}"
        )


def extract_submission_zip(submission_zip: Path, destination: Path) -> None:
    """Safely extract a LoRA submission archive."""
    if not submission_zip.is_file():
        raise FileNotFoundError(f"Submission archive not found: {submission_zip}")

    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(submission_zip) as archive:
        for info in archive.infolist():
            _validate_archive_member(info)
        archive.extractall(destination)


def find_adapter_dir(extracted_root: Path) -> Path:
    """Find the single extracted directory containing a PEFT LoRA adapter."""
    candidates: list[Path] = []
    for config_path in extracted_root.rglob("adapter_config.json"):
        adapter_dir = config_path.parent
        if any((adapter_dir / filename).is_file() for filename in ADAPTER_WEIGHT_FILES):
            candidates.append(adapter_dir)

    if not candidates:
        raise ValueError(
            "No LoRA adapter found. Expected adapter_config.json and one of "
            f"{ADAPTER_WEIGHT_FILES} in the same extracted directory."
        )
    if len(candidates) > 1:
        relative_candidates = [
            str(path.relative_to(extracted_root)) for path in candidates
        ]
        raise ValueError(
            f"Multiple LoRA adapters found in submission: {relative_candidates}"
        )
    return candidates[0]


def validate_adapter_config(adapter_dir: Path, max_lora_rank: int) -> dict[str, Any]:
    """Load adapter_config.json and enforce the configured vLLM rank limit."""
    config_path = adapter_dir / "adapter_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}") from exc

    try:
        rank = int(config["r"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{config_path} must contain a positive integer LoRA rank 'r'"
        ) from exc

    if rank <= 0:
        raise ValueError(f"{config_path} must contain a positive integer LoRA rank 'r'")
    if rank > max_lora_rank:
        raise ValueError(
            f"Adapter rank {rank} exceeds --max-lora-rank {max_lora_rank}. "
            "Increase the argument only if the Kaggle runtime permits that rank."
        )
    return config


@contextmanager
def extracted_adapter(
    submission_zip: Path, extract_root: Path | None, max_lora_rank: int
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Extract and validate an adapter for the lifetime of an inference run."""
    if extract_root is not None:
        extract_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="nemotron_adapter_", dir=extract_root
    ) as temp_dir:
        extracted_root = Path(temp_dir)
        extract_submission_zip(submission_zip, extracted_root)
        adapter_dir = find_adapter_dir(extracted_root)
        config = validate_adapter_config(adapter_dir, max_lora_rank)
        yield adapter_dir, config


def build_user_content(prompt: str) -> str:
    """Append the same boxed-answer instruction used by the competition metric."""
    return prompt + PROMPT_SUFFIX


def format_prompt(tokenizer: Any, prompt: str) -> str:
    """Apply Nemotron's chat template, falling back to plain text if unavailable."""
    user_content = build_user_content(prompt)
    try:
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
    except Exception as exc:
        print(f"Warning: chat template failed; using plain prompt text: {exc}")
        return user_content


def write_predictions(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write predictions in the JSONL schema accepted by score_outputs.py."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_metric_runtime(source: Path, target: Path = Path("/tmp")) -> None:
    """Mirror the competition notebook's packaged vLLM runtime setup."""
    if not source.is_dir():
        raise FileNotFoundError(
            f"Metric runtime source not found: {source}. "
            "Omit --prepare-metric-runtime when vLLM is already importable."
        )

    subprocess.run(
        ["uv", "pip", "uninstall", "torch", "torchvision", "torchaudio"],
        check=True,
    )
    shutil.copytree(source, target, dirs_exist_ok=True)
    for binary in (
        target / "triton/backends/nvidia/bin/ptxas",
        target / "triton/backends/nvidia/bin/ptxas-blackwell",
    ):
        if binary.exists():
            binary.chmod(binary.stat().st_mode | stat.S_IXUSR)

    sys.path.insert(0, str(target))
    os.environ.setdefault(
        "TRITON_PTXAS_PATH", str(target / "triton/backends/nvidia/bin/ptxas")
    )


def run_inference(
    *,
    benchmark_rows: Sequence[dict[str, Any]],
    adapter_dir: Path,
    model_path: Path,
    output_path: Path,
    max_lora_rank: int,
    max_tokens: int,
    top_p: float,
    temperature: float,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    tensor_parallel_size: int,
) -> None:
    """Load vLLM, attach the LoRA adapter, and export raw model responses."""
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Base model directory not found: {model_path}. "
            "Attach the NVIDIA base model as a Kaggle input or pass --model."
        )

    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is not importable. In the competition Kaggle environment, "
            "rerun with --prepare-metric-runtime. Otherwise provide a Kaggle "
            "image that already includes vLLM."
        ) from exc

    llm = LLM(
        model=str(model_path),
        tensor_parallel_size=tensor_parallel_size,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype="auto",
        max_model_len=max_model_len,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=max_lora_rank,
        max_loras=1,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [format_prompt(tokenizer, str(row["prompt"])) for row in benchmark_rows]

    outputs = llm.generate(
        prompts,
        sampling_params=sampling_params,
        lora_request=LoRARequest("submission", 1, str(adapter_dir)),
    )
    if len(outputs) != len(benchmark_rows):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} outputs for {len(benchmark_rows)} prompts"
        )

    predictions: list[dict[str, Any]] = []
    for row, output in zip(benchmark_rows, outputs, strict=True):
        predictions.append(
            {
                "id": str(row["id"]),
                "category": str(row["category"]),
                "family": str(row.get("family", row["category"])),
                "output": output.outputs[0].text,
            }
        )
    write_predictions(output_path, predictions)
    print(f"Wrote {len(predictions)} predictions to {output_path}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--submission", type=Path, required=True, help="LoRA submission.zip"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        help="Evaluate one exact category. Repeat to select multiple categories.",
    )
    parser.add_argument(
        "--limit", type=int, help="Evaluate only the first N selected rows"
    )
    parser.add_argument("--extract-root", type=Path)
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=7680)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--prepare-metric-runtime", action="store_true")
    parser.add_argument(
        "--metric-runtime-source",
        type=Path,
        default=DEFAULT_METRIC_RUNTIME_SOURCE,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    benchmark_rows = load_benchmark(args.benchmark, args.category)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        benchmark_rows = benchmark_rows[: args.limit]

    counts = Counter(str(row["category"]) for row in benchmark_rows)
    print(f"Selected {len(benchmark_rows)} benchmark rows")
    for category, count in sorted(counts.items()):
        print(f"  {category}: {count}")

    with extracted_adapter(args.submission, args.extract_root, args.max_lora_rank) as (
        adapter_dir,
        adapter_config,
    ):
        print(f"Validated LoRA adapter at {adapter_dir}")
        print(f"  rank: {adapter_config['r']}")
        if args.validate_only:
            print("Validation only: skipped vLLM import and model loading")
            return

        if args.prepare_metric_runtime:
            prepare_metric_runtime(args.metric_runtime_source)

        run_inference(
            benchmark_rows=benchmark_rows,
            adapter_dir=adapter_dir,
            model_path=args.model,
            output_path=args.output,
            max_lora_rank=args.max_lora_rank,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            temperature=args.temperature,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
        )


if __name__ == "__main__":
    main()
