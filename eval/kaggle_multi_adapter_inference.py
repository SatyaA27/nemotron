#!/usr/bin/env python3
"""Evaluate several LoRA adapters against one loaded Nemotron base model."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from kaggle_inference import (
    DEFAULT_METRIC_RUNTIME_TARGET,
    DEFAULT_MODEL_PATH,
    DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    activate_metric_runtime,
    check_metric_runtime,
    cleanup_child_processes,
    extract_submission_zip,
    find_adapter_dir,
    format_prompt,
    install_interrupt_cleanup,
    load_benchmark,
    logged_import,
    shutdown_llm,
    validate_adapter_config,
    write_predictions,
)
from score_outputs import compare_answer, extract_answer, get_output, summarize

DEFAULT_BENCHMARK_PATH = Path("eval/data/public_weighted_quick.jsonl")
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/multi_eval")
SAFE_ADAPTER_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def log(message: str) -> None:
    print(f"[kaggle_multi_adapter] {message}", flush=True)


@dataclasses.dataclass(frozen=True)
class AdapterSpec:
    name: str
    submission: Path


@dataclasses.dataclass(frozen=True)
class ExtractedAdapter:
    name: str
    submission: Path
    adapter_dir: Path
    rank: int


def load_manifest(path: Path) -> list[AdapterSpec]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in manifest: {path}") from exc

    if not isinstance(payload, list) or not payload:
        raise ValueError("Manifest must be a non-empty JSON list")

    specs: list[AdapterSpec] = []
    seen_names: set[str] = set()
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {index} must be an object")
        try:
            name = str(item["name"])
            submission = Path(str(item["submission"]))
        except KeyError as exc:
            raise ValueError(f"Manifest entry {index} is missing {exc}") from exc

        if not SAFE_ADAPTER_NAME.fullmatch(name):
            raise ValueError(
                f"Adapter name {name!r} is unsafe. Use letters, digits, _, -, or ."
            )
        if name in seen_names:
            raise ValueError(f"Duplicate adapter name in manifest: {name}")
        seen_names.add(name)
        specs.append(AdapterSpec(name=name, submission=submission))

    return specs


def extract_and_validate_adapters(
    specs: Sequence[AdapterSpec],
    *,
    extract_root: Path,
    max_lora_rank: int,
) -> list[ExtractedAdapter]:
    extracted: list[ExtractedAdapter] = []
    for spec in specs:
        destination = extract_root / spec.name
        log(f"START adapter validation: {spec.name}")
        extract_submission_zip(spec.submission, destination)
        adapter_dir = find_adapter_dir(destination)
        config = validate_adapter_config(adapter_dir, max_lora_rank)
        rank = int(config["r"])
        log(f"DONE adapter validation: {spec.name} rank={rank} path={adapter_dir}")
        extracted.append(
            ExtractedAdapter(
                name=spec.name,
                submission=spec.submission,
                adapter_dir=adapter_dir,
                rank=rank,
            )
        )
    return extracted


def score_predictions(
    *,
    benchmark_rows: Sequence[dict[str, Any]],
    prediction_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    pred_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for row in prediction_rows:
        pid = str(row["id"])
        if pid in pred_by_id:
            duplicate_ids.append(pid)
        pred_by_id[pid] = row
    if duplicate_ids:
        raise ValueError(
            f"Duplicate prediction ids detected, examples: {duplicate_ids[:10]}"
        )

    scored: list[dict[str, Any]] = []
    missing_predictions: list[str] = []
    for problem in benchmark_rows:
        pid = str(problem["id"])
        pred_row = pred_by_id.get(pid)
        if pred_row is None:
            missing_predictions.append(pid)
            output = ""
        else:
            output = get_output(pred_row)

        predicted_answer = extract_answer(output)
        expected_answer = str(problem["answer"])
        scored.append(
            {
                "id": pid,
                "category": str(problem["category"]),
                "family": str(problem.get("family", problem["category"])),
                "expected_answer": expected_answer,
                "predicted_answer": predicted_answer,
                "correct": compare_answer(expected_answer, predicted_answer),
                "output": output,
            }
        )

    category_summary = summarize(scored, "category")
    family_summary = summarize(scored, "family")
    total = len(scored)
    correct = sum(bool(row["correct"]) for row in scored)
    parsed = sum(bool(row["predicted_answer"]) for row in scored)
    category_counts = Counter(str(row["category"]) for row in benchmark_rows)
    category_accuracy = {
        str(row["category"]): float(row["accuracy"]) for row in category_summary
    }
    weighted_overall_accuracy = (
        sum(
            category_accuracy[category] * count / total
            for category, count in category_counts.items()
        )
        if total
        else 0.0
    )

    return {
        "overall": {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else 0.0,
            "weighted_overall_accuracy": weighted_overall_accuracy,
            "parsed": parsed,
            "parsed_rate": parsed / total if total else 0.0,
            "missing_predictions": len(missing_predictions),
        },
        "by_category": category_summary,
        "by_family": family_summary,
    }


def comparison_row(
    *,
    adapter: ExtractedAdapter,
    summary: dict[str, Any],
    categories: Sequence[str],
) -> dict[str, Any]:
    overall = summary["overall"]
    by_category = {
        str(row["category"]): float(row["accuracy"]) for row in summary["by_category"]
    }
    row: dict[str, Any] = {
        "adapter_name": adapter.name,
        "prompt_count": int(overall["total"]),
        "weighted_overall_accuracy": f"{overall['weighted_overall_accuracy']:.6f}",
        "parse_rate": f"{overall['parsed_rate']:.6f}",
        "overall_accuracy": f"{overall['accuracy']:.6f}",
        "correct": int(overall["correct"]),
        "parsed": int(overall["parsed"]),
        "missing_predictions": int(overall["missing_predictions"]),
    }
    for category in categories:
        row[f"accuracy_{category}"] = f"{by_category.get(category, 0.0):.6f}"
    return row


def write_comparison_csv(
    *,
    path: Path,
    rows: Sequence[dict[str, Any]],
    categories: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "adapter_name",
        "prompt_count",
        "weighted_overall_accuracy",
        "parse_rate",
        "overall_accuracy",
        "correct",
        "parsed",
        "missing_predictions",
        *[f"accuracy_{category}" for category in categories],
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_all_adapters(
    *,
    adapters: Sequence[ExtractedAdapter],
    benchmark_rows: Sequence[dict[str, Any]],
    model_path: Path,
    output_dir: Path,
    max_lora_rank: int,
    max_tokens: int,
    top_p: float,
    temperature: float,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    tensor_parallel_size: int,
    metric_runtime_target: Path,
    subprocess_timeout_seconds: float,
) -> None:
    log("START metric runtime readiness check before multi-adapter inference")
    if not check_metric_runtime(
        metric_runtime_target, timeout_seconds=subprocess_timeout_seconds
    ):
        raise RuntimeError(
            "Metric runtime is not ready. Run eval/kaggle_inference.py "
            "--prepare-metric-runtime-only, then --check-metric-runtime."
        )
    log("DONE metric runtime readiness check before multi-adapter inference")

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Base model directory not found: {model_path}. "
            "Attach the NVIDIA base model as a Kaggle input or pass --model."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    activate_metric_runtime(metric_runtime_target)
    vllm = logged_import("vllm")
    lora_request = logged_import("vllm.lora.request")
    LLM = vllm.LLM
    SamplingParams = vllm.SamplingParams
    LoRARequest = lora_request.LoRARequest

    llm = None
    try:
        log(f"START base model load once: {model_path}")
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
        log(f"DONE base model load once: {model_path}")
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        tokenizer = llm.get_tokenizer()
        prompts = [
            format_prompt(tokenizer, str(row["prompt"])) for row in benchmark_rows
        ]

        categories = sorted({str(row["category"]) for row in benchmark_rows})
        comparison_rows: list[dict[str, Any]] = []
        for adapter_id, adapter in enumerate(adapters, start=1):
            log(
                f"START adapter inference: {adapter.name} "
                f"({adapter_id}/{len(adapters)})"
            )
            outputs = llm.generate(
                prompts,
                sampling_params=sampling_params,
                lora_request=LoRARequest(
                    adapter.name, adapter_id, str(adapter.adapter_dir)
                ),
            )
            log(f"DONE adapter inference: {adapter.name}")
            if len(outputs) != len(benchmark_rows):
                raise RuntimeError(
                    f"vLLM returned {len(outputs)} outputs for "
                    f"{len(benchmark_rows)} prompts on {adapter.name}"
                )

            predictions: list[dict[str, Any]] = []
            for row, output in zip(benchmark_rows, outputs):
                predictions.append(
                    {
                        "id": str(row["id"]),
                        "category": str(row["category"]),
                        "family": str(row.get("family", row["category"])),
                        "output": output.outputs[0].text,
                    }
                )

            predictions_path = output_dir / f"{adapter.name}_predictions.jsonl"
            summary_path = output_dir / f"{adapter.name}_summary.json"
            write_predictions(predictions_path, predictions)
            summary = score_predictions(
                benchmark_rows=benchmark_rows,
                prediction_rows=predictions,
            )
            summary_payload = {
                "adapter_name": adapter.name,
                "submission": str(adapter.submission),
                "benchmark_rows": len(benchmark_rows),
                "predictions": str(predictions_path),
                **summary,
            }
            summary_path.write_text(
                json.dumps(summary_payload, indent=2), encoding="utf-8"
            )
            comparison_rows.append(
                comparison_row(
                    adapter=adapter,
                    summary=summary,
                    categories=categories,
                )
            )
            log(f"Wrote predictions: {predictions_path}")
            log(f"Wrote summary: {summary_path}")

        comparison_path = output_dir / "comparison.csv"
        write_comparison_csv(
            path=comparison_path,
            rows=comparison_rows,
            categories=categories,
        )
        log(f"Wrote comparison CSV: {comparison_path}")
    finally:
        if llm is not None:
            shutdown_llm(llm)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
    parser.add_argument(
        "--metric-runtime-target",
        type=Path,
        default=DEFAULT_METRIC_RUNTIME_TARGET,
    )
    parser.add_argument(
        "--subprocess-timeout-seconds",
        type=float,
        default=DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    install_interrupt_cleanup()
    args = parse_args(argv)
    if args.subprocess_timeout_seconds <= 0:
        raise ValueError("--subprocess-timeout-seconds must be positive")

    specs = load_manifest(args.manifest)
    benchmark_rows = load_benchmark(args.benchmark, args.category)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        benchmark_rows = benchmark_rows[: args.limit]

    counts = Counter(str(row["category"]) for row in benchmark_rows)
    log(f"Selected {len(benchmark_rows)} benchmark rows")
    for category, count in sorted(counts.items()):
        log(f"  {category}: {count}")

    if args.extract_root is not None:
        args.extract_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="nemotron_multi_adapters_", dir=args.extract_root
    ) as temp_dir:
        adapters = extract_and_validate_adapters(
            specs,
            extract_root=Path(temp_dir),
            max_lora_rank=args.max_lora_rank,
        )
        log(f"Validated {len(adapters)} adapters before model loading")
        if args.validate_only:
            log("Validation only: skipped vLLM import and model loading")
            return 0

        evaluate_all_adapters(
            adapters=adapters,
            benchmark_rows=benchmark_rows,
            model_path=args.model,
            output_dir=args.output_dir,
            max_lora_rank=args.max_lora_rank,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            temperature=args.temperature,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            metric_runtime_target=args.metric_runtime_target,
            subprocess_timeout_seconds=args.subprocess_timeout_seconds,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("INTERRUPT exiting after child-process cleanup")
        cleanup_child_processes()
        raise SystemExit(130) from None
