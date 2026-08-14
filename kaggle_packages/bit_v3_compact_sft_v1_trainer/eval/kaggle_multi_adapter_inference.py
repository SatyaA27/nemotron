"""Run a deterministic, provenance-complete evaluation for six LoRA adapters.

The script intentionally refuses to run until ``eval/manifest.json`` points to a
frozen, package-local canary. It emits a JSONL run manifest followed by one
inference record per (adapter, canary example); ``score_outputs.py`` validates
that contract before selecting a checkpoint.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from eval_contract import (
    ADAPTER_LABELS,
    CONTRACT_VERSION,
    PROMPT_TEMPLATE_ID,
    canonical_json,
    extract_boxed_answer,
    load_frozen_canary,
    normalize_answer,
    sha256_file,
    sha256_text,
    sha256_tree,
    validate_adapter_specs,
    write_jsonl,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)
DEFAULT_OUTPUT = Path("/kaggle/working/bit_v3_compact_local_eval.jsonl")
PROMPT_TEMPLATE = {
    "id": PROMPT_TEMPLATE_ID,
    "messages": [{"role": "user", "content": "{prompt}"}],
    "add_generation_prompt": True,
    "enable_thinking": True,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--canary", type=Path)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--base-model-sha256",
        help="Immutable SHA-256 of the exact model tree; required unless computed.",
    )
    parser.add_argument(
        "--compute-base-model-sha256",
        action="store_true",
        help="Hash every file in --base-model before inference. This can take time.",
    )
    parser.add_argument(
        "--adapters",
        nargs="+",
        required=True,
        metavar="LABEL=ZIP",
        help="Exactly baseline_086 plus step12, step24, step36, step48, and step60.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Recorded generation seed. Greedy decoding remains the required mode.",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args(argv)


def _safe_extract_adapter(archive_path: Path, destination: Path) -> Path:
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            member_path = PurePosixPath(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe path in adapter archive: {member.filename}")
            if member.is_dir():
                continue
        archive.extractall(destination)
    candidates = sorted(
        path.parent
        for path in destination.rglob("adapter_config.json")
        if (path.parent / "adapter_model.safetensors").is_file()
        or (path.parent / "adapter_model.bin").is_file()
    )
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one PEFT adapter in {archive_path}, found {len(candidates)}"
        )
    return candidates[0]


def _render_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def _load_model(args: argparse.Namespace, adapter_dirs: dict[str, Path]) -> tuple[Any, Any, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - exercised on Kaggle.
        raise RuntimeError(
            "Inference requires torch, transformers, and peft from the Kaggle wheelhouse"
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        base_model, adapter_dirs["baseline_086"], adapter_name="baseline_086"
    )
    for label in ADAPTER_LABELS[1:]:
        model.load_adapter(adapter_dirs[label], adapter_name=label)
    model.eval()
    return torch, tokenizer, model


def _infer_one(
    *,
    torch: Any,
    tokenizer: Any,
    model: Any,
    prompt: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    rendered = _render_prompt(tokenizer, prompt)
    inputs = tokenizer(rendered, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {name: value.to(device) for name, value in inputs.items()}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    completion_ids = generated[0, prompt_tokens:]
    completion_tokens = int(completion_ids.shape[-1])
    raw_output = tokenizer.decode(completion_ids, skip_special_tokens=True)
    return {
        "rendered_prompt_sha256": sha256_text(rendered),
        "raw_output": raw_output,
        "latency_seconds": elapsed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "completion_tokens_per_second": (
            completion_tokens / elapsed if elapsed > 0 else None
        ),
    }


def _base_model_hash(args: argparse.Namespace) -> str:
    if args.compute_base_model_sha256:
        return sha256_tree(args.base_model)
    value = args.base_model_sha256
    if value is None or len(value) != 64:
        raise ValueError(
            "Provide --base-model-sha256 or pass --compute-base-model-sha256; "
            "the output contract never records an unverified model hash."
        )
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError("--base-model-sha256 must be hexadecimal") from exc
    return value.lower()


def run(args: argparse.Namespace) -> Path:
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    adapters = validate_adapter_specs(args.adapters)
    manifest, canary_rows, canary_path = load_frozen_canary(
        args.package_root, args.manifest, args.canary
    )
    model_hash = _base_model_hash(args)
    adapter_hashes = {label: sha256_file(path) for label, path in adapters.items()}
    decode = {
        "do_sample": False,
        "temperature": 0.0,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "use_cache": True,
    }
    decode_hash = sha256_text(canonical_json(decode))
    template_hash = sha256_text(canonical_json(PROMPT_TEMPLATE))
    canary_hash = sha256_file(canary_path)
    run_id = sha256_text(
        canonical_json(
            {
                "adapter_hashes": adapter_hashes,
                "base_model_sha256": model_hash,
                "canary_sha256": canary_hash,
                "decode_sha256": decode_hash,
                "template_sha256": template_hash,
            }
        )
    )[:16]
    run_manifest = {
        "record_type": "run_manifest",
        "contract_version": CONTRACT_VERSION,
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "adapter_labels": list(ADAPTER_LABELS),
        "adapter_sha256": adapter_hashes,
        "base_model_path": str(args.base_model),
        "base_model_sha256": model_hash,
        "canary_path": str(canary_path),
        "canary_sha256": canary_hash,
        "canary_record_count": len(canary_rows),
        "canary_manifest_sha256": sha256_file(args.manifest or args.package_root / "eval" / "manifest.json"),
        "prompt_template": PROMPT_TEMPLATE,
        "prompt_template_sha256": template_hash,
        "decode": decode,
        "decode_sha256": decode_hash,
        "selection_rule": manifest["selection_rule"],
    }

    records: list[dict[str, Any]] = [run_manifest]
    with tempfile.TemporaryDirectory(prefix="nemotron_eval_adapters_") as temp_dir:
        root = Path(temp_dir)
        adapter_dirs = {
            label: _safe_extract_adapter(path, root / label)
            for label, path in adapters.items()
        }
        torch, tokenizer, model = _load_model(args, adapter_dirs)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        for label in ADAPTER_LABELS:
            model.set_adapter(label)
            for example in canary_rows:
                extracted_answer: str | None = None
                failure_reason: str | None = None
                runtime_failure_reason: str | None = None
                raw_output = ""
                latency_seconds: float | None = None
                prompt_tokens: int | None = None
                completion_tokens: int | None = None
                completion_tps: float | None = None
                rendered_prompt_hash: str | None = None
                try:
                    output = _infer_one(
                        torch=torch,
                        tokenizer=tokenizer,
                        model=model,
                        prompt=str(example["prompt"]),
                        max_new_tokens=args.max_new_tokens,
                    )
                    raw_output = str(output["raw_output"])
                    latency_seconds = float(output["latency_seconds"])
                    prompt_tokens = int(output["prompt_tokens"])
                    completion_tokens = int(output["completion_tokens"])
                    completion_tps = output["completion_tokens_per_second"]
                    rendered_prompt_hash = str(output["rendered_prompt_sha256"])
                except Exception as exc:  # noqa: BLE001 - failures stay in the JSONL audit trail.
                    runtime_failure_reason = (
                        f"inference_error:{type(exc).__name__}:{exc}"
                    )
                extracted_answer, failure_reason = extract_boxed_answer(raw_output)
                expected = normalize_answer(str(example["expected_answer"]))
                extracted_normalized = (
                    normalize_answer(extracted_answer) if extracted_answer else None
                )
                records.append(
                    {
                        "record_type": "inference",
                        "contract_version": CONTRACT_VERSION,
                        "run_id": run_id,
                        "adapter_label": label,
                        "example_id": example["example_id"],
                        "category": example["category"],
                        "evaluation_slice": example["evaluation_slice"],
                        "prompt_sha256": example["prompt_sha256"],
                        "expected_answer": example["expected_answer"],
                        "expected_answer_normalized": expected,
                        "raw_output": raw_output,
                        "extracted_answer": extracted_answer,
                        "extracted_answer_normalized": extracted_normalized,
                        "is_correct": extracted_normalized == expected,
                        "failure_reason": failure_reason,
                        "runtime_failure_reason": runtime_failure_reason,
                        "latency_seconds": latency_seconds,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "completion_tokens_per_second": completion_tps,
                        "rendered_prompt_sha256": rendered_prompt_hash,
                        "provenance": {
                            "adapter_sha256": adapter_hashes[label],
                            "base_model_sha256": model_hash,
                            "canary_sha256": canary_hash,
                            "prompt_template_sha256": template_hash,
                            "decode_sha256": decode_hash,
                        },
                    }
                )
    write_jsonl(args.output, records)
    return args.output


def main(argv: Sequence[str] | None = None) -> int:
    try:
        output = run(parse_args(argv))
    except Exception as exc:  # noqa: BLE001 - CLI must report all validation failures.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote deterministic multi-adapter evaluation: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
