"""Validate and score ``kaggle_multi_adapter_inference.py`` JSONL output."""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval_contract import (
    ADAPTER_LABELS,
    CONTRACT_VERSION,
    canonical_json,
    extract_boxed_answer,
    load_frozen_canary,
    normalize_answer,
    percentile,
    read_jsonl,
    sha256_file,
    sha256_text,
)

BASELINE_LABEL = "baseline_086"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def _accuracy(rows: list[dict[str, Any]]) -> float | None:
    values = [row["is_correct"] for row in rows if isinstance(row["is_correct"], bool)]
    return sum(values) / len(values) if values else None


def _percent(value: float | None) -> float | None:
    return None if value is None else 100 * value


def _bootstrap_delta_ci(
    candidate: list[bool], baseline: list[bool], *, seed: int, samples: int
) -> dict[str, float | int | None]:
    if len(candidate) != len(baseline) or not candidate:
        return {"samples": samples, "lower_pp": None, "upper_pp": None}
    deltas = [int(c) - int(b) for c, b in zip(candidate, baseline, strict=True)]
    rng = random.Random(seed)
    count = len(deltas)
    draws = []
    for _ in range(samples):
        draws.append(100 * sum(deltas[rng.randrange(count)] for _ in range(count)) / count)
    draws.sort()
    lower_index = max(0, int(0.025 * samples) - 1)
    upper_index = min(samples - 1, int(0.975 * samples) - 1)
    return {
        "samples": samples,
        "lower_pp": draws[lower_index],
        "upper_pp": draws[upper_index],
    }


def _validate_records(
    rows: list[dict[str, Any]],
    *,
    frozen_manifest: dict[str, Any],
    canary_rows: list[dict[str, Any]],
    canary_path: Path,
    canary_manifest_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not rows or rows[0].get("record_type") != "run_manifest":
        raise ValueError("First JSONL record must be a run_manifest")
    manifest = rows[0]
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("Unsupported output contract_version")
    if tuple(manifest.get("adapter_labels", ())) != ADAPTER_LABELS:
        raise ValueError("Run manifest must contain exactly the six expected adapter labels")
    if manifest.get("selection_rule") != frozen_manifest["selection_rule"]:
        raise ValueError("Run manifest selection_rule does not match the frozen manifest")
    if manifest.get("canary_record_count") != len(canary_rows):
        raise ValueError("Run manifest canary_record_count does not match frozen canary")
    if manifest.get("canary_sha256") != sha256_file(canary_path):
        raise ValueError("Run manifest canary_sha256 does not match frozen canary")
    if manifest.get("canary_manifest_sha256") != sha256_file(canary_manifest_path):
        raise ValueError(
            "Run manifest canary_manifest_sha256 does not match package manifest"
        )
    for key in (
        "base_model_sha256",
        "canary_sha256",
        "prompt_template_sha256",
        "decode_sha256",
    ):
        if not isinstance(manifest.get(key), str) or not manifest[key]:
            raise ValueError(f"Run manifest missing {key}")
    adapter_hashes = manifest.get("adapter_sha256")
    if not isinstance(adapter_hashes, dict) or set(adapter_hashes) != set(ADAPTER_LABELS):
        raise ValueError("Run manifest adapter_sha256 is incomplete")
    prompt_template = manifest.get("prompt_template")
    decode = manifest.get("decode")
    if not isinstance(prompt_template, dict) or not isinstance(decode, dict):
        raise TypeError("Run manifest prompt_template and decode must be objects")
    if sha256_text(canonical_json(prompt_template)) != manifest["prompt_template_sha256"]:
        raise ValueError("Run manifest prompt_template_sha256 is invalid")
    if sha256_text(canonical_json(decode)) != manifest["decode_sha256"]:
        raise ValueError("Run manifest decode_sha256 is invalid")

    inference = rows[1:]
    expected_record_count = len(ADAPTER_LABELS) * len(canary_rows)
    if len(inference) != expected_record_count:
        raise ValueError(
            "Incomplete evaluation coverage: expected "
            f"{expected_record_count} inference records, found {len(inference)}"
        )
    canary_by_id = {str(row["example_id"]): row for row in canary_rows}
    expected_keys: set[tuple[str, str]] = set()
    validated: list[dict[str, Any]] = []
    for index, row in enumerate(inference, start=2):
        if row.get("record_type") != "inference":
            raise ValueError(f"Record {index} is not an inference record")
        if row.get("contract_version") != CONTRACT_VERSION:
            raise ValueError(f"Record {index} has incompatible contract_version")
        if row.get("run_id") != manifest.get("run_id"):
            raise ValueError(f"Record {index} belongs to a different run")
        label = row.get("adapter_label")
        example_id = row.get("example_id")
        if label not in ADAPTER_LABELS or not isinstance(example_id, str):
            raise ValueError(f"Record {index} has invalid adapter_label or example_id")
        if example_id not in canary_by_id:
            raise ValueError(f"Record {index} references unknown canary example_id")
        for key in (
            "category",
            "evaluation_slice",
            "prompt_sha256",
            "expected_answer",
            "expected_answer_normalized",
            "raw_output",
        ):
            if not isinstance(row.get(key), str):
                raise TypeError(f"Record {index} {key} must be a string")
        for key in (
            "extracted_answer",
            "extracted_answer_normalized",
            "failure_reason",
            "runtime_failure_reason",
        ):
            if row.get(key) is not None and not isinstance(row.get(key), str):
                raise TypeError(f"Record {index} {key} must be a string or null")
        for key in ("latency_seconds", "prompt_tokens", "completion_tokens", "completion_tokens_per_second"):
            if row.get(key) is not None and not isinstance(row.get(key), (int, float)):
                raise TypeError(f"Record {index} {key} must be numeric or null")
        key = (label, example_id)
        if key in expected_keys:
            raise ValueError(f"Duplicate adapter/example record {key}")
        expected_keys.add(key)
        provenance = row.get("provenance")
        if not isinstance(provenance, dict):
            raise TypeError(f"Record {index} is missing provenance")
        required = {
            "adapter_sha256": adapter_hashes[label],
            "base_model_sha256": manifest["base_model_sha256"],
            "canary_sha256": manifest["canary_sha256"],
            "prompt_template_sha256": manifest["prompt_template_sha256"],
            "decode_sha256": manifest["decode_sha256"],
        }
        if any(provenance.get(name) != value for name, value in required.items()):
            raise ValueError(f"Record {index} provenance does not match run manifest")
        canary = canary_by_id[example_id]
        expected_answer = str(canary["expected_answer"])
        expected_normalized = normalize_answer(expected_answer)
        canary_fields = {
            "category": canary["category"],
            "evaluation_slice": canary["evaluation_slice"],
            "prompt_sha256": canary["prompt_sha256"],
            "expected_answer": expected_answer,
            "expected_answer_normalized": expected_normalized,
        }
        for field, expected_value in canary_fields.items():
            if row.get(field) != expected_value:
                raise ValueError(
                    f"Record {index} {field} does not match frozen canary"
                )

        extracted_answer, extraction_failure = extract_boxed_answer(row["raw_output"])
        extracted_normalized = (
            normalize_answer(extracted_answer) if extracted_answer is not None else None
        )
        recomputed_correct = extracted_normalized == expected_normalized
        recomputed_fields = {
            "extracted_answer": extracted_answer,
            "extracted_answer_normalized": extracted_normalized,
            "failure_reason": extraction_failure,
            "is_correct": recomputed_correct,
        }
        for field, expected_value in recomputed_fields.items():
            if row.get(field) != expected_value:
                raise ValueError(
                    f"Record {index} {field} does not match recomputation from raw_output"
                )
        validated.append(dict(row))

    expected_keys_full = {
        (label, example_id)
        for label in ADAPTER_LABELS
        for example_id in canary_by_id
    }
    if expected_keys != expected_keys_full:
        missing = sorted(expected_keys_full - expected_keys)
        extra = sorted(expected_keys - expected_keys_full)
        raise ValueError(
            f"Incomplete evaluation coverage: missing={missing[:10]}, extra={extra[:10]}"
        )
    return manifest, validated


def _adapter_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row["category"])].append(row)
        by_slice[str(row["evaluation_slice"])].append(row)
    category_report = {
        category: {
            "count": len(group),
            "scored_count": sum(isinstance(row["is_correct"], bool) for row in group),
            "accuracy": _accuracy(group),
            "accuracy_pp": _percent(_accuracy(group)),
        }
        for category, group in sorted(by_category.items())
    }
    retained_accuracies = [
        _accuracy([row for row in group if row["evaluation_slice"] == "retained"])
        for group in by_category.values()
        if any(row["evaluation_slice"] == "retained" for row in group)
    ]
    retained_accuracies = [value for value in retained_accuracies if value is not None]
    latencies = [float(row["latency_seconds"]) for row in rows if row.get("latency_seconds") is not None]
    completion_tokens = sum(int(row["completion_tokens"]) for row in rows if row.get("completion_tokens") is not None)
    total_latency = sum(latencies)
    return {
        "record_count": len(rows),
        "scored_count": sum(isinstance(row["is_correct"], bool) for row in rows),
        "failure_count": sum(row.get("failure_reason") is not None for row in rows),
        "overall_accuracy": _accuracy(rows),
        "overall_accuracy_pp": _percent(_accuracy(rows)),
        "by_category": category_report,
        "target_bit_accuracy": _accuracy(by_slice["target_bit"]),
        "target_bit_accuracy_pp": _percent(_accuracy(by_slice["target_bit"])),
        "target_bit_count": len(by_slice["target_bit"]),
        "retained_macro_accuracy": (
            sum(retained_accuracies) / len(retained_accuracies)
            if retained_accuracies
            else None
        ),
        "retained_macro_accuracy_pp": _percent(
            sum(retained_accuracies) / len(retained_accuracies)
            if retained_accuracies
            else None
        ),
        "retained_category_count": len(retained_accuracies),
        "latency_seconds": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
        },
        "completion_tokens": completion_tokens,
        "completion_tokens_per_second": (
            completion_tokens / total_latency if total_latency > 0 else None
        ),
    }


def score(*, input_path: Path, package_root: Path = PACKAGE_ROOT) -> dict[str, Any]:
    canary_manifest_path = package_root / "eval" / "manifest.json"
    frozen_manifest, canary_rows, canary_path = load_frozen_canary(package_root)
    rule = frozen_manifest["selection_rule"]
    bootstrap_seed = int(rule["bootstrap_seed"])
    bootstrap_samples = int(rule["bootstrap_samples"])
    manifest, rows = _validate_records(
        read_jsonl(input_path),
        frozen_manifest=frozen_manifest,
        canary_rows=canary_rows,
        canary_path=canary_path,
        canary_manifest_path=canary_manifest_path,
    )
    per_adapter: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        per_adapter[str(row["adapter_label"])].append(row)
    expected_ids = {row["example_id"] for row in per_adapter[BASELINE_LABEL]}
    if not expected_ids:
        raise ValueError("Baseline has no examples")
    for label in ADAPTER_LABELS:
        actual_ids = {row["example_id"] for row in per_adapter[label]}
        if actual_ids != expected_ids:
            raise ValueError(f"{label} does not cover exactly the baseline example IDs")

    baseline_descriptors = {
        row["example_id"]: (
            row["category"],
            row["evaluation_slice"],
            row["prompt_sha256"],
            row["expected_answer_normalized"],
        )
        for row in per_adapter[BASELINE_LABEL]
    }
    for label in ADAPTER_LABELS[1:]:
        for row in per_adapter[label]:
            descriptor = (
                row["category"],
                row["evaluation_slice"],
                row["prompt_sha256"],
                row["expected_answer_normalized"],
            )
            if descriptor != baseline_descriptors[row["example_id"]]:
                raise ValueError(f"{label} does not match baseline example metadata")

    summaries = {label: _adapter_summary(per_adapter[label]) for label in ADAPTER_LABELS}
    baseline_by_id = {row["example_id"]: row for row in per_adapter[BASELINE_LABEL]}
    comparisons: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    minimum_target = float(rule["minimum_target_bit_improvement_pp"])
    maximum_retained_loss = float(rule["maximum_retained_macro_accuracy_loss_pp"])

    for label in ADAPTER_LABELS[1:]:
        candidate_by_id = {row["example_id"]: row for row in per_adapter[label]}
        target_ids = sorted(
            example_id
            for example_id, row in baseline_by_id.items()
            if row["evaluation_slice"] == "target_bit"
        )
        target_baseline = [baseline_by_id[item]["is_correct"] for item in target_ids]
        target_candidate = [candidate_by_id[item]["is_correct"] for item in target_ids]
        complete_target = all(isinstance(value, bool) for value in target_baseline + target_candidate)
        paired = {"wins": 0, "losses": 0, "unchanged": 0}
        if complete_target:
            for candidate_value, baseline_value in zip(target_candidate, target_baseline, strict=True):
                if candidate_value and not baseline_value:
                    paired["wins"] += 1
                elif baseline_value and not candidate_value:
                    paired["losses"] += 1
                else:
                    paired["unchanged"] += 1
            ci = _bootstrap_delta_ci(
                [bool(value) for value in target_candidate],
                [bool(value) for value in target_baseline],
                seed=bootstrap_seed,
                samples=bootstrap_samples,
            )
        else:
            ci = {"samples": bootstrap_samples, "lower_pp": None, "upper_pp": None}
        target_delta = (
            summaries[label]["target_bit_accuracy_pp"]
            - summaries[BASELINE_LABEL]["target_bit_accuracy_pp"]
            if summaries[label]["target_bit_accuracy_pp"] is not None
            and summaries[BASELINE_LABEL]["target_bit_accuracy_pp"] is not None
            else None
        )
        retained_delta = (
            summaries[label]["retained_macro_accuracy_pp"]
            - summaries[BASELINE_LABEL]["retained_macro_accuracy_pp"]
            if summaries[label]["retained_macro_accuracy_pp"] is not None
            and summaries[BASELINE_LABEL]["retained_macro_accuracy_pp"] is not None
            else None
        )
        complete = summaries[label]["scored_count"] == summaries[label]["record_count"] and summaries[BASELINE_LABEL]["scored_count"] == summaries[BASELINE_LABEL]["record_count"]
        eligible = bool(
            complete
            and target_delta is not None
            and retained_delta is not None
            and target_delta >= minimum_target
            and ci["lower_pp"] is not None
            and float(ci["lower_pp"]) > 0
            and retained_delta >= -maximum_retained_loss
        )
        comparison = {
            "paired_target_bit": paired,
            "target_bit_delta_pp": target_delta,
            "retained_macro_delta_pp": retained_delta,
            "paired_bootstrap_95_ci_pp": ci,
            "complete": complete,
            "meets_predeclared_rule": eligible,
        }
        comparisons[label] = comparison
        if eligible:
            candidates.append(
                {
                    "label": label,
                    "target_bit_accuracy_pp": summaries[label]["target_bit_accuracy_pp"],
                    "retained_macro_accuracy_pp": summaries[label]["retained_macro_accuracy_pp"],
                    "comparison": comparison,
                }
            )

    candidates.sort(
        key=lambda item: (
            -float(item["target_bit_accuracy_pp"]),
            -float(item["retained_macro_accuracy_pp"]),
            item["label"],
        )
    )
    selection = {
        "rule": {
            "target_bit_improvement_pp_gte": minimum_target,
            "paired_bootstrap_95_ci_lower_pp_gt": 0.0,
            "retained_macro_accuracy_loss_pp_lte": maximum_retained_loss,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_samples": bootstrap_samples,
        },
        "selected_adapter": candidates[0]["label"] if candidates else None,
        "status": "selected" if candidates else "not_selected",
        "eligible_adapters": [candidate["label"] for candidate in candidates],
        "reason": (
            "Highest target-bit accuracy among candidates satisfying the predeclared rule."
            if candidates
            else "No checkpoint satisfied the predeclared target improvement, confidence, retention, and complete-coverage requirements."
        ),
    }
    return {
        "contract_version": CONTRACT_VERSION,
        "input": str(input_path),
        "run_manifest": manifest,
        "adapter_summaries": summaries,
        "comparisons_against_baseline_086": comparisons,
        "checkpoint_selection": selection,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output.exists():
        print(f"ERROR: refusing to overwrite existing output: {args.output}", file=sys.stderr)
        return 2
    try:
        report = score(
            input_path=args.input,
            package_root=PACKAGE_ROOT,
        )
    except Exception as exc:  # noqa: BLE001 - CLI must report all validation failures.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(canonical_json(report) + "\n", encoding="utf-8")
    print(
        "Checkpoint selection: "
        f"{report['checkpoint_selection']['status']} "
        f"{report['checkpoint_selection']['selected_adapter']}"
    )
    print(f"Wrote score report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
