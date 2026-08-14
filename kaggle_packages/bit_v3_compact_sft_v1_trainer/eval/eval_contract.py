"""Shared, dependency-free contract for multi-adapter evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "nemotron_multi_adapter_eval_v1"
CANARY_VERSION = "heldout_canary_v1"
ADAPTER_LABELS = ("baseline_086", "step12", "step24", "step36", "step48", "step60")
EVALUATION_SLICES = ("target_bit", "retained")
PROMPT_TEMPLATE_ID = "nemotron_user_v1"
REQUIRED_SELECTION_RULE = {
    "baseline_label": "baseline_086",
    "minimum_target_bit_improvement_pp": 3.0,
    "bootstrap_confidence": 0.95,
    "bootstrap_seed": 20260612,
    "bootstrap_samples": 10_000,
    "maximum_retained_macro_accuracy_loss_pp": 1.0,
    "candidate_labels": ["step12", "step24", "step36", "step48", "step60"],
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: Path) -> str:
    """Hash a directory deterministically, including names and file contents."""
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        raise FileNotFoundError(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if not child.is_file():
            continue
        relative = child.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def normalize_answer(value: str) -> str:
    return normalize_text(value)


def extract_boxed_answer(text: str) -> tuple[str | None, str | None]:
    """Return the final balanced ``\\boxed{...}`` answer or a failure reason."""
    starts = [match.start() for match in re.finditer(r"\\boxed\{", text)]
    if not starts:
        return None, "missing_boxed_answer"
    answers: list[str] = []
    for start in starts:
        index = start + len("\\boxed{")
        depth = 1
        end = index
        while end < len(text) and depth:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        if depth == 0:
            answers.append(text[index : end - 1])
    if not answers:
        return None, "unbalanced_boxed_answer"
    answer = normalize_answer(answers[-1])
    if not answer:
        return None, "empty_boxed_answer"
    return answer, None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def validate_adapter_specs(specs: Iterable[str]) -> dict[str, Path]:
    adapters: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Adapter must be LABEL=PATH, got {spec!r}")
        label, raw_path = spec.split("=", 1)
        if label in adapters:
            raise ValueError(f"Duplicate adapter label: {label}")
        if label not in ADAPTER_LABELS:
            raise ValueError(f"Unknown adapter label: {label}")
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Adapter archive not found: {path}")
        adapters[label] = path
    if tuple(adapters) != ADAPTER_LABELS:
        missing = sorted(set(ADAPTER_LABELS) - set(adapters))
        extra = sorted(set(adapters) - set(ADAPTER_LABELS))
        raise ValueError(
            "Evaluation requires exactly baseline_086 plus steps 12/24/36/48/60; "
            f"missing={missing}, extra={extra}"
        )
    return adapters


def _require_string(row: dict[str, Any], key: str, context: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context}: {key} must be a non-empty string")
    return value


def validate_canary_row(row: dict[str, Any], *, context: str) -> None:
    for key in ("example_id", "category", "prompt", "expected_answer"):
        _require_string(row, key, context)
    if row.get("evaluation_slice") not in EVALUATION_SLICES:
        raise ValueError(
            f"{context}: evaluation_slice must be one of {EVALUATION_SLICES}"
        )
    prompt_hash = _require_string(row, "prompt_sha256", context)
    if prompt_hash != sha256_text(normalize_text(str(row["prompt"]))):
        raise ValueError(f"{context}: prompt_sha256 does not match normalized prompt")
    provenance = row.get("provenance")
    if not isinstance(provenance, dict):
        raise TypeError(f"{context}: provenance must be an object")
    for key in (
        "source_artifact",
        "source_sha256",
        "source_problem_id",
        "source_rule_id",
        "overlap_report_sha256",
    ):
        _require_string(provenance, key, context)
    if provenance.get("training_prompt_overlap") is not False:
        raise ValueError(f"{context}: training_prompt_overlap must be false")
    if provenance.get("canonical_rule_overlap") is not False:
        raise ValueError(f"{context}: canonical_rule_overlap must be false")


def load_frozen_canary(
    package_root: Path,
    manifest_path: Path | None = None,
    canary_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], Path]:
    eval_dir = package_root / "eval"
    expected_manifest_path = eval_dir / "manifest.json"
    manifest_path = manifest_path or expected_manifest_path
    if manifest_path.resolve() != expected_manifest_path.resolve():
        raise ValueError("Evaluation manifest must be the package-local eval/manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract_version") != CONTRACT_VERSION:
        raise ValueError("Evaluation manifest has an unsupported contract_version")
    if manifest.get("canary_version") != CANARY_VERSION:
        raise ValueError("Evaluation manifest has an unsupported canary_version")
    if manifest.get("status") != "frozen":
        raise RuntimeError(
            "Refusing evaluation: manifest status is not 'frozen'. Materialize a "
            "package-local canary with the documented provenance and overlap evidence."
        )
    if manifest.get("selection_rule") != REQUIRED_SELECTION_RULE:
        raise ValueError("Frozen manifest selection_rule does not match the v1 contract")
    for key in (
        "source_artifact",
        "source_sha256",
        "train_corpus_sha256",
        "training_prompt_set_sha256",
        "overlap_report_sha256",
    ):
        value = manifest.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Frozen manifest is missing required provenance field {key}")
    expected_path = eval_dir / str(manifest.get("canary_path", ""))
    canary_path = canary_path or expected_path
    if canary_path.resolve() != expected_path.resolve():
        raise ValueError("Canary path must match the frozen manifest")
    if not canary_path.is_file():
        raise FileNotFoundError(f"Frozen canary not found: {canary_path}")
    actual_hash = sha256_file(canary_path)
    if actual_hash != manifest.get("canary_sha256"):
        raise ValueError("Frozen canary SHA-256 does not match manifest")
    rows = read_jsonl(canary_path)
    if not rows:
        raise ValueError("Frozen canary is empty")
    if len(rows) != manifest.get("record_count"):
        raise ValueError("Frozen canary record count does not match manifest")
    ids: set[str] = set()
    for index, row in enumerate(rows, start=1):
        context = f"{canary_path}:{index}"
        validate_canary_row(row, context=context)
        example_id = str(row["example_id"])
        if example_id in ids:
            raise ValueError(f"{context}: duplicate example_id {example_id!r}")
        ids.add(example_id)
    slices = {str(row["evaluation_slice"]) for row in rows}
    if set(EVALUATION_SLICES) - slices:
        raise ValueError("Frozen canary must contain target_bit and retained examples")
    return manifest, rows, canary_path


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    if not 0 <= percentile_value <= 100:
        raise ValueError("percentile must be in [0, 100]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction
