from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PACKAGE_ROOT / "eval"
SCRIPT_DIR = PACKAGE_ROOT / "scripts"
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import build_bit_v3_compact_corpus as corpus_builder  # noqa: E402
import eval_contract as contract  # noqa: E402
import score_outputs  # noqa: E402


def _canary_rows() -> list[dict]:
    specifications = [
        ("bit-1", "bit_manipulation", "target_bit"),
        ("bit-2", "bit_manipulation", "target_bit"),
        ("bit-3", "bit_manipulation", "target_bit"),
        ("bit-4", "bit_manipulation", "target_bit"),
        ("ret-1", "gravity", "retained"),
        ("ret-2", "gravity", "retained"),
    ]
    rows = []
    for example_id, category, evaluation_slice in specifications:
        prompt = f"Verified held-out prompt {example_id}"
        rows.append(
            {
                "example_id": example_id,
                "category": category,
                "evaluation_slice": evaluation_slice,
                "prompt": prompt,
                "prompt_sha256": contract.sha256_text(contract.normalize_text(prompt)),
                "expected_answer": "answer",
                "provenance": {
                    "source_artifact": "verified-heldout-v1",
                    "source_sha256": "1" * 64,
                    "source_problem_id": example_id,
                    "source_rule_id": f"rule-{example_id}",
                    "overlap_report_sha256": "2" * 64,
                    "training_prompt_overlap": False,
                    "canonical_rule_overlap": False,
                },
            }
        )
    return rows


def _materialize_frozen_package(tmp_path: Path) -> tuple[Path, list[dict]]:
    package_root = tmp_path / "package"
    eval_dir = package_root / "eval"
    eval_dir.mkdir(parents=True)
    canary_rows = _canary_rows()
    canary_path = eval_dir / "heldout_canary_v1.jsonl"
    contract.write_jsonl(canary_path, canary_rows)
    manifest = {
        "contract_version": contract.CONTRACT_VERSION,
        "canary_version": contract.CANARY_VERSION,
        "status": "frozen",
        "canary_path": canary_path.name,
        "canary_sha256": contract.sha256_file(canary_path),
        "record_count": len(canary_rows),
        "source_artifact": "verified-heldout-v1",
        "source_sha256": "1" * 64,
        "train_corpus_sha256": "3" * 64,
        "training_prompt_set_sha256": "4" * 64,
        "overlap_report_sha256": "2" * 64,
        "selection_rule": dict(contract.REQUIRED_SELECTION_RULE),
    }
    (eval_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return package_root, canary_rows


def _run_manifest(package_root: Path, canary_rows: list[dict]) -> dict:
    eval_dir = package_root / "eval"
    prompt_template = {"id": "test-template", "messages": ["{prompt}"]}
    decode = {
        "do_sample": False,
        "temperature": 0.0,
        "max_new_tokens": 32,
        "seed": 0,
        "use_cache": True,
    }
    return {
        "record_type": "run_manifest",
        "contract_version": contract.CONTRACT_VERSION,
        "run_id": "contract-test",
        "adapter_labels": list(contract.ADAPTER_LABELS),
        "adapter_sha256": {
            label: f"{index:064x}"
            for index, label in enumerate(contract.ADAPTER_LABELS, 1)
        },
        "base_model_sha256": "a" * 64,
        "canary_sha256": contract.sha256_file(
            eval_dir / "heldout_canary_v1.jsonl"
        ),
        "canary_record_count": len(canary_rows),
        "canary_manifest_sha256": contract.sha256_file(eval_dir / "manifest.json"),
        "prompt_template": prompt_template,
        "prompt_template_sha256": contract.sha256_text(
            contract.canonical_json(prompt_template)
        ),
        "decode": decode,
        "decode_sha256": contract.sha256_text(contract.canonical_json(decode)),
        "selection_rule": dict(contract.REQUIRED_SELECTION_RULE),
    }


def _result(
    manifest: dict,
    *,
    label: str,
    canary: dict,
    correct: bool,
) -> dict:
    raw_output = "\\boxed{answer}" if correct else "\\boxed{wrong}"
    extracted_answer, failure_reason = contract.extract_boxed_answer(raw_output)
    extracted_normalized = contract.normalize_answer(extracted_answer or "")
    expected_normalized = contract.normalize_answer(canary["expected_answer"])
    return {
        "record_type": "inference",
        "contract_version": contract.CONTRACT_VERSION,
        "run_id": manifest["run_id"],
        "adapter_label": label,
        "example_id": canary["example_id"],
        "category": canary["category"],
        "evaluation_slice": canary["evaluation_slice"],
        "prompt_sha256": canary["prompt_sha256"],
        "expected_answer": canary["expected_answer"],
        "expected_answer_normalized": expected_normalized,
        "raw_output": raw_output,
        "extracted_answer": extracted_answer,
        "extracted_answer_normalized": extracted_normalized,
        "is_correct": extracted_normalized == expected_normalized,
        "failure_reason": failure_reason,
        "runtime_failure_reason": None,
        "latency_seconds": 0.2,
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "completion_tokens_per_second": 20.0,
        "provenance": {
            "adapter_sha256": manifest["adapter_sha256"][label],
            "base_model_sha256": manifest["base_model_sha256"],
            "canary_sha256": manifest["canary_sha256"],
            "prompt_template_sha256": manifest["prompt_template_sha256"],
            "decode_sha256": manifest["decode_sha256"],
        },
    }


def _write_results(
    path: Path,
    package_root: Path,
    canary_rows: list[dict],
    candidate_results: dict[str, list[bool]],
) -> None:
    manifest = _run_manifest(package_root, canary_rows)
    baseline = [False, False, False, False, True, True]
    values = {"baseline_086": baseline, **candidate_results}
    rows = [manifest]
    for label in contract.ADAPTER_LABELS:
        for canary, correct in zip(canary_rows, values[label], strict=True):
            rows.append(
                _result(
                    manifest,
                    label=label,
                    canary=canary,
                    correct=correct,
                )
            )
    contract.write_jsonl(path, rows)


def _passing_candidates() -> dict[str, list[bool]]:
    return {
        "step12": [True, True, True, True, True, True],
        "step24": [True, False, False, False, True, True],
        "step36": [True, True, True, True, False, False],
        "step48": [False, False, False, False, True, True],
        "step60": [True, True, True, True, True, True],
    }


def test_extract_boxed_answer_handles_nested_braces() -> None:
    answer, failure = contract.extract_boxed_answer("x \\boxed{a_{b}} y \\boxed{final}")
    assert answer == "final"
    assert failure is None


def test_unmaterialized_manifest_refuses_to_load(tmp_path: Path) -> None:
    package_root = tmp_path / "package"
    eval_dir = package_root / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "manifest.json").write_text(
        json.dumps(
            {
                "contract_version": contract.CONTRACT_VERSION,
                "canary_version": contract.CANARY_VERSION,
                "status": "unmaterialized",
            }
        )
    )
    with pytest.raises(RuntimeError, match="Refusing evaluation"):
        contract.load_frozen_canary(package_root)


def test_score_selects_only_rule_passing_checkpoint(tmp_path: Path) -> None:
    package_root, canary_rows = _materialize_frozen_package(tmp_path)
    output = tmp_path / "outputs.jsonl"
    _write_results(output, package_root, canary_rows, _passing_candidates())
    report = score_outputs.score(input_path=output, package_root=package_root)
    assert report["checkpoint_selection"]["selected_adapter"] == "step12"
    assert report["comparisons_against_baseline_086"]["step12"][
        "paired_target_bit"
    ] == {"wins": 4, "losses": 0, "unchanged": 0}
    assert report["comparisons_against_baseline_086"]["step36"][
        "meets_predeclared_rule"
    ] is False


def test_score_rejects_truncated_full_coverage(tmp_path: Path) -> None:
    package_root, canary_rows = _materialize_frozen_package(tmp_path)
    output = tmp_path / "outputs.jsonl"
    _write_results(output, package_root, canary_rows, _passing_candidates())
    rows = contract.read_jsonl(output)
    seen: dict[str, int] = {}
    truncated = [rows[0]]
    for row in rows[1:]:
        label = row["adapter_label"]
        seen[label] = seen.get(label, 0) + 1
        if seen[label] <= 2:
            truncated.append(row)
    contract.write_jsonl(output, truncated)
    with pytest.raises(ValueError, match="Incomplete evaluation coverage"):
        score_outputs.score(input_path=output, package_root=package_root)


def test_score_rejects_forged_declared_canary_count(tmp_path: Path) -> None:
    package_root, canary_rows = _materialize_frozen_package(tmp_path)
    output = tmp_path / "outputs.jsonl"
    _write_results(output, package_root, canary_rows, _passing_candidates())
    rows = contract.read_jsonl(output)
    rows[0]["canary_record_count"] = 100
    contract.write_jsonl(output, rows)
    with pytest.raises(ValueError, match="canary_record_count does not match"):
        score_outputs.score(input_path=output, package_root=package_root)


def test_score_rejects_tampered_correctness_and_raw_output(tmp_path: Path) -> None:
    package_root, canary_rows = _materialize_frozen_package(tmp_path)
    output = tmp_path / "outputs.jsonl"
    _write_results(output, package_root, canary_rows, _passing_candidates())
    rows = contract.read_jsonl(output)
    target = next(
        row
        for row in rows
        if row.get("adapter_label") == "step12" and row.get("example_id") == "bit-1"
    )
    target["raw_output"] = "wrong output"
    target["is_correct"] = True
    contract.write_jsonl(output, rows)
    with pytest.raises(ValueError, match="does not match recomputation from raw_output"):
        score_outputs.score(input_path=output, package_root=package_root)


def test_score_rejects_mismatched_example_metadata(tmp_path: Path) -> None:
    package_root, canary_rows = _materialize_frozen_package(tmp_path)
    output = tmp_path / "outputs.jsonl"
    _write_results(output, package_root, canary_rows, _passing_candidates())
    rows = contract.read_jsonl(output)
    next(row for row in rows if row.get("adapter_label") == "step12")[
        "category"
    ] = "cipher"
    contract.write_jsonl(output, rows)
    with pytest.raises(ValueError, match="does not match frozen canary"):
        score_outputs.score(input_path=output, package_root=package_root)


def test_corpus_builder_rejects_arbitrary_canary_argument(tmp_path: Path) -> None:
    arbitrary = tmp_path / "attacker.jsonl"
    arbitrary.write_text('{"prompt":"not frozen"}\n')
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "build_bit_v3_compact_corpus.py"),
            "--heldout",
            str(arbitrary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "unrecognized arguments: --heldout" in result.stderr


def test_corpus_builder_rejects_unmaterialized_package_canary() -> None:
    with pytest.raises(RuntimeError, match="Refusing evaluation"):
        corpus_builder.load_heldout_prompts(PACKAGE_ROOT)


def test_score_rejects_bootstrap_seed_mismatch(tmp_path: Path) -> None:
    package_root, canary_rows = _materialize_frozen_package(tmp_path)
    output = tmp_path / "outputs.jsonl"
    _write_results(output, package_root, canary_rows, _passing_candidates())
    rows = contract.read_jsonl(output)
    rows[0]["selection_rule"]["bootstrap_seed"] = 7
    contract.write_jsonl(output, rows)
    with pytest.raises(ValueError, match="selection_rule does not match"):
        score_outputs.score(input_path=output, package_root=package_root)


def test_score_cli_has_no_bootstrap_override() -> None:
    with pytest.raises(SystemExit):
        score_outputs.parse_args(
            [
                "--input",
                "outputs.jsonl",
                "--output",
                "report.json",
                "--bootstrap-seed",
                "7",
            ]
        )
