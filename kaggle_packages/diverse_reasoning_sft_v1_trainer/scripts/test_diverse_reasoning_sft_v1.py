"""Focused local tests for the diverse_reasoning_sft_v1 trainer package.

Run from the repository root:

    uv run --frozen pytest \
        kaggle_packages/diverse_reasoning_sft_v1_trainer/scripts/test_diverse_reasoning_sft_v1.py -q
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent.parent
CORPUS_INDEX = PACKAGE_DIR / "corpus.jsonl"
CORPUS_DIR = PACKAGE_DIR / "corpus"
MANIFEST = PACKAGE_DIR / "manifest.json"
SELECTED_ROWS = (
    REPO_ROOT
    / "data_candidate_pools/diverse_reasoning_v1/safe_mix_preview/selected_rows.jsonl"
)

TARGET_CATEGORIES = ("bit_manipulation", "cryptarithm_guess", "cryptarithm_deduce")
REPLAY_CATEGORIES = (
    "cipher",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "gravity",
    "numeral",
    "unit_conversion",
)
EXPECTED_COUNTS = {
    "bit_manipulation": 160,
    "cryptarithm_guess": 320,
    "cryptarithm_deduce": 320,
    "replay_other": 800,
}


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location(
        "kaggle_train_lora_diverse",
        PACKAGE_DIR / "scripts" / "kaggle_train_lora.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def trainer():
    return _load_trainer_module()


@pytest.fixture(scope="module")
def index_rows():
    return _load_jsonl(CORPUS_INDEX)


def _bucket(category: str) -> str:
    return category if category in TARGET_CATEGORIES else "replay_other"


def test_exact_row_counts(index_rows):
    counts = Counter(_bucket(r["category"]) for r in index_rows)
    assert dict(counts) == EXPECTED_COUNTS
    assert len(index_rows) == 1600


def test_no_target_leakage_into_replay(index_rows):
    replay = [r for r in index_rows if _bucket(r["category"]) == "replay_other"]
    assert len(replay) == 800
    assert all(r["category"] in REPLAY_CATEGORIES for r in replay)


def test_no_duplicate_rows(index_rows):
    pids = [r["problem_id"] for r in index_rows]
    assert len(pids) == len(set(pids))


def test_no_conflicting_prompt_answer_pairs():
    rows = _load_jsonl(SELECTED_ROWS)

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    seen: dict[str, str] = {}
    for row in rows:
        key = norm(row["prompt"])
        answer = norm(str(row["answer"]))
        assert seen.get(key, answer) == answer, (
            f"conflicting prompt->answer for {row['problem_id']}"
        )
        seen[key] = answer
    assert len(seen) == len(rows), "duplicate normalized prompts in selection"


def test_corpus_materialization_matches_index(index_rows):
    for entry in index_rows:
        assert entry["included"] is True
        segment = CORPUS_DIR / entry["problem_id"] / entry["segment"]
        assert segment.is_file(), f"missing segment file for {entry['problem_id']}"
        segs = _load_jsonl(segment)
        unmasked = sum(len(s["tokens"]) for s in segs if s["type"] == "unmasked")
        masked = sum(len(s["tokens"]) for s in segs if s["type"] != "unmasked")
        assert masked == entry["masked_token_count"]
        assert unmasked == entry["unmasked_token_count"]
        assert masked + unmasked == entry["token_count"]
        assert entry["token_count"] <= 8192


def test_preset_selects_all_rows_deterministically(trainer):
    examples = trainer.load_corpus_index(CORPUS_INDEX)
    assert len(examples) == 1600
    plans = [
        trainer.select_preset(
            examples,
            preset="diverse_reasoning_sft_v1",
            replay_count=None,
            seed=20260611,
            corpus_dir=CORPUS_DIR,
            max_seq_length=8192,
            replay_length_policy="fit_only",
            replay_quota_mode="public_proportional",
        )
        for _ in range(2)
    ]
    for plan in plans:
        assert len(plan.examples) == 1600
        assert plan.rule_rows == 800
        assert plan.replay_rows == 800
        counts = Counter(_bucket(e.category) for e in plan.examples)
        assert dict(counts) == EXPECTED_COUNTS
    order_a = [e.problem_id for e in plans[0].examples]
    order_b = [e.problem_id for e in plans[1].examples]
    assert order_a == order_b, "selection is not deterministic for a fixed seed"


def test_preset_defaults(trainer):
    parser = trainer.build_parser()
    args = parser.parse_args(["--preset", "diverse_reasoning_sft_v1", "--dry-run"])
    trainer.apply_preset_defaults(args)
    assert args.max_seq_length == 8192
    assert args.max_steps == 40
    assert args.gradient_accumulation_steps == 1
    assert args.learning_rate == 5e-6
    assert args.replay_length_policy == "fit_only"
    assert args.replay_quota_mode == "public_proportional"


def test_output_zip_contains_exactly_two_files(trainer, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"stub")
    (adapter_dir / "README.md").write_text("must not be packaged")
    output_zip = tmp_path / "submission.zip"
    trainer.save_adapter_zip(adapter_dir, output_zip)
    with zipfile.ZipFile(output_zip) as archive:
        assert sorted(archive.namelist()) == [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]
        assert archive.testzip() is None


def test_output_zip_requires_adapter_files(trainer, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        trainer.save_adapter_zip(adapter_dir, tmp_path / "submission.zip")


def test_no_experimental_peft_code():
    forbidden = (
        "explicit_load_lora_tensors",
        "load_state_dict",
        "adapter_roundtrip_audit",
        "bootstrap_kaggle_env",
        "nemotron-vllm-mamba-wheelhouse",
    )
    for path in sorted((PACKAGE_DIR / "scripts").glob("*.py")):
        if path.name.startswith("test_"):
            continue  # the forbidden list itself lives here
        text = path.read_text()
        for token in forbidden:
            assert token not in text, f"{token!r} found in {path.name}"


def test_manifest_reports_required_composition():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["row_counts"] == EXPECTED_COUNTS
    assert manifest["total_rows"] == 1600
    assert manifest["rows_exceeding_token_limit"] == 0
    assert manifest["max_sequence_length"] <= 8192
    assert sum(manifest["replay_category_breakdown"].values()) == 800
    assert set(manifest["replay_category_breakdown"]) <= set(REPLAY_CATEGORIES)
