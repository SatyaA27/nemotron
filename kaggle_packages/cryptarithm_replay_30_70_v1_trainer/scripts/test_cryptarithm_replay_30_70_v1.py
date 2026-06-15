"""Focused local tests for the cryptarithm_replay_30_70_v1 trainer package.

Run from the repository root:

    uv run --frozen pytest \
        kaggle_packages/cryptarithm_replay_30_70_v1_trainer/scripts -q
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers.trainer_callback import TrainerCallback

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent.parent
CORPUS_INDEX = PACKAGE_DIR / "corpus.jsonl"
CORPUS_DIR = PACKAGE_DIR / "corpus"
MANIFEST = PACKAGE_DIR / "manifest.json"
SELECTED_ROWS = PACKAGE_DIR / "selection_preview" / "selected_rows.jsonl"
DIVERSE_DIR = REPO_ROOT / "kaggle_packages" / "diverse_reasoning_sft_v1_trainer"
DIVERSE_ZIP = REPO_ROOT / "kaggle_packages" / "diverse_reasoning_sft_v1_trainer.zip"

PRESET = "cryptarithm_replay_30_70_v1"
EXPECTED_ROW_COUNTS = {
    "cryptarithm_total": 480,
    "cryptarithm_deduce": 320,
    "cryptarithm_guess": 160,
    "replay": 1120,
}
EXPECTED_REPLAY_COUNTS = {
    "bit_manipulation": 254,
    "cipher": 293,
    "equation_numeric_deduce": 100,
    "equation_numeric_guess": 4,
    "gravity": 176,
    "numeral": 113,
    "unit_conversion": 180,
}
EXPECTED_PREFIXES = {
    10: {
        "rows": 80,
        "cryptarithm": 24,
        "replay": 56,
        "categories": {
            "bit_manipulation": 13,
            "cipher": 14,
            "cryptarithm_deduce": 16,
            "cryptarithm_guess": 8,
            "equation_numeric_deduce": 5,
            "gravity": 9,
            "numeral": 6,
            "unit_conversion": 9,
        },
    },
    20: {
        "rows": 160,
        "cryptarithm": 48,
        "replay": 112,
        "categories": {
            "bit_manipulation": 25,
            "cipher": 29,
            "cryptarithm_deduce": 32,
            "cryptarithm_guess": 16,
            "equation_numeric_deduce": 10,
            "equation_numeric_guess": 1,
            "gravity": 18,
            "numeral": 11,
            "unit_conversion": 18,
        },
    },
    30: {
        "rows": 240,
        "cryptarithm": 72,
        "replay": 168,
        "categories": {
            "bit_manipulation": 38,
            "cipher": 44,
            "cryptarithm_deduce": 48,
            "cryptarithm_guess": 24,
            "equation_numeric_deduce": 15,
            "equation_numeric_guess": 1,
            "gravity": 26,
            "numeral": 17,
            "unit_conversion": 27,
        },
    },
    40: {
        "rows": 320,
        "cryptarithm": 96,
        "replay": 224,
        "categories": {
            "bit_manipulation": 51,
            "cipher": 59,
            "cryptarithm_deduce": 64,
            "cryptarithm_guess": 32,
            "equation_numeric_deduce": 20,
            "equation_numeric_guess": 1,
            "gravity": 35,
            "numeral": 22,
            "unit_conversion": 36,
        },
    },
    50: {
        "rows": 400,
        "cryptarithm": 120,
        "replay": 280,
        "categories": {
            "bit_manipulation": 64,
            "cipher": 73,
            "cryptarithm_deduce": 80,
            "cryptarithm_guess": 40,
            "equation_numeric_deduce": 25,
            "equation_numeric_guess": 1,
            "gravity": 44,
            "numeral": 28,
            "unit_conversion": 45,
        },
    },
    60: {
        "rows": 480,
        "cryptarithm": 144,
        "replay": 336,
        "categories": {
            "bit_manipulation": 76,
            "cipher": 88,
            "cryptarithm_deduce": 96,
            "cryptarithm_guess": 48,
            "equation_numeric_deduce": 30,
            "equation_numeric_guess": 1,
            "gravity": 53,
            "numeral": 34,
            "unit_conversion": 54,
        },
    },
}


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location(
        "kaggle_train_lora_crypt_replay",
        PACKAGE_DIR / "scripts" / "kaggle_train_lora.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture(scope="module")
def trainer():
    return _load_trainer_module()


@pytest.fixture(scope="module")
def index_rows():
    return _load_jsonl(CORPUS_INDEX)


@pytest.fixture(scope="module")
def selected_rows():
    return _load_jsonl(SELECTED_ROWS)


@pytest.fixture(scope="module")
def plan(trainer):
    examples = trainer.load_corpus_index(CORPUS_INDEX)
    return trainer.select_preset(
        examples,
        preset=PRESET,
        replay_count=1120,
        seed=20260612,
        corpus_dir=CORPUS_DIR,
        max_seq_length=8192,
        replay_length_policy="fit_only",
        replay_quota_mode="available_proportional",
    )


def test_preset_exists(trainer):
    assert PRESET in trainer.PRESETS
    parser = trainer.build_parser()
    args = parser.parse_args(["--preset", PRESET, "--dry-run"])
    trainer.apply_preset_defaults(args)
    assert args.max_seq_length == 8192
    assert args.max_steps == 60
    assert args.gradient_accumulation_steps == 8
    assert args.learning_rate == 5e-6
    assert args.selection_seed == 20260612
    assert args.save_adapter_steps == "10,20,30,40,50,60"
    assert args.adapter_checkpoint_dir == Path(
        "/kaggle/working/crypt30_replay70_checkpoints"
    )


def test_exact_selection_counts(index_rows, selected_rows, plan):
    assert len(index_rows) == 1600
    assert len(selected_rows) == 1600
    assert len(plan.examples) == 1600
    assert plan.rule_rows == 480
    assert plan.replay_rows == 1120
    counts = Counter(row["category"] for row in index_rows)
    assert counts["cryptarithm_deduce"] == 320
    assert counts["cryptarithm_guess"] == 160
    replay_total = sum(counts[category] for category in EXPECTED_REPLAY_COUNTS)
    assert replay_total == 1120
    assert {category: counts[category] for category in EXPECTED_REPLAY_COUNTS} == (
        EXPECTED_REPLAY_COUNTS
    )
    assert json.loads(MANIFEST.read_text())["row_counts"] == EXPECTED_ROW_COUNTS


def test_replay_has_no_cryptarithm_leakage(selected_rows, plan):
    replay_rows = [row for row in selected_rows if row["mix_bucket"] == "replay"]
    assert len(replay_rows) == 1120
    assert all(
        row["category"] not in {"cryptarithm_deduce", "cryptarithm_guess"}
        for row in replay_rows
    )
    assert all(
        example.category not in {"cryptarithm_deduce", "cryptarithm_guess"}
        for example in plan.replay_examples
    )


def test_selection_is_deterministic(trainer):
    examples = trainer.load_corpus_index(CORPUS_INDEX)
    plans = [
        trainer.select_preset(
            examples,
            preset=PRESET,
            replay_count=1120,
            seed=20260612,
            corpus_dir=CORPUS_DIR,
            max_seq_length=8192,
            replay_length_policy="fit_only",
            replay_quota_mode="available_proportional",
        )
        for _ in range(2)
    ]
    assert [example.problem_id for example in plans[0].examples] == [
        example.problem_id for example in plans[1].examples
    ]


def test_prefixes_are_representative(trainer, plan):
    rows = trainer.prefix_composition_rows(
        plan.examples,
        rows_per_step=8,
        steps=(10, 20, 30, 40, 50, 60),
    )
    for step, prefix_rows, counts in rows:
        expected = EXPECTED_PREFIXES[step]
        assert prefix_rows == expected["rows"]
        cryptarithm = trainer.cryptarithm_count(counts)
        assert cryptarithm == expected["cryptarithm"]
        assert prefix_rows - cryptarithm == expected["replay"]
        assert counts == expected["categories"]


def test_label_alignment_remains_fixed(trainer, index_rows):
    example = trainer.CorpusExample.from_row(index_rows[0])
    tokens, mask = trainer.load_tokens_for_example(example, CORPUS_DIR)
    tokenized, _ = trainer.tokenize_examples(
        [example],
        corpus_dir=CORPUS_DIR,
        max_seq_length=8192,
    )
    assert tokenized
    expected_labels = [
        token if train else -100 for token, train in zip(tokens, mask, strict=True)
    ]
    assert tokenized[0].input_ids == tokens
    assert tokenized[0].labels == expected_labels


def test_callback_inherits_trainer_callback(trainer):
    assert issubclass(trainer.AdapterCheckpointCallback, TrainerCallback)


def test_module_help_executes_successfully():
    result = subprocess.run(
        [
            sys.executable,
            str(PACKAGE_DIR / "scripts" / "kaggle_train_lora.py"),
            "--help",
        ],
        cwd=PACKAGE_DIR,
        capture_output=True,
        text=True,
        check=True,
    )
    assert PRESET in result.stdout


class FakeModel:
    def __init__(self) -> None:
        self.saved_dirs: list[Path] = []

    def save_pretrained(
        self, output_dir: Path, safe_serialization: bool = True
    ) -> None:
        assert safe_serialization is True
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "adapter_config.json").write_text("{}")
        (output_dir / "adapter_model.safetensors").write_bytes(b"stub")
        (output_dir / "README.md").write_text("not packaged")
        self.saved_dirs.append(output_dir)


def test_checkpoint_callback_saves_only_requested_steps_and_cleans_tmp(
    trainer, tmp_path
):
    callback = trainer.AdapterCheckpointCallback(
        save_steps=(10, 20, 30, 40, 50, 60),
        checkpoint_dir=tmp_path,
        rows_per_step=8,
        total_rows=1600,
        max_steps=60,
        output_zip=tmp_path / "submission.zip",
        min_free_bytes=0,
    )
    model = FakeModel()
    for step in range(1, 62):
        callback.on_step_end(
            None,
            SimpleNamespace(global_step=step),
            None,
            model=model,
        )
    zips = sorted(path.name for path in tmp_path.glob("step_*_submission.zip"))
    assert zips == [
        "step_0010_submission.zip",
        "step_0020_submission.zip",
        "step_0030_submission.zip",
        "step_0040_submission.zip",
        "step_0050_submission.zip",
        "step_0060_submission.zip",
    ]
    assert not list(tmp_path.glob(".tmp_step_*"))
    manifest = json.loads((tmp_path / "checkpoint_manifest.json").read_text())
    assert [entry["step"] for entry in manifest["checkpoints"]] == [
        10,
        20,
        30,
        40,
        50,
        60,
    ]


def test_checkpoint_zips_contain_exactly_required_files(tmp_path, trainer):
    callback = trainer.AdapterCheckpointCallback(
        save_steps=(10,),
        checkpoint_dir=tmp_path,
        rows_per_step=8,
        total_rows=1600,
        max_steps=60,
        output_zip=tmp_path / "submission.zip",
        min_free_bytes=0,
    )
    callback.on_step_end(
        None,
        SimpleNamespace(global_step=10),
        None,
        model=FakeModel(),
    )
    with zipfile.ZipFile(tmp_path / "step_0010_submission.zip") as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]


def test_existing_diverse_trainer_remains_byte_identical():
    assert _sha256(DIVERSE_ZIP) == (
        "ceecc713d7363b459d14f75f2190ae3a287721ad009f642942e38358b7721c1c"
    )
    subprocess.run(
        ["git", "diff", "--quiet", "--", str(DIVERSE_DIR), str(DIVERSE_ZIP)],
        cwd=REPO_ROOT,
        check=True,
    )
