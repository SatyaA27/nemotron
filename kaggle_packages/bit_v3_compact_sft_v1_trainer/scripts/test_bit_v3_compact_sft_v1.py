#!/usr/bin/env python3
"""Focused tests for the bit_v3_compact_sft_v1 trainer package."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = SCRIPT_DIR.parent
ROOT = PACKAGE_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import kaggle_train_lora as ktl  # noqa: E402


def load_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in (PACKAGE_DIR / "corpus.jsonl").read_text().splitlines()
    ]


def load_plan() -> ktl.PresetPlan:
    return ktl.select_preset(
        ktl.load_corpus_index(PACKAGE_DIR / "corpus.jsonl"),
        preset="bit_v3_compact_sft_v1",
        replay_count=800,
        seed=20260612,
        corpus_dir=PACKAGE_DIR / "corpus",
        max_seq_length=8192,
        replay_length_policy="fit_only",
        replay_quota_mode="available_proportional",
        target_count=800,
    )


def test_new_preset_exists() -> None:
    assert "bit_v3_compact_sft_v1" in ktl.PRESETS


def test_selection_uses_800_bit_and_800_replay() -> None:
    plan = load_plan()
    assert plan.rule_rows == 800
    assert plan.replay_rows == 800
    assert plan.total_rows == 1600


def test_replay_excludes_legacy_bit_rows() -> None:
    plan = load_plan()
    assert not [
        row for row in plan.replay_examples if row.category == "bit_manipulation"
    ]


def test_gravity_floor_is_enforced() -> None:
    plan = load_plan()
    assert sum(row.category == "gravity" for row in plan.replay_examples) >= 80


def test_every_bit_trace_comes_from_v3_reasoner_branch() -> None:
    rows = load_rows()
    bit_rows = [row for row in rows if row["source_kind"] == "bit_v3_compact"]
    assert bit_rows
    assert {row["source_branch"] for row in bit_rows} == {"reasoner-v3-improvements"}
    assert {row["reasoner_version"] for row in bit_rows} == {"v3-bit-compact"}


def test_every_accepted_bit_row_is_blind_verified() -> None:
    bit_rows = [row for row in load_rows() if row["source_kind"] == "bit_v3_compact"]
    assert all(row["verification_result"] == "passed" for row in bit_rows)
    assert all(row["blind_answer"] == row["answer"] for row in bit_rows)


def test_no_answer_anchoring_is_used() -> None:
    bit_rows = [row for row in load_rows() if row["source_kind"] == "bit_v3_compact"]
    assert all(row["answer_anchoring_used"] is False for row in bit_rows)


def test_no_duplicate_prompts_or_normalized_duplicates() -> None:
    bit_rows = [row for row in load_rows() if row["source_kind"] == "bit_v3_compact"]
    prompts = [row["normalized_prompt"] for row in bit_rows]
    assert len(prompts) == len(set(prompts))


def test_no_conflicting_prompt_answer_pairs() -> None:
    seen: dict[str, str] = {}
    for row in load_rows():
        normalized = row.get("normalized_prompt") or row["problem_id"]
        answer = row.get("answer", "")
        assert normalized not in seen or seen[normalized] == answer
        seen[normalized] = answer


def test_no_heldout_overlap() -> None:
    assert not [row for row in load_rows() if row.get("heldout_overlap")]


def test_every_selected_row_is_under_4096_tokens() -> None:
    assert max(row["token_count"] for row in load_rows()) <= 4096


def test_no_selected_row_is_truncated() -> None:
    plan = load_plan()
    _, truncation = ktl.tokenize_examples(
        plan.examples,
        corpus_dir=PACKAGE_DIR / "corpus",
        max_seq_length=8192,
    )
    assert truncation.truncated_examples == 0


def test_compact_traces_contain_exactly_one_final_boxed_answer() -> None:
    accepted = (
        ROOT / "data_candidate_pools" / "bit_v3_compact_sft_v1" / "accepted.jsonl"
    )
    rows = [json.loads(line) for line in accepted.read_text().splitlines()]
    assert len(rows) == 800
    for row in rows:
        boxes = re.findall(r"\\boxed\{([^}]*)\}", row["trace"])
        assert boxes == [row["answer"]], row["problem_id"]


def test_prefixes_report_new_checkpoint_row_counts() -> None:
    plan = load_plan()
    report = ktl.bit_v3_prefix_report(plan.examples)
    expected_rows = {12: 96, 24: 192, 36: 288, 48: 384, 60: 480}
    for step, rows in expected_rows.items():
        entry = report[step]
        assert entry["rows"] == rows
        assert "bit_v3_compact" in entry["source_counts"]
        assert "replay" in entry["source_counts"]
        assert entry["supervised_tokens_by_category"]
        assert entry["supervised_token_share_by_category"]


def test_gravity_replay_is_distributed_across_prefixes() -> None:
    plan = load_plan()
    report = ktl.bit_v3_prefix_report(plan.examples)
    for step in ktl.BIT_V3_PREFIX_STEPS:
        assert report[step]["category_counts"].get("gravity", 0) > 0


def test_bit_supervised_token_share_is_20_to_25_percent() -> None:
    stats = ktl.category_stats(load_plan().examples)
    bit = stats["bit_manipulation"]["unmasked_tokens"]
    total = sum(entry["unmasked_tokens"] for entry in stats.values())
    assert 0.20 <= bit / total <= 0.25


def test_label_alignment_remains_fixed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        corpus_dir = Path(tmp)
        pid = "alignment"
        (corpus_dir / pid).mkdir()
        with (corpus_dir / pid / "synthetic.jsonl").open("w") as f:
            f.write(json.dumps({"type": "masked", "tokens": [1, 2]}) + "\n")
            f.write(json.dumps({"type": "unmasked", "tokens": [3, 4]}) + "\n")
        example = ktl.CorpusExample(
            problem_id=pid,
            segment="synthetic.jsonl",
            category="bit_manipulation",
            masked_token_count=2,
            unmasked_token_count=2,
            token_count=4,
        )
        tokenized, _ = ktl.tokenize_examples(
            [example], corpus_dir=corpus_dir, max_seq_length=8
        )
    assert tokenized[0].input_ids == [1, 2, 3, 4]
    assert tokenized[0].labels == [-100, -100, 3, 4]


def test_checkpoint_callback_inherits_trainer_callback() -> None:
    assert issubclass(ktl.AdapterCheckpointCallback, ktl.TrainerCallback)


def test_import_time_help_succeeds() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "kaggle_train_lora.py"), "--help"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert result.returncode == 0, result.stderr
    assert "bit_v3_compact_sft_v1" in result.stdout


def test_checkpoints_trigger_only_12_through_48() -> None:
    assert ktl.BIT_V3_CHECKPOINT_STEPS == (12, 24, 36, 48)


def test_final_submission_zip_is_step_60_artifact() -> None:
    parser = ktl.build_parser()
    args = parser.parse_args(["--preset", "bit_v3_compact_sft_v1"])
    ktl.apply_preset_defaults(args)
    assert args.max_steps == 60
    assert args.output_zip == Path("/kaggle/working/submission.zip")
    assert "step_0060" not in str(args.output_zip)


def test_checkpoint_zip_contains_exactly_two_files_and_temp_removed() -> None:
    class FakeState:
        global_step = 12

    class FakeModel:
        def save_pretrained(self, path: Path, safe_serialization: bool = True) -> None:
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}")
            (Path(path) / "adapter_model.safetensors").write_bytes(b"fake")
            (Path(path) / "README.md").write_text("do not package")

    with tempfile.TemporaryDirectory() as tmp:
        callback = ktl.AdapterCheckpointCallback(Path(tmp))
        callback.on_step_end(None, FakeState(), None, model=FakeModel())
        zip_path = Path(tmp) / "step_0012_submission.zip"
        with zipfile.ZipFile(zip_path) as zf:
            names = sorted(zf.namelist())
        assert names == ["adapter_config.json", "adapter_model.safetensors"]
        assert not (Path(tmp) / ".tmp_step_0012_adapter").exists()
        manifest = json.loads((Path(tmp) / "checkpoint_manifest.json").read_text())
        assert manifest["saved"][0]["step"] == 12


def test_adapter_normalization_remaps_lm_head_and_removes_target_parameters() -> None:
    import torch
    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as tmp:
        adapter_dir = Path(tmp) / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "target_parameters": [
                        "mlp.experts.gate_up_proj",
                        "mlp.experts.down_proj",
                    ],
                }
            )
        )
        save_file(
            {
                "base_model.model.backbone.lm_head.base_layer.weight": torch.zeros(
                    2, 2
                ),
                "base_model.model.backbone.lm_head.lora_A.weight": torch.zeros(2, 2),
                "base_model.model.backbone.lm_head.lora_B.weight": torch.zeros(2, 2),
            },
            adapter_dir / "adapter_model.safetensors",
        )

        normalized_dir, report = ktl.normalize_adapter_for_peft(
            adapter_dir,
            Path(tmp),
        )
        keys = sorted(load_file(normalized_dir / "adapter_model.safetensors").keys())
        config = json.loads((normalized_dir / "adapter_config.json").read_text())

    assert keys == [
        "base_model.model.lm_head.base_layer.weight",
        "base_model.model.lm_head.lora_A.weight",
        "base_model.model.lm_head.lora_B.weight",
    ]
    assert "target_parameters" not in config
    assert report["remapped_lm_head_keys"] == [
        "base_model.model.backbone.lm_head.base_layer.weight -> base_model.model.lm_head.base_layer.weight",
        "base_model.model.backbone.lm_head.lora_A.weight -> base_model.model.lm_head.lora_A.weight",
        "base_model.model.backbone.lm_head.lora_B.weight -> base_model.model.lm_head.lora_B.weight",
    ]
    assert report["removed_incompatible_target_parameters"] == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def test_strict_validation_is_clean_after_lm_head_normalization() -> None:
    import torch
    from safetensors.torch import save_file

    class FakeModel:
        def __init__(self) -> None:
            self.params = [
                (
                    "base_model.model.lm_head.base_layer.weight",
                    torch.nn.Parameter(torch.zeros(2, 2), requires_grad=False),
                ),
                (
                    "base_model.model.lm_head.lora_A.default.weight",
                    torch.nn.Parameter(torch.zeros(2, 2), requires_grad=True),
                ),
                (
                    "base_model.model.lm_head.lora_B.default.weight",
                    torch.nn.Parameter(torch.zeros(2, 2), requires_grad=True),
                ),
            ]

        def named_parameters(self):
            return iter(self.params)

    with tempfile.TemporaryDirectory() as tmp:
        adapter_dir = Path(tmp) / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "target_parameters": [
                        "mlp.experts.gate_up_proj",
                        "mlp.experts.down_proj",
                    ],
                }
            )
        )
        save_file(
            {
                "base_model.model.backbone.lm_head.base_layer.weight": torch.zeros(
                    2, 2
                ),
                "base_model.model.backbone.lm_head.lora_A.weight": torch.zeros(2, 2),
                "base_model.model.backbone.lm_head.lora_B.weight": torch.zeros(2, 2),
            },
            adapter_dir / "adapter_model.safetensors",
        )
        normalized_dir, normalization = ktl.normalize_adapter_for_peft(
            adapter_dir,
            Path(tmp),
        )
        original_adapter = ktl.inspect_adapter_structure(
            normalized_dir,
            label="normalized",
        )
        loaded_adapter = ktl.inspect_loaded_adapter(FakeModel(), original_adapter)
        report = ktl.build_diagnostics_report(
            mode="test",
            original_adapter=original_adapter,
            loaded_adapter=loaded_adapter,
            mounted_adapter=normalization["mounted_adapter"],
            normalization=normalization,
            strict=True,
        )
        errors = ktl.validate_adapter_report(report)

    assert loaded_adapter["expected_adapter_tensors_missing"] == []
    assert loaded_adapter["unexpected_checkpoint_tensors"] == []
    assert loaded_adapter["unmatched_target_parameters"] == []
    assert errors == []


def test_existing_trainer_packages_remain_git_clean() -> None:
    probe = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        pytest.skip("Package checkout has no Git metadata")
    paths = [
        "kaggle_packages/cryptarithm_specialist_v1_trainer",
        "kaggle_packages/cryptarithm_specialist_v1_trainer.zip",
    ]
    result = subprocess.run(
        ["git", "diff", "--quiet", "--", *paths],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0


def main() -> int:
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
    print("OK bit_v3_compact_sft_v1 tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
