from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts import kaggle_train_lora as ktl


def _write_segment(
    root: Path,
    problem_id: str,
    *,
    masked: list[int] | None = None,
    unmasked: list[int] | None = None,
) -> None:
    masked = masked or [10, 11]
    unmasked = unmasked or [12, 13, 14]
    segment_dir = root / problem_id
    segment_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"type": "masked", "tokens": masked},
        {"type": "unmasked", "tokens": unmasked},
    ]
    with (segment_dir / "synthetic.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _row(
    problem_id: str,
    category: str,
    *,
    included: bool = True,
    token_count: int = 5,
) -> dict[str, object]:
    return {
        "problem_id": problem_id,
        "segment": "synthetic.jsonl",
        "category": category,
        "masked_token_count": 2,
        "unmasked_token_count": 3,
        "token_count": token_count,
        "answer": "x",
        "included": included,
    }


def _write_valid_adapter(
    adapter: Path, *, target_parameters: list[str] | None = None
) -> None:
    import torch
    from safetensors.torch import save_file

    adapter.mkdir(parents=True, exist_ok=True)
    config = {
        "r": 2,
        "target_modules": ["q_proj"],
        "target_parameters": target_parameters or [],
    }
    (adapter / "adapter_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros(
                (2, 4)
            ),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros(
                (4, 2)
            ),
        },
        adapter / "adapter_model.safetensors",
    )


def _write_backbone_lm_head_adapter(adapter: Path) -> None:
    import torch
    from safetensors.torch import save_file

    adapter.mkdir(parents=True, exist_ok=True)
    config = {
        "r": 2,
        "target_modules": ["up_proj", "down_proj", "lm_head"],
        "target_parameters": [
            "mlp.experts.gate_up_proj",
            "mlp.experts.down_proj",
        ],
    }
    (adapter / "adapter_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.backbone.lm_head.base_layer.weight": torch.arange(
                6
            ).reshape(2, 3),
            "base_model.model.backbone.lm_head.lora_A.weight": torch.arange(8).reshape(
                2, 4
            ),
            "base_model.model.backbone.lm_head.lora_B.weight": torch.arange(
                8, 16
            ).reshape(4, 2),
            "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": torch.ones(
                (2, 4)
            ),
        },
        adapter / "adapter_model.safetensors",
    )


def _write_corpus(tmp_path: Path, rows: list[dict[str, object]]) -> tuple[Path, Path]:
    corpus_index = tmp_path / "corpus.jsonl"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    with corpus_index.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            _write_segment(corpus_dir, str(row["problem_id"]))
    return corpus_index, corpus_dir


def test_preset_selection_smoke_uses_8_rule_and_8_replay_rows() -> None:
    rows = [
        ktl.CorpusExample.from_row(_row(f"rule-{i}", "rule_induction"))
        for i in range(12)
    ]
    rows.extend(
        ktl.CorpusExample.from_row(_row(f"replay-{category}", category))
        for category in ktl.REPLAY_CATEGORIES
    )

    plan = ktl.select_preset(
        rows,
        preset="rule_induction_kaggle_smoke",
        replay_count=None,
        seed=7,
    )

    counts = {category: 0 for category in ("rule_induction", "replay")}
    for example in plan.examples:
        if example.category == "rule_induction":
            counts["rule_induction"] += 1
        else:
            counts["replay"] += 1
    assert plan.rule_rows == 8
    assert plan.replay_rows == 8
    assert counts == {"rule_induction": 8, "replay": 8}


def test_preset_selection_v1_uses_all_rule_rows_and_configurable_replay() -> None:
    rows = [
        ktl.CorpusExample.from_row(_row(f"rule-{i}", "rule_induction"))
        for i in range(11)
    ]
    rows.extend(
        ktl.CorpusExample.from_row(_row(f"replay-{i}", ktl.REPLAY_CATEGORIES[i % 3]))
        for i in range(10)
    )

    plan = ktl.select_preset(
        rows,
        preset="rule_induction_kaggle_v1",
        replay_count=5,
        seed=8,
    )

    assert plan.rule_rows == 11
    assert plan.replay_rows == 5
    assert len(plan.examples) == 16


def test_adapter_path_detection_supports_extracted_dir_and_zip(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_text("weights", encoding="utf-8")

    with ktl.resolved_adapter_dir(adapter, tmp_path) as resolved:
        assert resolved == adapter

    archive_path = tmp_path / "baseline_086.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(adapter / "adapter_config.json", "nested/adapter_config.json")
        archive.write(
            adapter / "adapter_model.safetensors",
            "nested/adapter_model.safetensors",
        )

    with ktl.resolved_adapter_dir(archive_path, tmp_path) as resolved:
        assert resolved is not None
        assert resolved.name == "nested"
        assert (resolved / "adapter_config.json").is_file()


def test_corpus_filtering_skips_excluded_rows(tmp_path: Path) -> None:
    corpus_index, _ = _write_corpus(
        tmp_path,
        [
            _row("keep", "rule_induction"),
            _row("drop", "rule_induction", included=False),
        ],
    )

    examples = ktl.load_corpus_index(corpus_index)

    assert [example.problem_id for example in examples] == ["keep"]


def test_truncation_accounting_and_masked_labels(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    _write_segment(
        corpus_dir,
        "long",
        masked=[101, 102],
        unmasked=[201, 202, 203],
    )
    example = ktl.CorpusExample.from_row(_row("long", "rule_induction"))

    tokenized, report = ktl.tokenize_examples(
        [example],
        corpus_dir=corpus_dir,
        max_seq_length=4,
    )

    assert report.original_lengths == [5]
    assert report.truncated_lengths == [4]
    assert report.truncated_examples == 1
    assert tokenized[0].input_ids == [101, 102, 201]
    assert tokenized[0].labels == [-100, 201, 202]


def test_output_zip_structure_is_evaluator_compatible(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "saved"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_text("weights", encoding="utf-8")
    (adapter_dir / "README.md").write_text("metadata", encoding="utf-8")
    output_zip = tmp_path / "rule_induction_smoke_adapter.zip"

    ktl.save_adapter_zip(adapter_dir, output_zip)

    with zipfile.ZipFile(output_zip) as archive:
        names = set(archive.namelist())
    assert "adapter_config.json" in names
    assert "adapter_model.safetensors" in names
    assert all(not name.startswith("saved/") for name in names)


def test_dry_run_validates_and_does_not_train(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    rows = [_row(f"rule-{i}", "rule_induction") for i in range(8)]
    rows.extend(_row(f"replay-{i}", ktl.REPLAY_CATEGORIES[i]) for i in range(8))
    corpus_index, corpus_dir = _write_corpus(tmp_path, rows)
    base_model = tmp_path / "base_model"
    base_model.mkdir()

    def fail_train(*_args, **_kwargs):
        raise AssertionError("dry run must not call train")

    monkeypatch.setattr(ktl, "train", fail_train)

    result = ktl.main(
        [
            "--preset",
            "rule_induction_kaggle_smoke",
            "--dry-run",
            "--base-model",
            str(base_model),
            "--corpus-index",
            str(corpus_index),
            "--corpus-dir",
            str(corpus_dir),
            "--output-dir",
            str(tmp_path / "out"),
            "--output-zip",
            str(tmp_path / "out.zip"),
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "DRY RUN" in output
    assert "model was not loaded" in output
    assert "Trainable tokenized examples: 16" in output


def test_roundtrip_only_argument_handling_does_not_need_corpus(
    tmp_path: Path, monkeypatch
) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_text("weights", encoding="utf-8")
    base_model = tmp_path / "base"
    base_model.mkdir()
    called = {}

    def fake_roundtrip(args, adapter_dir):
        called["adapter_dir"] = adapter_dir
        called["diagnostics_json"] = args.diagnostics_json
        return 0

    monkeypatch.setattr(ktl, "roundtrip_adapter", fake_roundtrip)

    result = ktl.main(
        [
            "--roundtrip-only",
            "--adapter-zip",
            str(adapter),
            "--base-model",
            str(base_model),
            "--output-dir",
            str(tmp_path / "out"),
            "--output-zip",
            str(tmp_path / "out.zip"),
        ]
    )

    assert result == 0
    assert called["adapter_dir"] == adapter
    assert called["diagnostics_json"] == ktl.DEFAULT_DIAGNOSTICS_JSON


def test_inspect_adapter_only_writes_diagnostics_without_base_model(
    tmp_path: Path, capsys
) -> None:
    adapter = tmp_path / "adapter"
    _write_valid_adapter(adapter, target_parameters=["mlp.experts.gate_up_proj"])
    diagnostics_json = tmp_path / "diagnostics.json"

    result = ktl.main(
        [
            "--inspect-adapter-only",
            "--adapter-zip",
            str(adapter),
            "--diagnostics-json",
            str(diagnostics_json),
        ]
    )

    output = capsys.readouterr().out
    report = json.loads(diagnostics_json.read_text(encoding="utf-8"))
    assert result == 0
    assert "original adapter config" in output
    assert report["mode"] == "inspect_adapter_only"
    assert report["original_adapter"]["safetensors_key_count"] == 2
    assert report["original_adapter"]["keys_containing"]["gate_up_proj"] == []


def test_diagnostics_json_structure_for_roundtrip_report(tmp_path: Path) -> None:
    original = tmp_path / "original"
    saved = tmp_path / "saved"
    _write_valid_adapter(original)
    _write_valid_adapter(saved)
    original_diag = ktl.inspect_adapter_structure(original, label="original")
    saved_diag = ktl.inspect_adapter_structure(saved, label="saved")
    loaded = {
        "matched_lora_target_modules": ["base_model.model.layer.q_proj"],
        "target_parameter_matches": {},
        "unmatched_target_parameters": [],
        "trainable_parameters_by_family": {"attention": 16},
        "expected_adapter_tensors": original_diag["safetensors_keys"],
        "expected_adapter_tensors_missing": [],
        "unexpected_checkpoint_tensors": [],
    }

    report = ktl.build_diagnostics_report(
        mode="roundtrip_only",
        original_adapter=original_diag,
        saved_adapter=saved_diag,
        loaded_adapter=loaded,
        strict=True,
    )
    errors = ktl.validate_adapter_report(report)

    assert errors == []
    assert report["comparison"]["same_keys"]
    assert report["loaded_saved_comparison"]["same_keys"]
    assert report["original_adapter"]["matched_lora_target_modules"]
    assert report["compatibility"]["strict"] is True


def test_strict_validation_fails_on_unmatched_target_parameters() -> None:
    report = ktl.build_diagnostics_report(
        mode="pre_training_validation",
        loaded_adapter={
            "matched_lora_target_modules": [],
            "target_parameter_matches": {"mlp.experts.gate_up_proj": []},
            "unmatched_target_parameters": ["mlp.experts.gate_up_proj"],
            "trainable_parameters_by_family": {},
            "expected_adapter_tensors": [],
            "expected_adapter_tensors_missing": [],
            "unexpected_checkpoint_tensors": [],
        },
        strict=True,
    )

    errors = ktl.validate_adapter_report(report)

    assert "target_parameters matched no model parameters" in errors[0]


def test_replay_fit_only_filtering_excludes_long_rows(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    short = ktl.CorpusExample.from_row(_row("short", "cipher", token_count=5))
    long = ktl.CorpusExample.from_row(_row("long", "cipher", token_count=5000))
    _write_segment(corpus_dir, "short", masked=[1], unmasked=[2, 3])
    _write_segment(corpus_dir, "long", masked=[1], unmasked=[2, 3])

    result = ktl.filter_replay_candidates(
        [short, long],
        corpus_dir=corpus_dir,
        max_seq_length=1024,
        replay_length_policy="fit_only",
        enforce_supervised_fit=True,
    )

    assert result.eligible == [short]
    assert result.excluded_length_count == 1
    assert result.excluded_supervised_count == 0


def test_replay_filter_rejects_when_truncation_removes_supervised_tokens(
    tmp_path: Path,
) -> None:
    corpus_dir = tmp_path / "corpus"
    replay = ktl.CorpusExample.from_row(_row("late-answer", "cipher", token_count=6))
    _write_segment(
        corpus_dir,
        "late-answer",
        masked=[1, 2, 3, 4],
        unmasked=[5, 6],
    )

    result = ktl.filter_replay_candidates(
        [replay],
        corpus_dir=corpus_dir,
        max_seq_length=4,
        replay_length_policy="allow_truncation",
        enforce_supervised_fit=True,
    )

    assert result.eligible == []
    assert result.excluded_length_count == 0
    assert result.excluded_supervised_count == 1


def test_bounded_pilot_dry_run_summary(tmp_path: Path, capsys) -> None:
    rows = [_row(f"rule-{i}", "rule_induction") for i in range(4)]
    rows.extend(
        _row(f"replay-{i}", ktl.REPLAY_CATEGORIES[i], token_count=5) for i in range(4)
    )
    rows.append(_row("too-long", "cipher", token_count=5000))
    corpus_index, corpus_dir = _write_corpus(tmp_path, rows)
    base_model = tmp_path / "base"
    base_model.mkdir()

    result = ktl.main(
        [
            "--preset",
            "rule_induction_kaggle_pilot",
            "--dry-run",
            "--base-model",
            str(base_model),
            "--corpus-index",
            str(corpus_index),
            "--corpus-dir",
            str(corpus_dir),
            "--seconds-per-step",
            "50.65",
            "--replay-quota-mode",
            "available_proportional",
            "--replay-count",
            "4",
        ]
    )

    output = capsys.readouterr().out
    assert result == 0
    assert "Preset: rule_induction_kaggle_pilot" in output
    assert "Selected rule_induction rows: 4" in output
    assert "Excluded replay rows due to length: 1" in output
    assert "Estimated training duration:" in output
    assert "Estimated duration with 8-minute model-load allowance:" in output


def test_public_replay_quota_preservation_for_512() -> None:
    rows = [ktl.CorpusExample.from_row(_row("rule", "rule_induction"))]
    for category, quota in ktl.PUBLIC_REPLAY_QUOTAS_512.items():
        rows.extend(
            ktl.CorpusExample.from_row(_row(f"{category}-{i}", category))
            for i in range(quota)
        )

    plan = ktl.select_preset(
        rows,
        preset="rule_induction_kaggle_pilot",
        replay_count=512,
        seed=1,
        max_seq_length=1024,
        replay_length_policy="fit_only",
        replay_quota_mode="public_proportional",
    )

    counts = {
        category: sum(
            1 for example in plan.replay_examples if example.category == category
        )
        for category in ktl.REPLAY_CATEGORIES
    }
    assert counts == ktl.PUBLIC_REPLAY_QUOTAS_512
    assert plan.replay_quotas == ktl.PUBLIC_REPLAY_QUOTAS_512


def test_public_replay_quota_failure_reports_length_stats() -> None:
    rows = [ktl.CorpusExample.from_row(_row("rule", "rule_induction"))]
    for category, quota in ktl.PUBLIC_REPLAY_QUOTAS_512.items():
        count = quota
        if category == "bit_manipulation":
            count = quota - 1
        rows.extend(
            ktl.CorpusExample.from_row(
                _row(f"{category}-{i}", category, token_count=1000 + i)
            )
            for i in range(count)
        )

    with pytest.raises(ValueError) as exc_info:
        ktl.select_preset(
            rows,
            preset="rule_induction_kaggle_pilot",
            replay_count=512,
            seed=1,
            max_seq_length=2048,
            replay_length_policy="fit_only",
            replay_quota_mode="public_proportional",
        )

    message = str(exc_info.value)
    assert "bit_manipulation" in message
    assert "requested quota=86" in message
    assert "safe rows available at 1024=" in message
    assert "safe rows available at 2048=" in message
    assert "safe rows available at 4096=" in message
    assert "minimum observed token length=" in message
    assert "p10=" in message
    assert "p50=" in message
    assert "p90=" in message


def test_lm_head_key_remapping(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    mounted = tmp_path / "mounted"
    _write_backbone_lm_head_adapter(mounted)

    normalized, report = ktl.normalize_adapter_for_peft(mounted, tmp_path)
    tensors = load_file(normalized / "adapter_model.safetensors")

    assert "base_model.model.lm_head.base_layer.weight" in tensors
    assert "base_model.model.lm_head.lora_A.weight" in tensors
    assert "base_model.model.lm_head.lora_B.weight" in tensors
    assert "base_model.model.backbone.lm_head.lora_A.weight" not in tensors
    assert len(report["remapped_lm_head_keys"]) == 3


def test_tensor_values_are_preserved_during_lm_head_remapping(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import load_file

    mounted = tmp_path / "mounted"
    _write_backbone_lm_head_adapter(mounted)
    before = load_file(mounted / "adapter_model.safetensors")

    normalized, _ = ktl.normalize_adapter_for_peft(mounted, tmp_path)
    after = load_file(normalized / "adapter_model.safetensors")

    assert torch.equal(
        before["base_model.model.backbone.lm_head.lora_A.weight"],
        after["base_model.model.lm_head.lora_A.weight"],
    )
    assert torch.equal(
        before["base_model.model.backbone.lm_head.lora_B.weight"],
        after["base_model.model.lm_head.lora_B.weight"],
    )


def test_incompatible_target_parameters_removed_only_in_writable_copy(
    tmp_path: Path,
) -> None:
    mounted = tmp_path / "mounted"
    _write_backbone_lm_head_adapter(mounted)

    normalized, report = ktl.normalize_adapter_for_peft(mounted, tmp_path)

    mounted_config = json.loads(
        (mounted / "adapter_config.json").read_text(encoding="utf-8")
    )
    normalized_config = json.loads(
        (normalized / "adapter_config.json").read_text(encoding="utf-8")
    )
    assert mounted_config["target_parameters"] == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]
    assert "target_parameters" not in normalized_config
    assert report["removed_incompatible_target_parameters"] == [
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
    ]


def test_original_mounted_adapter_remains_unchanged_after_normalization(
    tmp_path: Path,
) -> None:
    mounted = tmp_path / "mounted"
    _write_backbone_lm_head_adapter(mounted)
    original_config = (mounted / "adapter_config.json").read_text(encoding="utf-8")
    original_sha = ktl.sha256_file(mounted / "adapter_model.safetensors")

    ktl.normalize_adapter_for_peft(mounted, tmp_path)

    assert (mounted / "adapter_config.json").read_text(
        encoding="utf-8"
    ) == original_config
    assert ktl.sha256_file(mounted / "adapter_model.safetensors") == original_sha


def test_strict_normalized_roundtrip_comparison_passes(tmp_path: Path) -> None:
    mounted = tmp_path / "mounted"
    _write_backbone_lm_head_adapter(mounted)
    normalized, normalization = ktl.normalize_adapter_for_peft(mounted, tmp_path)
    saved = tmp_path / "saved"
    saved.mkdir()
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        (saved / filename).write_bytes((normalized / filename).read_bytes())

    normalized_diag = ktl.inspect_adapter_structure(normalized, label="normalized")
    saved_diag = ktl.inspect_adapter_structure(saved, label="saved")
    loaded = {
        "matched_lora_target_modules": ["base_model.model.lm_head"],
        "target_parameter_matches": {},
        "unmatched_target_parameters": [],
        "trainable_parameters_by_family": {"lm_head": 16},
        "expected_adapter_tensors": normalized_diag["safetensors_keys"],
        "expected_adapter_tensors_missing": [],
        "unexpected_checkpoint_tensors": [],
    }

    report = ktl.build_diagnostics_report(
        mode="roundtrip_only",
        mounted_adapter=normalization["mounted_adapter"],
        normalization=normalization,
        original_adapter=normalized_diag,
        saved_adapter=saved_diag,
        loaded_adapter=loaded,
        strict=True,
    )

    assert ktl.validate_adapter_report(report) == []
    assert report["comparison"]["missing_keys"] == []
    assert report["comparison"]["unexpected_keys"] == []
    assert report["loaded_adapter"]["expected_adapter_tensors_missing"] == []
    assert report["loaded_adapter"]["unexpected_checkpoint_tensors"] == []
    assert report["loaded_adapter"]["unmatched_target_parameters"] == []


def test_diagnostic_logging_limits_tensor_key_lists(capsys) -> None:
    keys = [
        f"base_model.model.layers.0.mlp.experts.{i:02d}.down_proj.lora_A.weight"
        for i in range(25)
    ]
    adapter = {
        "label": "saved",
        "adapter_config": {},
        "weight_file": "adapter_model.safetensors",
        "file_size": 1,
        "sha256": "abc",
        "safetensors_key_count": len(keys),
        "safetensors_keys": keys,
        "missing_keys": keys,
        "unexpected_keys": [],
        "keys_containing": ktl.keys_matching_patterns(keys),
        "matched_lora_target_modules": [],
        "unmatched_target_parameters": [],
        "target_parameter_matches": {},
        "trainable_parameters_by_family": {},
        "expected_adapter_tensors_missing": [],
    }
    report = ktl.build_diagnostics_report(
        mode="inspect_adapter_only", saved_adapter=adapter
    )

    ktl.print_adapter_diagnostics(report)

    output = capsys.readouterr().out
    assert "(25 total)" in output
    assert "experts.00.down_proj" in output
    assert "experts.19.down_proj" in output
    assert "experts.20.down_proj" not in output
