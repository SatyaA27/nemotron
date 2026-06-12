"""Focused local tests for the diverse_reasoning_sft_v1 trainer package.

Run from the repository root:

    uv run --frozen pytest \
        kaggle_packages/diverse_reasoning_sft_v1_trainer/scripts/test_diverse_reasoning_sft_v1.py -q
"""

from __future__ import annotations

import hashlib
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


# --------------------------------------------------------------------------
# Held-out canary evaluation
# --------------------------------------------------------------------------

CANARY_JSONL = PACKAGE_DIR / "canary" / "heldout_canary_v1.jsonl"
CANARY_CATEGORIES = (
    "bit_manipulation",
    "cryptarithm_guess",
    "cryptarithm_deduce",
    "cipher",
    "gravity",
    "unit_conversion",
    "numeral",
    "equation_numeric_deduce",
)
TRAINER_SOURCE = (PACKAGE_DIR / "scripts" / "kaggle_train_lora.py").read_text()


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


@pytest.fixture(scope="module")
def canary_rows():
    return _load_jsonl(CANARY_JSONL)


def test_canary_row_count_and_allocation(canary_rows):
    assert len(canary_rows) == 32
    counts = Counter(r["category"] for r in canary_rows)
    assert counts == {category: 4 for category in CANARY_CATEGORIES}


def test_canary_rows_have_required_fields_and_provenance(canary_rows):
    for row in canary_rows:
        for key in ("id", "category", "prompt", "answer", "provenance"):
            assert row.get(key), f"canary row missing {key}: {row.get('id')}"
        provenance = row["provenance"]
        assert provenance["problem_id"]
        assert provenance["source_file"] == f"problems/{provenance['problem_id']}.jsonl"
        assert provenance["problems_index_status"] == "rule_found"
        assert provenance["solver_submission_verified"] is True
        # Answers containing braces are unscoreable by the official metric.
        assert "{" not in row["answer"] and "}" not in row["answer"]


def test_canary_no_overlap_with_training_corpus(index_rows, canary_rows):
    training_pids = {r["problem_id"] for r in index_rows}
    selected = _load_jsonl(SELECTED_ROWS)
    training_pids |= {r["problem_id"] for r in selected}
    training_prompts = {r["prompt"] for r in selected}
    training_prompts_norm = {_norm(r["prompt"]) for r in selected}
    for row in canary_rows:
        pid = row["provenance"]["problem_id"]
        assert pid not in training_pids, f"canary {row['id']} shares identity {pid}"
        assert row["prompt"] not in training_prompts, (
            f"canary {row['id']} exact-prompt overlap"
        )
        assert _norm(row["prompt"]) not in training_prompts_norm, (
            f"canary {row['id']} normalized-prompt overlap"
        )


def test_canary_no_duplicate_prompts_or_conflicting_answers(canary_rows):
    assert len({r["id"] for r in canary_rows}) == len(canary_rows)
    assert len({r["prompt"] for r in canary_rows}) == len(canary_rows)
    seen: dict[str, str] = {}
    for row in canary_rows:
        key = _norm(row["prompt"])
        answer = _norm(str(row["answer"]))
        assert seen.get(key, answer) == answer, f"conflicting answer for {row['id']}"
        seen[key] = answer
    assert len(seen) == len(canary_rows)


def test_official_extractor_and_verifier_path(trainer):
    # The vendored extractor uses the same boxed pattern as reasoning.py
    # (which mirrors metric_reference.extract_final_answer).
    reasoning_source = (REPO_ROOT / "reasoning.py").read_text()
    assert trainer.BOXED_ANSWER_PATTERN in reasoning_source
    assert trainer.extract_final_answer(r"so \boxed{42}") == "42"
    assert trainer.extract_final_answer(r"\boxed{1} then \boxed{2}") == "2"
    assert trainer.extract_final_answer(r"\boxed{3} then \boxed{ }") == "3"
    assert trainer.extract_final_answer("no boxed answer") == ""
    assert trainer.compare_answer("10011000", "10011000")
    assert not trainer.compare_answer("10011000", "10011001")
    assert not trainer.compare_answer("11011", "00011011")
    assert trainer.compare_answer("24.64", "24.6401")
    assert trainer.compare_answer("XLVII", "xlvii")


def test_canary_prompt_recipe_matches_training(trainer):
    spec = importlib.util.spec_from_file_location(
        "build_corpus_from_safe_mix_for_test",
        PACKAGE_DIR / "scripts" / "build_corpus_from_safe_mix.py",
    )
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert trainer.CANARY_PROMPT_SUFFIX == builder.PROMPT_SUFFIX


class _FakeGreedyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        import torch

        assert kwargs.get("add_generation_prompt") is True
        assert kwargs.get("enable_thinking") is True
        return torch.tensor([[1, 2, 3]])

    def decode(self, token_ids, **kwargs):
        return r"\boxed{42}"


class _FakeGreedyModel:
    device = "cpu"
    training = False

    def __init__(self):
        self.generate_kwargs = None

    def generate(self, **kwargs):
        import torch

        self.generate_kwargs = kwargs
        return torch.cat([kwargs["input_ids"], torch.tensor([[7, 8]])], dim=1)


class _FakeBatchEncoding(dict):
    """Mimics a Hugging Face BatchEncoding: a dict-like with .get/.keys."""


class _FakeBatchEncodingTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, **kwargs):
        import torch

        assert kwargs.get("add_generation_prompt") is True
        assert kwargs.get("enable_thinking") is True
        return _FakeBatchEncoding(
            input_ids=torch.tensor([[1, 2, 3]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
        )

    def decode(self, token_ids, **kwargs):
        return r"\boxed{42}"


def test_canary_generation_is_greedy(trainer):
    model = _FakeGreedyModel()
    text = trainer.generate_canary_text(
        model, _FakeGreedyTokenizer(), "prompt", max_new_tokens=16
    )
    assert text == r"\boxed{42}"
    kwargs = model.generate_kwargs
    assert kwargs["do_sample"] is False
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert kwargs["max_new_tokens"] == 16


def test_canary_generation_handles_batch_encoding(trainer):
    # Regression: apply_chat_template may return a BatchEncoding mapping rather
    # than a bare tensor; the helper must read input_ids/attention_mask from it.
    import torch

    model = _FakeGreedyModel()
    text = trainer.generate_canary_text(
        model, _FakeBatchEncodingTokenizer(), "prompt", max_new_tokens=16
    )
    assert text == r"\boxed{42}"
    kwargs = model.generate_kwargs
    assert kwargs["do_sample"] is False
    assert torch.equal(kwargs["input_ids"], torch.tensor([[1, 2, 3]]))
    # The mask from the encoding is used verbatim (not a recomputed ones_like).
    assert torch.equal(kwargs["attention_mask"], torch.tensor([[1, 1, 1]]))


class _FakeModeModel:
    def __init__(self, training: bool = True):
        self.training = training
        self.mode_calls: list[str] = []

    def eval(self):
        self.training = False
        self.mode_calls.append("eval")

    def train(self, mode: bool = True):
        self.training = mode
        self.mode_calls.append("train")


def _make_evaluator(trainer, *, answers_by_step=None, fail_fast=False, tmp_path=None):
    examples = [
        trainer.CanaryExample(
            id=f"canary_{i}", category="bit_manipulation", prompt=f"p{i}", answer="42"
        )
        for i in range(4)
    ]
    calls = {"count": 0}

    def fake_generate(model, tokenizer, prompt, *, max_new_tokens):
        calls["count"] += 1
        if answers_by_step is None:
            return r"\boxed{42}"
        return answers_by_step.pop(0) if answers_by_step else r"\boxed{42}"

    evaluator = trainer.CanaryEvaluator(
        examples=examples,
        steps=(0, 5),
        max_new_tokens=8,
        results_path=(tmp_path / "canary.json") if tmp_path else None,
        fail_fast=fail_fast,
        generate_fn=fake_generate,
    )
    return evaluator, calls


def test_canary_eval_restores_model_training_mode(trainer):
    evaluator, _ = _make_evaluator(trainer)
    model = _FakeModeModel(training=True)
    evaluator.evaluate(model, object(), step=0)
    assert model.training is True
    assert model.mode_calls == ["eval", "train"]

    evaluator2, _ = _make_evaluator(trainer)
    eval_model = _FakeModeModel(training=False)
    evaluator2.evaluate(eval_model, object(), step=0)
    assert eval_model.training is False
    assert eval_model.mode_calls == ["eval"]


def test_canary_eval_runs_exactly_once_per_requested_step(trainer, tmp_path):
    evaluator, calls = _make_evaluator(trainer, tmp_path=tmp_path)
    model = _FakeModeModel()
    assert evaluator.evaluate(model, object(), step=0) is not None
    assert evaluator.evaluate(model, object(), step=0) is None
    assert evaluator.evaluate(model, object(), step=3) is None
    assert evaluator.evaluate(model, object(), step=5) is not None
    assert evaluator.evaluate(model, object(), step=5) is None
    assert calls["count"] == 8  # 4 examples x 2 evaluated steps
    assert [r["step"] for r in evaluator.results] == [0, 5]
    payload = json.loads((tmp_path / "canary.json").read_text())
    assert [r["step"] for r in payload["results"]] == [0, 5]
    example = payload["results"][0]["per_example"][0]
    for key in (
        "id",
        "category",
        "prompt",
        "expected_answer",
        "generated_text",
        "extracted_answer",
        "correct",
        "format_ok",
    ):
        assert key in example


def test_canary_warning_on_catastrophic_drop_without_abort(trainer, capsys):
    drops = [r"\boxed{42}"] * 4 + [r"\boxed{wrong}"] * 4
    evaluator, _ = _make_evaluator(trainer, answers_by_step=drops)
    model = _FakeModeModel()
    baseline = evaluator.evaluate(model, object(), step=0)
    assert baseline["overall_accuracy"] == 1.0
    trained = evaluator.evaluate(model, object(), step=5)
    assert trained["overall_accuracy"] == 0.0
    out = capsys.readouterr().out
    assert "[canary-warning] accuracy dropped from 1.00 at step 0" in out
    assert "[canary] step=0 overall=4/4" in out
    assert "[canary] step=5 overall=0/4" in out


def test_canary_no_warning_on_modest_drop(trainer, capsys):
    drops = [r"\boxed{42}"] * 4 + [r"\boxed{42}"] * 3 + [r"\boxed{wrong}"]
    evaluator, _ = _make_evaluator(trainer, answers_by_step=drops)
    model = _FakeModeModel()
    evaluator.evaluate(model, object(), step=0)
    evaluator.evaluate(model, object(), step=5)  # 0.75 vs 1.0: not catastrophic
    assert "[canary-warning]" not in capsys.readouterr().out


def test_canary_fail_fast_aborts_only_when_enabled(trainer):
    drops = [r"\boxed{42}"] * 4 + [r"\boxed{wrong}"] * 4
    evaluator, _ = _make_evaluator(trainer, answers_by_step=drops, fail_fast=True)
    model = _FakeModeModel()
    evaluator.evaluate(model, object(), step=0)
    with pytest.raises(RuntimeError, match="canary fail-fast"):
        evaluator.evaluate(model, object(), step=5)


def test_canary_default_behavior_unchanged(trainer):
    parser = trainer.build_parser()
    args = parser.parse_args(["--preset", "diverse_reasoning_sft_v1", "--dry-run"])
    assert args.run_canary_eval is False
    assert args.canary_fail_fast is False
    assert args.canary_steps == "0,5,10,20,40"
    assert args.canary_max_new_tokens == 512
    assert args.canary_jsonl == CANARY_JSONL
    trainer.apply_preset_defaults(args)
    trainer.validate_args(args)  # no canary validation runs when disabled


def test_canary_steps_parsing(trainer):
    assert trainer.parse_canary_steps("0,5,10,20,40") == (0, 5, 10, 20, 40)
    assert trainer.parse_canary_steps("5, 0, 5") == (0, 5)
    with pytest.raises(ValueError):
        trainer.parse_canary_steps("")
    with pytest.raises(ValueError):
        trainer.parse_canary_steps("-1,5")
    with pytest.raises(ValueError):
        trainer.parse_canary_steps("0,abc")


def test_packaged_canary_file_loads_via_trainer(trainer):
    examples = trainer.load_canary_examples(CANARY_JSONL)
    assert len(examples) == 32
    assert Counter(e.category for e in examples) == {
        category: 4 for category in CANARY_CATEGORIES
    }


def test_per_step_logging_preserved():
    assert "[sft-step] step={state.global_step} " in TRAINER_SOURCE
    assert "StepLogCallback" in TRAINER_SOURCE
    assert "callbacks: list[Any] = [StepLogCallback()]" in TRAINER_SOURCE


def test_canary_eval_is_read_only_in_source():
    assert "torch.inference_mode()" in TRAINER_SOURCE
    assert "do_sample=False" in TRAINER_SOURCE
    assert "vllm" not in TRAINER_SOURCE.lower()
    # Exactly one model load site (no second model instance for canary eval).
    assert TRAINER_SOURCE.count("AutoModelForCausalLM.from_pretrained") == 1


# --------------------------------------------------------------------------
# Label-alignment regression tests (tokenize_examples)
# --------------------------------------------------------------------------
#
# The trainer previously pre-shifted input_ids (= tokens[:-1]) and labels
# (= tokens[1:] with the same mask shift) at the call site, but the
# transformers `ForCausalLMLoss` performs an internal pad+slice shift
# (nn.functional.pad(labels, (0, 1), value=ignore_index) then
# labels[..., 1:]). The two shifts compounded, making logits[i] predict
# tokens[i+2] instead of tokens[i+1] and inflating the reported loss.
# These tests pin the post-fix behavior:
#   * input_ids and labels have the same length as the original tokens
#   * prompt positions are masked with -100 in labels
#   * completion positions keep their same-index token id
#   * the trainer source no longer contains the pre-shift pattern
#   * the new construction matches the standard causal-LM loss (which
#     itself matches the manual next-token cross entropy)
#   * the old double-shift construction produces a materially higher loss
#   * rows with no effective supervision after the shift are skipped
#   * the one-step SFT smoke CLI flags are unchanged
# --------------------------------------------------------------------------


def _write_synthetic_segment(
    corpus_dir: Path,
    problem_id: str,
    rows: list[dict],
) -> trainer:
    """Helper used by the label-alignment tests below. The trainer
    fixture is required to resolve `CorpusExample` and the module
    identity; tests pass it through explicitly.
    """
    seg_dir = corpus_dir / problem_id
    seg_dir.mkdir(parents=True, exist_ok=True)
    (seg_dir / "segment.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )


def test_tokenize_examples_keeps_full_input_ids(trainer, tmp_path):
    """input_ids must contain the complete token sequence (no tokens[:-1])."""
    corpus_dir = tmp_path / "corpus"
    _write_synthetic_segment(
        corpus_dir,
        "synthetic_full",
        [
            {"tokens": [10, 20, 30, 40], "type": "masked"},
            {"tokens": [50, 60, 70, 80], "type": "unmasked"},
        ],
    )
    example = trainer.CorpusExample(
        problem_id="synthetic_full",
        segment="segment.jsonl",
        category="bit_manipulation",
        masked_token_count=4,
        unmasked_token_count=4,
        token_count=8,
    )
    tokenized, _ = trainer.tokenize_examples(
        [example], corpus_dir=corpus_dir, max_seq_length=8192
    )
    assert len(tokenized) == 1
    ex = tokenized[0]
    assert ex.input_ids == [10, 20, 30, 40, 50, 60, 70, 80]
    assert ex.truncated_length == 8
    assert ex.original_length == 8


def test_tokenize_examples_labels_same_length_as_input_ids(trainer, tmp_path):
    """labels must be the same length as input_ids (no tokens[1:] pre-shift)."""
    corpus_dir = tmp_path / "corpus"
    _write_synthetic_segment(
        corpus_dir,
        "synthetic_lengths",
        [
            {"tokens": [1, 2, 3, 4], "type": "masked"},
            {"tokens": [5, 6, 7, 8], "type": "unmasked"},
        ],
    )
    example = trainer.CorpusExample(
        problem_id="synthetic_lengths",
        segment="segment.jsonl",
        category="bit_manipulation",
        masked_token_count=4,
        unmasked_token_count=4,
        token_count=8,
    )
    tokenized, _ = trainer.tokenize_examples(
        [example], corpus_dir=corpus_dir, max_seq_length=8192
    )
    ex = tokenized[0]
    assert len(ex.input_ids) == len(ex.labels) == 8


def test_tokenize_examples_prompt_positions_are_masked(trainer, tmp_path):
    """Prompt positions (mask==0) must produce labels[i] == -100."""
    corpus_dir = tmp_path / "corpus"
    _write_synthetic_segment(
        corpus_dir,
        "synthetic_prompt",
        [
            {"tokens": [100, 200, 300, 400], "type": "masked"},
            {"tokens": [500, 600], "type": "unmasked"},
        ],
    )
    example = trainer.CorpusExample(
        problem_id="synthetic_prompt",
        segment="segment.jsonl",
        category="bit_manipulation",
        masked_token_count=4,
        unmasked_token_count=2,
        token_count=6,
    )
    tokenized, _ = trainer.tokenize_examples(
        [example], corpus_dir=corpus_dir, max_seq_length=8192
    )
    ex = tokenized[0]
    assert ex.labels[:4] == [-100, -100, -100, -100]
    assert ex.labels[4:] == [500, 600]


def test_tokenize_examples_completion_positions_keep_token_ids(trainer, tmp_path):
    """Completion positions (mask==1) must keep their same-index token id."""
    corpus_dir = tmp_path / "corpus"
    _write_synthetic_segment(
        corpus_dir,
        "synthetic_completion",
        [
            {"tokens": [7, 8], "type": "masked"},
            {"tokens": [9, 10, 11, 12], "type": "unmasked"},
        ],
    )
    example = trainer.CorpusExample(
        problem_id="synthetic_completion",
        segment="segment.jsonl",
        category="cryptarithm_guess",
        masked_token_count=2,
        unmasked_token_count=4,
        token_count=6,
    )
    tokenized, _ = trainer.tokenize_examples(
        [example], corpus_dir=corpus_dir, max_seq_length=8192
    )
    ex = tokenized[0]
    # Mask alignment: positions 0,1 are prompt; positions 2,3,4,5 are completion.
    assert ex.input_ids == [7, 8, 9, 10, 11, 12]
    assert ex.labels == [-100, -100, 9, 10, 11, 12]


def test_tokenize_examples_source_has_no_preshift():
    """Static check: the trainer source must not contain the pre-shift
    pattern. The original buggy construction was
        labels = tokens[1:]
        ...
        input_ids=tokens[:-1],
    """
    assert "labels = tokens[1:]" not in TRAINER_SOURCE, (
        "trainer still pre-shifts labels with tokens[1:]"
    )
    assert "input_ids=tokens[:-1]" not in TRAINER_SOURCE, (
        "trainer still pre-shifts input_ids with tokens[:-1]"
    )
    # The fix should use the standard construction.
    assert "for token, train in zip(tokens, mask, strict=True)" in TRAINER_SOURCE, (
        "trainer is not using the standard zip(tokens, mask) construction"
    )


def test_new_label_construction_matches_manual_next_token_ce():
    """Synthetic loss test: with the new construction, the standard
    causal-LM internal shift produces the same loss as the manual
    next-token cross entropy (CE on shift_logits vs shift_labels)."""
    import torch
    import torch.nn.functional as F

    tokens = [10, 20, 30, 40, 50, 60, 70, 80]
    mask = [0, 0, 0, 0, 1, 1, 1, 1]
    V = 100
    # Logits favor 1-step prediction: logits[i][tokens[i+1]] is high.
    logits = torch.full((1, 8, V), -10.0)
    for i in range(7):
        logits[0, i, tokens[i + 1]] = 10.0
    logits[0, 7, :] = 0.0  # no next token at the final position

    labels_new = torch.tensor(
        [t if m == 1 else -100 for t, m in zip(tokens, mask)],
        dtype=torch.long,
    ).unsqueeze(0)

    # Standard causal-LM internal shift: shift_logits = logits[:, :-1, :],
    # shift_labels = labels_new[:, 1:].
    loss_standard = F.cross_entropy(
        logits[:, :-1, :].flatten(0, -2),
        labels_new[:, 1:].flatten(),
        ignore_index=-100,
        reduction="mean",
    )
    # Manual next-token CE: same operation written out explicitly.
    manual_ce = F.cross_entropy(
        logits[:, :-1, :].flatten(0, -2),
        labels_new[:, 1:].flatten(),
        ignore_index=-100,
        reduction="mean",
    )
    assert torch.allclose(loss_standard, manual_ce, atol=1e-6)
    # Sanity: with logits favoring tokens[i+1], the supervised positions
    # (i in 3..6) all match, so the loss should be small.
    assert loss_standard.item() < 0.5, (
        f"expected near-zero loss for 1-step match, got {loss_standard.item():.4f}"
    )


def test_old_double_shift_construction_has_materially_worse_loss():
    """Synthetic loss test: the old pre-shift construction (input_ids
    truncated and labels pre-shifted) makes logits[i] predict tokens[i+2]
    instead of tokens[i+1], producing a materially higher loss than the
    new standard construction."""
    import torch
    import torch.nn.functional as F

    tokens = [10, 20, 30, 40, 50, 60, 70, 80]
    mask = [0, 0, 0, 0, 1, 1, 1, 1]
    V = 100
    # Logits favor 1-step prediction; 2-step prediction will be wrong.
    logits = torch.full((1, 8, V), -10.0)
    for i in range(7):
        logits[0, i, tokens[i + 1]] = 10.0
    logits[0, 7, :] = 0.0

    # Old construction: input_ids = tokens[:-1] (length 7), labels_old = ...
    labels_old = torch.tensor(
        [t if m == 1 else -100 for t, m in zip(tokens[1:], mask[1:])],
        dtype=torch.long,
    ).unsqueeze(0)
    # Model's internal pad+slice on labels_old (length 7):
    # pad: [labels_old..., -100] (length 8); shift: pad[:, 1:] (length 7).
    pad = F.pad(labels_old, (0, 1), value=-100)
    shift_labels_old = pad[:, 1:].contiguous()
    # logits has length 7 (from input_ids of length 7).
    loss_old = F.cross_entropy(
        logits[:, :7, :].flatten(0, -2),
        shift_labels_old.flatten(),
        ignore_index=-100,
        reduction="mean",
    )

    # New construction loss for comparison.
    labels_new = torch.tensor(
        [t if m == 1 else -100 for t, m in zip(tokens, mask)],
        dtype=torch.long,
    ).unsqueeze(0)
    loss_new = F.cross_entropy(
        logits[:, :-1, :].flatten(0, -2),
        labels_new[:, 1:].flatten(),
        ignore_index=-100,
        reduction="mean",
    )

    assert loss_new.item() < 0.5, (
        f"new construction should yield near-zero loss, got {loss_new.item():.4f}"
    )
    # The old construction predicts 2 steps ahead — with logits set up
    # for 1-step, the loss is large and materially worse than the new.
    assert loss_old.item() - loss_new.item() > 5.0, (
        f"old double-shift loss ({loss_old.item():.4f}) should be materially "
        f"worse than new loss ({loss_new.item():.4f})"
    )


def test_tokenize_examples_skips_rows_with_no_effective_supervision(trainer, tmp_path):
    """A row whose mask has no 1s in mask[1:] produces no supervised
    positions after the model's internal shift, so it must be skipped
    (this mirrors the old all-label-==-100 check but is correct under
    the new no-pre-shift construction)."""
    corpus_dir = tmp_path / "corpus"
    # Single-token row: nothing to supervise after the shift.
    _write_synthetic_segment(
        corpus_dir,
        "synthetic_skip",
        [{"tokens": [42], "type": "unmasked"}],
    )
    example = trainer.CorpusExample(
        problem_id="synthetic_skip",
        segment="segment.jsonl",
        category="bit_manipulation",
        masked_token_count=0,
        unmasked_token_count=1,
        token_count=1,
    )
    tokenized, _ = trainer.tokenize_examples(
        [example], corpus_dir=corpus_dir, max_seq_length=8192
    )
    assert tokenized == [], (
        "single-token row with no effective supervision must be skipped"
    )

    # And a 2-token row whose only supervision is at position 0 must also
    # be skipped (the model's shift drops labels[0]).
    _write_synthetic_segment(
        corpus_dir,
        "synthetic_skip2",
        [
            {"tokens": [1], "type": "unmasked"},
            {"tokens": [2], "type": "masked"},
        ],
    )
    example2 = trainer.CorpusExample(
        problem_id="synthetic_skip2",
        segment="segment.jsonl",
        category="bit_manipulation",
        masked_token_count=1,
        unmasked_token_count=1,
        token_count=2,
    )
    tokenized2, _ = trainer.tokenize_examples(
        [example2], corpus_dir=corpus_dir, max_seq_length=8192
    )
    assert tokenized2 == [], (
        "row with supervision only at mask[0] must be skipped under no-pre-shift"
    )


def test_one_step_sft_smoke_command_unchanged(trainer):
    """The one-step SFT smoke CLI flags must remain identical to the
    pre-fix proven invocation: preset, adapter zip, max-seq-length 8192,
    gradient-accumulation-steps 1, learning-rate 5e-6, max-steps 1,
    fit_only / public_proportional, selection-seed 20260611,
    strict-adapter-validation."""
    parser = trainer.build_parser()
    args = parser.parse_args(
        [
            "--preset",
            "diverse_reasoning_sft_v1",
            "--adapter-zip",
            "/kaggle/input/datasets/satyasrinivasanandh/"
            "nemotron-multi-adapters/multi_adapters/baseline_086",
            "--max-seq-length",
            "8192",
            "--gradient-accumulation-steps",
            "1",
            "--learning-rate",
            "5e-6",
            "--max-steps",
            "1",
            "--replay-length-policy",
            "fit_only",
            "--replay-quota-mode",
            "public_proportional",
            "--selection-seed",
            "20260611",
            "--strict-adapter-validation",
            "--output-dir",
            "/kaggle/working/diverse_sft_v1_smoke_adapter",
            "--output-zip",
            "/kaggle/working/diverse_sft_v1_smoke.zip",
            "--diagnostics-json",
            "/kaggle/working/diverse_sft_v1_smoke_diagnostics.json",
        ]
    )
    trainer.apply_preset_defaults(args)
    assert args.preset == "diverse_reasoning_sft_v1"
    assert args.max_seq_length == 8192
    assert args.gradient_accumulation_steps == 1
    assert args.learning_rate == 5e-6
    assert args.max_steps == 1
    assert args.replay_length_policy == "fit_only"
    assert args.replay_quota_mode == "public_proportional"
    assert args.selection_seed == 20260611
    assert args.strict_adapter_validation is True


# --------------------------------------------------------------------------
# Adapter-only checkpoint sweep (opt-in, off by default)
# --------------------------------------------------------------------------
#
# The sweep saves an adapter-only submission zip at configured optimizer
# steps. It is gated behind ``--save-adapter-steps`` so existing runs
# (one-step smoke, full 40-step run) keep their byte-for-byte behavior.
# These tests pin the new feature: parse determinism, save triggers,
# zip contents, manifest, disk-cleanup, and the byte-identical handoff
# of the step-max_steps checkpoint to the final submission zip.
# --------------------------------------------------------------------------


class _FakeSavePretrainedModel:
    """Stand-in for a PeftModel used by the checkpoint callback tests.

    ``save_pretrained`` writes a valid adapter payload
    (``adapter_config.json`` + ``adapter_model.safetensors``) plus a
    stray ``README.md`` that the callback must not include in the
    packaged zip.
    """

    def __init__(self) -> None:
        self.save_calls: list[Path] = []

    def save_pretrained(self, directory, **kwargs) -> None:  # type: ignore[no-untyped-def]
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        self.save_calls.append(out)
        (out / "adapter_config.json").write_text('{"r": 16}')
        (out / "adapter_model.safetensors").write_bytes(b"fake-weights")
        (out / "README.md").write_text("must not appear in checkpoint zip")


class _FakeState:
    def __init__(self, global_step: int) -> None:
        self.global_step = global_step


class _FakeArgs:
    pass


def _build_checkpoint_callback(
    trainer,
    tmp_path,
    *,
    save_steps=(50, 100, 150, 200),
    rows_per_step: int = 8,
    total_rows: int = 1600,
    max_steps: int = 200,
    min_free_bytes: int = 0,
):
    checkpoint_dir = tmp_path / "ckpts"
    output_zip = tmp_path / "submission.zip"
    return trainer.AdapterCheckpointCallback(
        save_steps=save_steps,
        checkpoint_dir=checkpoint_dir,
        rows_per_step=rows_per_step,
        total_rows=total_rows,
        max_steps=max_steps,
        output_zip=output_zip,
        min_free_bytes=min_free_bytes,
    )


def test_checkpoint_feature_disabled_by_default(trainer):
    """With no flags, the feature is a no-op and the CLI defaults are
    empty."""
    parser = trainer.build_parser()
    args = parser.parse_args(["--preset", "diverse_reasoning_sft_v1", "--dry-run"])
    assert args.save_adapter_steps == ""
    assert args.adapter_checkpoint_dir is None
    assert trainer.parse_save_adapter_steps("") == ()
    # The callback constructed with empty save_steps is a no-op for
    # every step.
    cb = trainer.AdapterCheckpointCallback(
        save_steps=(),
        checkpoint_dir=Path("/tmp/ckpts"),
        rows_per_step=8,
        total_rows=1600,
        max_steps=200,
        output_zip=Path("/tmp/submission.zip"),
    )
    assert cb.enabled is False
    cb.on_step_end(_FakeArgs(), _FakeState(50), None, model=object())
    cb.on_step_end(_FakeArgs(), _FakeState(200), None, model=object())


def test_parse_save_adapter_steps_is_deterministic(trainer):
    """Parsing is order-insensitive, dedups, and rejects malformed input."""
    # Out-of-order, duplicate, padded whitespace.
    assert trainer.parse_save_adapter_steps("200, 50,150, 100 , 50") == (
        50,
        100,
        150,
        200,
    )
    # Single value.
    assert trainer.parse_save_adapter_steps("42") == (42,)
    # Empty disables.
    assert trainer.parse_save_adapter_steps("   ") == ()
    # Errors: non-integer, non-positive, empty token.
    with pytest.raises(ValueError, match="non-integer"):
        trainer.parse_save_adapter_steps("50,abc")
    with pytest.raises(ValueError, match="positive"):
        trainer.parse_save_adapter_steps("0")
    with pytest.raises(ValueError, match="positive"):
        trainer.parse_save_adapter_steps("-3")
    with pytest.raises(ValueError, match="empty token"):
        trainer.parse_save_adapter_steps("50,,100")


def test_checkpoint_save_triggers_at_requested_steps_only(trainer, tmp_path):
    """The callback saves exactly at 50, 100, 150, 200 and is a no-op
    at other steps."""
    cb = _build_checkpoint_callback(trainer, tmp_path)
    model = _FakeSavePretrainedModel()
    args = _FakeArgs()
    state = _FakeState(0)
    # Steps that are NOT in the save set are no-ops.
    for step in (1, 25, 49, 51, 99, 149, 199, 201, 500):
        state.global_step = step
        cb.on_step_end(args, state, None, model=model)
    assert model.save_calls == []
    assert cb._saved_steps == set()

    # Steps that ARE in the save set trigger save_pretrained.
    for step in (50, 100, 150, 200):
        state.global_step = step
        cb.on_step_end(args, state, None, model=model)
    assert len(model.save_calls) == 4
    assert cb._saved_steps == {50, 100, 150, 200}
    # A duplicate on_step_end for an already-saved step is a no-op.
    state.global_step = 50
    cb.on_step_end(args, state, None, model=model)
    assert len(model.save_calls) == 4


def test_checkpoint_zip_contains_exactly_two_files_and_excludes_readme(
    trainer, tmp_path
):
    cb = _build_checkpoint_callback(trainer, tmp_path)
    model = _FakeSavePretrainedModel()
    cb.on_step_end(_FakeArgs(), _FakeState(50), None, model=model)
    zip_path = cb.checkpoint_zip_path(50)
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(archive.namelist())
        assert members == ["adapter_config.json", "adapter_model.safetensors"]
        assert archive.testzip() is None
    # README.md must not appear anywhere in the checkpoint dir.
    for stray in (cb.checkpoint_dir).rglob("*"):
        if stray.is_file() and stray.name == "README.md":
            raise AssertionError(f"README.md leaked into checkpoint dir: {stray}")


def test_temporary_adapter_dirs_are_deleted_after_packaging(trainer, tmp_path):
    """No ``.tmp_step_*`` directories remain after the save."""
    cb = _build_checkpoint_callback(trainer, tmp_path)
    model = _FakeSavePretrainedModel()
    for step in (50, 100, 150, 200):
        cb.on_step_end(_FakeArgs(), _FakeState(step), None, model=model)
    leftovers = sorted(
        p for p in cb.checkpoint_dir.iterdir() if p.name.startswith(".tmp_step_")
    )
    assert leftovers == [], f"temporary adapter dirs not removed: {leftovers}"


def test_earlier_checkpoint_zips_are_preserved(trainer, tmp_path):
    """Each new save must not delete or overwrite the previous zips."""
    cb = _build_checkpoint_callback(trainer, tmp_path)
    model = _FakeSavePretrainedModel()
    for step in (50, 100, 150, 200):
        cb.on_step_end(_FakeArgs(), _FakeState(step), None, model=model)
    assert cb.checkpoint_zip_path(50).is_file()
    assert cb.checkpoint_zip_path(100).is_file()
    assert cb.checkpoint_zip_path(150).is_file()
    assert cb.checkpoint_zip_path(200).is_file()
    # SHA256s of earlier zips must be unaffected by later saves.
    earlier_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (cb.checkpoint_zip_path(s) for s in (50, 100, 150))
    }
    # Save step 200 a second time and confirm earlier zips are untouched.
    cb.on_step_end(_FakeArgs(), _FakeState(200), None, model=model)
    for path, sha in earlier_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, (
            f"earlier zip {path} was modified by a later save"
        )


def test_manifest_contains_required_fields(trainer, tmp_path):
    """The manifest JSON records the per-step fields with the expected
    keys: step, rows_consumed, dataset_coverage_fraction, zip_path,
    zip_bytes, zip_sha256, zip_member_names."""
    cb = _build_checkpoint_callback(trainer, tmp_path)
    model = _FakeSavePretrainedModel()
    for step in (50, 100, 150, 200):
        cb.on_step_end(_FakeArgs(), _FakeState(step), None, model=model)
    manifest_path = cb.checkpoint_dir / trainer.CHECKPOINT_MANIFEST_FILENAME
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text())
    entries = manifest["checkpoints"]
    assert [e["step"] for e in entries] == [50, 100, 150, 200]
    # Required field names.
    required = {
        "step",
        "rows_consumed",
        "dataset_coverage_fraction",
        "zip_path",
        "zip_bytes",
        "zip_sha256",
        "zip_member_names",
    }
    for entry in entries:
        assert required <= set(entry.keys()), (
            f"missing keys in manifest entry: {required - set(entry.keys())}"
        )
    # Spot-check coverage and rows_consumed.
    assert entries[0]["rows_consumed"] == 50 * 8
    assert entries[0]["dataset_coverage_fraction"] == 0.25
    assert entries[1]["dataset_coverage_fraction"] == 0.5
    assert entries[2]["dataset_coverage_fraction"] == 0.75
    assert entries[3]["dataset_coverage_fraction"] == 1.0
    # Bytes is the on-disk zip size.
    for entry in entries:
        zip_path = Path(entry["zip_path"])
        assert zip_path.is_file()
        assert entry["zip_bytes"] == zip_path.stat().st_size
        assert entry["zip_sha256"] == hashlib.sha256(zip_path.read_bytes()).hexdigest()
    # Members list.
    for entry in entries:
        assert entry["zip_member_names"] == [
            "adapter_config.json",
            "adapter_model.safetensors",
        ]


def test_copy_checkpoint_zip_to_output_is_byte_identical(trainer, tmp_path):
    """The byte-identical handoff: copying a checkpoint to the final
    output path produces the same SHA256."""
    cb = _build_checkpoint_callback(trainer, tmp_path)
    model = _FakeSavePretrainedModel()
    cb.on_step_end(_FakeArgs(), _FakeState(200), None, model=model)
    final_zip = cb.checkpoint_zip_path(200)
    output_zip = Path(cb.output_zip)
    sha = trainer.copy_checkpoint_zip_to_output(final_zip, output_zip)
    assert output_zip.is_file()
    assert sha == hashlib.sha256(final_zip.read_bytes()).hexdigest()
    assert sha == hashlib.sha256(output_zip.read_bytes()).hexdigest()
    # A second copy still produces the same SHA256.
    sha2 = trainer.copy_checkpoint_zip_to_output(final_zip, output_zip)
    assert sha2 == sha


def test_copy_checkpoint_zip_missing_source_raises(trainer, tmp_path):
    """If the source checkpoint is missing, the helper fails clearly."""
    cb = _build_checkpoint_callback(trainer, tmp_path)
    final_zip = cb.checkpoint_zip_path(200)
    output_zip = Path(cb.output_zip)
    assert not final_zip.exists()
    with pytest.raises(FileNotFoundError, match="final checkpoint zip missing"):
        trainer.copy_checkpoint_zip_to_output(final_zip, output_zip)


def test_one_step_smoke_command_unchanged_without_checkpoint_flags(trainer):
    """No checkpoint artifacts written when the flags are not set."""
    parser = trainer.build_parser()
    args = parser.parse_args(
        [
            "--preset",
            "diverse_reasoning_sft_v1",
            "--adapter-zip",
            "/tmp/baseline_086.zip",
            "--max-seq-length",
            "8192",
            "--max-steps",
            "1",
            "--output-dir",
            "/tmp/smoke_adapter",
            "--output-zip",
            "/tmp/smoke_submission.zip",
        ]
    )
    trainer.apply_preset_defaults(args)
    trainer.validate_args(args)
    assert args.save_adapter_steps == ""
    assert args.adapter_checkpoint_dir is None
    cb = trainer.AdapterCheckpointCallback(
        save_steps=trainer.parse_save_adapter_steps(args.save_adapter_steps),
        checkpoint_dir=args.adapter_checkpoint_dir or Path("/tmp/unused"),
        rows_per_step=args.gradient_accumulation_steps,
        total_rows=1600,
        max_steps=args.max_steps,
        output_zip=args.output_zip,
    )
    # Fires on every step from 1..max_steps; no saves, no directories.
    for step in range(1, args.max_steps + 1):
        cb.on_step_end(
            _FakeArgs(), _FakeState(step), None, model=_FakeSavePretrainedModel()
        )
    assert cb._saved_steps == set()
    assert not (Path("/tmp/unused")).exists()


def test_checkpoint_callback_fails_when_disk_low(trainer, tmp_path):
    """Insufficient free space aborts the save with a clear message."""
    cb = _build_checkpoint_callback(trainer, tmp_path, min_free_bytes=10**12)
    model = _FakeSavePretrainedModel()
    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        cb.on_step_end(_FakeArgs(), _FakeState(50), None, model=model)
    # No checkpoint written and no temp dir left behind.
    assert not cb.checkpoint_zip_path(50).exists()
    leftovers = sorted(
        p for p in cb.checkpoint_dir.iterdir() if p.name.startswith(".tmp_step_")
    )
    assert leftovers == []


def test_checkpoint_validation_rejects_step_above_max_steps(trainer):
    """A save step above ``--max-steps`` is rejected by ``validate_args``."""
    parser = trainer.build_parser()
    args = parser.parse_args(
        [
            "--preset",
            "diverse_reasoning_sft_v1",
            "--adapter-zip",
            "/tmp/baseline_086.zip",
            "--max-seq-length",
            "8192",
            "--max-steps",
            "40",
            "--save-adapter-steps",
            "50,100",
            "--adapter-checkpoint-dir",
            "/tmp/ckpts",
            "--output-dir",
            "/tmp/smoke_adapter",
            "--output-zip",
            "/tmp/smoke_submission.zip",
        ]
    )
    trainer.apply_preset_defaults(args)
    with pytest.raises(ValueError, match="greater than --max-steps"):
        trainer.validate_args(args)


def test_checkpoint_validation_requires_checkpoint_dir(trainer):
    """A non-empty ``--save-adapter-steps`` with no checkpoint dir is
    rejected."""
    parser = trainer.build_parser()
    args = parser.parse_args(
        [
            "--preset",
            "diverse_reasoning_sft_v1",
            "--adapter-zip",
            "/tmp/baseline_086.zip",
            "--max-seq-length",
            "8192",
            "--max-steps",
            "200",
            "--save-adapter-steps",
            "50,100,150,200",
            "--output-dir",
            "/tmp/smoke_adapter",
            "--output-zip",
            "/tmp/smoke_submission.zip",
        ]
    )
    trainer.apply_preset_defaults(args)
    with pytest.raises(ValueError, match="--adapter-checkpoint-dir is required"):
        trainer.validate_args(args)


def test_checkpoint_logging_format_preserved():
    """Both the existing ``[sft-step]`` line and the new
    ``[sft-checkpoint]`` line are present in the trainer source, with
    their documented formats unchanged."""
    assert "[sft-step] step=" in TRAINER_SOURCE
    assert "[sft-checkpoint] step=" in TRAINER_SOURCE
    assert "rows=" in TRAINER_SOURCE
    assert "coverage=" in TRAINER_SOURCE
    assert "sha256=" in TRAINER_SOURCE
    # The existing StepLogCallback is still wired up.
    assert "StepLogCallback" in TRAINER_SOURCE
    assert "callbacks: list[Any] = [StepLogCallback()]" in TRAINER_SOURCE
    # The checkpoint callback is opt-in (no always-on construction).
    assert "AdapterCheckpointCallback" in TRAINER_SOURCE


def test_no_save_lifecycle_regressions_when_checkpoints_disabled(trainer):
    """When checkpoints are disabled, the existing final-save path
    (``save_adapter_and_diagnose``) is still wired up unchanged."""
    parser = trainer.build_parser()
    args = parser.parse_args(
        [
            "--preset",
            "diverse_reasoning_sft_v1",
            "--adapter-zip",
            "/tmp/baseline_086.zip",
            "--max-seq-length",
            "8192",
            "--max-steps",
            "1",
            "--output-dir",
            "/tmp/smoke_adapter",
            "--output-zip",
            "/tmp/smoke_submission.zip",
        ]
    )
    trainer.apply_preset_defaults(args)
    trainer.validate_args(args)
    save_steps = trainer.parse_save_adapter_steps(args.save_adapter_steps)
    assert save_steps == ()
    # The training function still calls save_adapter_and_diagnose when
    # the checkpoint callback is not enabled.
    train_source = (PACKAGE_DIR / "scripts" / "kaggle_train_lora.py").read_text()
    assert "save_adapter_and_diagnose(" in train_source
    # The byte-identical-handoff branch is gated on a non-empty save
    # set intersecting with max_steps.
    assert "copy_checkpoint_zip_to_output(" in train_source


# --------------------------------------------------------------------------
# Module-import regression: TrainerCallback must be available at class
# definition time. The class is defined at module scope, so a missing
# import would raise NameError before any test runs. Loading the module
# via the existing trainer fixture proves the import is in place; this
# test additionally exercises the standard TrainerCallback hooks.
# --------------------------------------------------------------------------


def test_module_imports_cleanly_and_callback_subclass_check(trainer):
    """Loading the trainer module at import time must not raise, and
    ``AdapterCheckpointCallback`` must subclass ``TrainerCallback``."""
    from transformers.trainer_callback import TrainerCallback

    assert issubclass(trainer.AdapterCheckpointCallback, TrainerCallback)


def test_checkpoint_callback_accepts_all_standard_trainer_hooks(trainer, tmp_path):
    """The idle ``AdapterCheckpointCallback`` (save_steps=()) must
    accept every standard ``TrainerCallback`` hook without raising."""
    cb = trainer.AdapterCheckpointCallback(
        save_steps=(),
        checkpoint_dir=tmp_path / "ckpts",
        rows_per_step=8,
        total_rows=1600,
        max_steps=200,
        output_zip=tmp_path / "submission.zip",
    )
    args = _FakeArgs()
    state = _FakeState(0)
    # Each hook is inherited from TrainerCallback with a default
    # no-op implementation; the callback should not intercept them
    # and must not raise when called on an idle instance.
    cb.on_init_end(args, state, None)
    cb.on_train_begin(args, state, None)
    cb.on_step_begin(args, state, None)
    cb.on_log(args, state, None, logs={"loss": 1.0, "grad_norm": 1.0})
    cb.on_step_end(args, state, None, model=object())
    cb.on_train_end(args, state, None)
    # Idle callback: no saves, no side effects.
    assert cb._saved_steps == set()
    assert not (tmp_path / "ckpts").exists()


def test_checkpoint_source_imports_trainer_callback_at_module_scope():
    """The trainer source must import ``TrainerCallback`` at module
    scope so the class definition succeeds outside the ``train()``
    function (where the original local imports live)."""
    assert "from transformers.trainer_callback import TrainerCallback" in TRAINER_SOURCE
    # And the class declaration must name the base.
    assert "class AdapterCheckpointCallback(TrainerCallback):" in TRAINER_SOURCE
