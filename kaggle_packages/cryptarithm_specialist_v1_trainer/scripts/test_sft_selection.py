#!/usr/bin/env python3
"""SFT-trainer selection-safe-tests.

Verifies the new ``--target-count`` / ``--replay-count`` /
``--allow-replay-oversampling`` / ``--selection-seed`` machinery in
:mod:`kaggle_train_lora`:

  1. ``--target-count 800`` selects exactly 400 ``cryptarithm_deduce``
     and 400 ``cryptarithm_guess`` rows.
  2. All 640 replay rows are retained when ``--replay-count 640`` and
     the packaged corpus has at least 640 unique replay rows.
  3. Selection is deterministic for the same seed.
  4. Different seeds can select different target subsets (with high
     probability, even though the per-category quota is fixed).
  5. Requesting more replay rows than the unique pool contains fails
     unless ``--allow-replay-oversampling`` is also passed.
  6. No duplicate replay rows are introduced by default.
  7. The diagnostics report (``selection_to_diagnostics``) returns
     the right per-category counts and target/replay ratio.

CPU-only; does not require torch, peft, or transformers.
"""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _make_synthetic_examples() -> list:
    """Build a deterministic in-memory corpus that mirrors the shape of
    the packaged corpus.jsonl: many cryptarithm rows and a fixed
    replay pool."""
    from kaggle_train_lora import CorpusExample

    examples: list[CorpusExample] = []
    # Cryptarithm target pool: 1000 deduce + 1000 guess = 2000.
    for i in range(1000):
        examples.append(
            CorpusExample(
                problem_id=f"deduce_{i:05d}",
                segment="synthetic.jsonl",
                category="cryptarithm_deduce",
                masked_token_count=50,
                unmasked_token_count=50,
                token_count=100,
            )
        )
    for i in range(1000):
        examples.append(
            CorpusExample(
                problem_id=f"guess_{i:05d}",
                segment="synthetic.jsonl",
                category="cryptarithm_guess",
                masked_token_count=50,
                unmasked_token_count=50,
                token_count=100,
            )
        )
    # Replay pool: 100 unique rows per category, 7 categories = 700.
    replay_categories = (
        "bit_manipulation",
        "cipher",
        "equation_numeric_deduce",
        "equation_numeric_guess",
        "gravity",
        "numeral",
        "unit_conversion",
    )
    for category in replay_categories:
        for i in range(100):
            examples.append(
                CorpusExample(
                    problem_id=f"{category}_{i:04d}",
                    segment="synthetic.jsonl",
                    category=category,
                    masked_token_count=40,
                    unmasked_token_count=40,
                    token_count=80,
                )
            )
    return examples


def _select(
    examples,
    *,
    target_count: int | None = 800,
    replay_count: int | None = 640,
    seed: int = 20260610,
    allow_replay_oversampling: bool = False,
):
    """Thin wrapper around select_preset with the cryptarithm preset."""
    from kaggle_train_lora import select_preset

    return select_preset(
        examples,
        preset="cryptarithm_specialist_v1",
        replay_count=replay_count,
        seed=seed,
        corpus_dir=None,  # dry-run friendly: no token files needed
        max_seq_length=1024,
        replay_length_policy="fit_only",
        replay_quota_mode="public_proportional",
        target_count=target_count,
        allow_replay_oversampling=allow_replay_oversampling,
    )


def test_balanced_target_split_picks_400_each() -> None:
    """``--target-count 800`` must produce exactly 400 deduce + 400
    guess rows."""
    examples = _make_synthetic_examples()
    plan = _select(examples, target_count=800, replay_count=640, seed=20260610)
    assert plan.rule_rows == 800, plan
    assert plan.target_by_category == {
        "cryptarithm_deduce": 400,
        "cryptarithm_guess": 400,
    }, plan.target_by_category
    assert plan.replay_rows == 640, plan
    # Replay pool: 7 categories * 100 = 700, but replay_count=640, so
    # only 640 are kept. The excess is dropped, not duplicated.
    assert plan.duplicate_count == 0, plan
    assert plan.replay_oversampled_count == 0, plan


def test_target_count_801_distributes_extra_to_deduce() -> None:
    """Odd target counts are deterministic: 401 deduce + 400 guess for
    ``--target-count 801``. The extra row always goes to
    ``cryptarithm_deduce`` (the first category in
    ``CRYPTARITHM_TARGET_CATEGORIES``)."""
    examples = _make_synthetic_examples()
    plan = _select(examples, target_count=801, replay_count=640, seed=20260610)
    assert plan.target_by_category == {
        "cryptarithm_deduce": 401,
        "cryptarithm_guess": 400,
    }, plan.target_by_category


def test_target_count_799_distributes_extra_to_guess() -> None:
    """Negative-odd case: ``--target-count 799`` -> 400 deduce + 399
    guess. ``800 // 2 == 400`` per category, with the extra row
    already accounted for; an odd-negative just means the second
    category loses one."""
    examples = _make_synthetic_examples()
    plan = _select(examples, target_count=799, replay_count=640, seed=20260610)
    assert plan.target_by_category == {
        "cryptarithm_deduce": 400,
        "cryptarithm_guess": 399,
    }, plan.target_by_category


def test_target_count_deterministic_with_seed() -> None:
    """Same seed, same corpus, same ``--target-count``: selection is
    bit-identical. Two calls produce the same problem_id multiset."""
    examples = _make_synthetic_examples()
    plan_a = _select(examples, target_count=800, replay_count=640, seed=20260610)
    plan_b = _select(examples, target_count=800, replay_count=640, seed=20260610)
    a_pids = sorted(row.problem_id for row in plan_a.rule_examples)
    b_pids = sorted(row.problem_id for row in plan_b.rule_examples)
    assert a_pids == b_pids, (a_pids[:5], b_pids[:5])


def test_target_count_varies_with_seed() -> None:
    """Different seeds must select different target subsets. The
    per-category quota is fixed (400/400), so we assert that at
    least one problem_id differs across the two runs. With 1,000 rows
    per category the probability of a collision is negligible."""
    examples = _make_synthetic_examples()
    plan_a = _select(examples, target_count=800, replay_count=640, seed=20260610)
    plan_b = _select(examples, target_count=800, replay_count=640, seed=20260611)
    a_pids = {row.problem_id for row in plan_a.rule_examples}
    b_pids = {row.problem_id for row in plan_b.rule_examples}
    assert a_pids != b_pids, (sorted(a_pids)[:5], sorted(b_pids)[:5])
    # Per-category totals must still be 400/400 for both seeds.
    assert plan_a.target_by_category == plan_b.target_by_category
    assert plan_a.target_by_category == {
        "cryptarithm_deduce": 400,
        "cryptarithm_guess": 400,
    }


def test_replay_oversample_refused_by_default() -> None:
    """Requesting more replay rows than the unique pool contains must
    fail loudly without ``--allow-replay-oversampling``."""
    examples = _make_synthetic_examples()
    # The synthetic replay pool has 700 unique rows; asking for 800
    # without an opt-in must raise.
    raised = False
    try:
        _select(
            examples,
            target_count=800,
            replay_count=800,
            seed=20260610,
            allow_replay_oversampling=False,
        )
    except ValueError as exc:
        raised = True
        msg = str(exc)
        assert "exceeds" in msg or "duplicate" in msg, msg
        assert "--allow-replay-oversampling" in msg, msg
    assert raised, "Expected ValueError when replay_count exceeds unique pool"


def test_replay_oversample_allowed_with_flag() -> None:
    """With ``--allow-replay-oversampling=True`` the same call
    succeeds; ``replay_oversampled_count`` is non-zero and the
    duplicate count is at least 1."""
    examples = _make_synthetic_examples()
    plan = _select(
        examples,
        target_count=800,
        replay_count=800,
        seed=20260610,
        allow_replay_oversampling=True,
    )
    assert plan.replay_rows == 800
    assert plan.replay_oversampled_count == 100
    assert plan.duplicate_count >= 1, plan


def test_no_duplicate_replay_rows_default() -> None:
    """Default selection (no oversample) must contain zero duplicate
    problem_ids. The plan-level duplicate_count is the canonical
    signal."""
    examples = _make_synthetic_examples()
    plan = _select(examples, target_count=800, replay_count=640, seed=20260610)
    assert plan.duplicate_count == 0
    # And the union of target + replay must also be duplicate-free.
    all_pids = [row.problem_id for row in plan.examples]
    assert len(all_pids) == len(set(all_pids)), (
        len(all_pids),
        len(set(all_pids)),
    )


def test_diagnostics_report_correct_ratio() -> None:
    """``selection_to_diagnostics(plan)`` must report the right
    available/selected counts, per-category breakdown, ratio, and
    zero oversample/duplicate counts for the default safe run."""
    from kaggle_train_lora import selection_to_diagnostics

    examples = _make_synthetic_examples()
    plan = _select(examples, target_count=800, replay_count=640, seed=20260610)
    diag = selection_to_diagnostics(plan)
    assert diag["preset"] == "cryptarithm_specialist_v1"
    assert diag["target_count_requested"] == 800
    assert diag["target_available"] == 2000
    assert diag["target_selected"] == 800
    assert diag["target_available_by_category"] == {
        "cryptarithm_deduce": 1000,
        "cryptarithm_guess": 1000,
    }
    assert diag["target_selected_by_category"] == {
        "cryptarithm_deduce": 400,
        "cryptarithm_guess": 400,
    }
    assert diag["replay_available_unique"] == 700
    assert diag["replay_selected"] == 640
    assert diag["replay_oversampled_count"] == 0
    assert diag["duplicate_count"] == 0
    # Ratio: 800/1440 ~ 0.5556, 640/1440 ~ 0.4444.
    assert diag["target_replay_ratio"]["target"] == round(800 / 1440, 4)
    assert diag["target_replay_ratio"]["replay"] == round(640 / 1440, 4)
    assert diag["total_rows"] == 1440
    # Sanity: target + replay == total.
    assert (
        diag["target_selected"] + diag["replay_selected"] == diag["total_rows"]
    )


def test_target_count_none_uses_everything_available() -> None:
    """``--target-count`` omitted (None) means "use every available
    cryptarithm row", so the synthetic pool contributes all 2,000
    target rows (1,000 deduce + 1,000 guess)."""
    examples = _make_synthetic_examples()
    plan = _select(examples, target_count=None, replay_count=640, seed=20260610)
    assert plan.rule_rows == 2000, plan
    assert plan.target_by_category == {
        "cryptarithm_deduce": 1000,
        "cryptarithm_guess": 1000,
    }


def test_target_count_exceeds_category_raises() -> None:
    """``--target-count`` higher than the smallest per-category pool
    must raise with a clear, per-category message rather than silently
    truncating."""
    examples = _make_synthetic_examples()
    # Asymmetric pool: drop half of the guess rows so guess has only
    # 100 available.
    trimmed = [
        ex for ex in examples
        if not (ex.category == "cryptarithm_guess" and int(ex.problem_id.split("_")[-1]) >= 100)
    ]
    raised = False
    try:
        _select(trimmed, target_count=300, replay_count=0, seed=20260610)
    except ValueError as exc:
        raised = True
        msg = str(exc)
        assert "cryptarithm_guess" in msg, msg
    assert raised, "Expected ValueError when target_count exceeds per-category pool"


def test_main() -> int:
    test_balanced_target_split_picks_400_each()
    test_target_count_801_distributes_extra_to_deduce()
    test_target_count_799_distributes_extra_to_guess()
    test_target_count_deterministic_with_seed()
    test_target_count_varies_with_seed()
    test_replay_oversample_refused_by_default()
    test_replay_oversample_allowed_with_flag()
    test_no_duplicate_replay_rows_default()
    test_diagnostics_report_correct_ratio()
    test_target_count_none_uses_everything_available()
    test_target_count_exceeds_category_raises()
    print(
        "OK SFT selection smoke: target-count, balanced split, "
        "determinism, oversample refusal, and diagnostics ratio all verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(test_main())
