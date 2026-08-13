#!/usr/bin/env python3
"""Kaggle-local PEFT LoRA continuation training for rule induction.

One-step smoke run:

    python3 scripts/kaggle_train_lora.py \
      --preset rule_induction_kaggle_smoke \
      --adapter-zip /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip \
      --max-steps 1 \
      --max-seq-length 1024

Dry run without loading the 30B model:

    python3 scripts/kaggle_train_lora.py \
      --preset rule_induction_kaggle_smoke \
      --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import stat
import tempfile
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from transformers.trainer_callback import TrainerCallback
except ImportError:  # pragma: no cover - keeps --help importable off Kaggle.

    class TrainerCallback:  # type: ignore[no-redef]
        pass


DEFAULT_BASE_MODEL_PATH = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/bit_v3_compact_adapter")
DEFAULT_OUTPUT_ZIP = Path("/kaggle/working/submission.zip")
DEFAULT_DIAGNOSTICS_JSON = Path("/kaggle/working/baseline_roundtrip_diagnostics.json")
DEFAULT_CHECKPOINT_DIR = Path("/kaggle/working/bit_v3_compact_checkpoints")
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
PRESETS = (
    "rule_induction_kaggle_smoke",
    "rule_induction_kaggle_pilot",
    "rule_induction_kaggle_v1",
    "bit_specialist_v1",
    "cryptarithm_specialist_v1",
    "bit_v3_compact_sft_v1",
)
REPLAY_LENGTH_POLICIES = ("fit_only", "allow_truncation")
REPLAY_QUOTA_MODES = ("available_proportional", "public_proportional")
COMPATIBILITY_OVERRIDES = ("allow_missing_lm_head",)
KEY_PATTERNS_OF_INTEREST = ("lm_head", "experts", "gate_up_proj", "down_proj")
LM_HEAD_BACKBONE_PREFIX = "base_model.model.backbone.lm_head."
LM_HEAD_HF_PREFIX = "base_model.model.lm_head."
INCOMPATIBLE_TARGET_PARAMETERS = (
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
)
MAX_PRINTED_KEYS = 20
REPLAY_CATEGORIES: tuple[str, ...] = (
    "bit_manipulation",
    "cipher",
    "cryptarithm_deduce",
    "cryptarithm_guess",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "gravity",
    "numeral",
    "unit_conversion",
)
PUBLIC_REPLAY_QUOTAS_512: dict[str, int] = {
    "bit_manipulation": 86,
    "cipher": 85,
    "cryptarithm_deduce": 36,
    "cryptarithm_guess": 9,
    "equation_numeric_deduce": 32,
    "equation_numeric_guess": 7,
    "gravity": 86,
    "numeral": 85,
    "unit_conversion": 86,
}
TARGETED_BIT_FAMILIES = frozenset(
    {"parallel_and", "parallel_or", "parallel_xor", "single_transform"}
)
CRYPTARITHM_TARGET_CATEGORIES = ("cryptarithm_deduce", "cryptarithm_guess")
# Safe-run defaults for the cryptarithm SFT patch. The original SFT
# shipped 1,600 target + 640 replay rows (71.4% target / 28.6% replay);
# this gave a regression on cryptarithm-focused evaluation because the
# model never saw enough non-target signal. The safe defaults below
# flip the ratio to ~55/45 and cap target to 800 rows (400/400) so the
# model is still specialised on cryptarithm but has plenty of replay
# signal to prevent drift.
SAFE_DEFAULT_TARGET_COUNT = 800
SAFE_DEFAULT_REPLAY_COUNT = 640
SAFE_DEFAULT_MAX_STEPS = 40
SAFE_DEFAULT_LEARNING_RATE = 5e-6
SAFE_DEFAULT_SELECTION_SEED = 20260610
TARGET_QUOTA_MODES = ("balanced_per_category",)
BIT_V3_PRESET = "bit_v3_compact_sft_v1"
BIT_V3_TARGET_COUNT = 800
BIT_V3_REPLAY_COUNT = 800
BIT_V3_MAX_SELECTED_TOKENS = 4096
BIT_V3_GRAVITY_FLOOR = 80
BIT_V3_SELECTION_SEED = 20260612
BIT_V3_CHECKPOINT_STEPS = (12, 24, 36, 48)
BIT_V3_PREFIX_STEPS = (12, 24, 36, 48, 60)


def log(message: str) -> None:
    print(f"[kaggle_train_lora] {message}", flush=True)


@dataclass(frozen=True)
class CorpusExample:
    problem_id: str
    segment: str
    category: str
    masked_token_count: int
    unmasked_token_count: int
    token_count: int
    rule_family: str | None = None
    source_kind: str | None = None
    reasoner_version: str | None = None
    source_branch: str | None = None
    verification_result: str | None = None
    answer_anchoring_used: bool = False
    legacy_bit_trace: bool = False

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "CorpusExample":
        return cls(
            problem_id=str(row["problem_id"]),
            segment=str(row["segment"]),
            category=str(row["category"]),
            masked_token_count=int(row.get("masked_token_count", 0)),
            unmasked_token_count=int(row.get("unmasked_token_count", 0)),
            token_count=int(row.get("token_count", 0)),
            rule_family=(
                str(row["rule_family"]) if row.get("rule_family") is not None else None
            ),
            source_kind=(
                str(row["source_kind"]) if row.get("source_kind") is not None else None
            ),
            reasoner_version=(
                str(row["reasoner_version"])
                if row.get("reasoner_version") is not None
                else None
            ),
            source_branch=(
                str(row["source_branch"])
                if row.get("source_branch") is not None
                else None
            ),
            verification_result=(
                str(row["verification_result"])
                if row.get("verification_result") is not None
                else None
            ),
            answer_anchoring_used=bool(row.get("answer_anchoring_used", False)),
            legacy_bit_trace=bool(row.get("legacy_bit_trace", False)),
        )

    def segment_path(self, corpus_dir: Path) -> Path:
        return corpus_dir / self.problem_id / self.segment


@dataclass(frozen=True)
class PresetPlan:
    preset: str
    examples: list[CorpusExample]
    rule_examples: list[CorpusExample]
    replay_examples: list[CorpusExample]
    replay_length_policy: str
    specialist_label: str = "rule_induction"
    excluded_replay_length_count: int = 0
    excluded_replay_supervised_count: int = 0
    replay_candidate_count: int = 0
    replay_quotas: dict[str, int] | None = None
    replay_quota_mode: str = "available_proportional"
    # Selection-safe diagnostics. ``target_count_requested`` is the value
    # the caller asked for (``None`` = "use everything available").
    # ``target_by_category`` and ``replay_by_category`` are the *selected*
    # per-category counts. ``replay_oversampled_count`` is non-zero only
    # when the caller explicitly passed ``--allow-replay-oversampling``
    # and asked for more rows than the unique pool contains; in that
    # case the missing rows are duplicated and surfaced here.
    target_count_requested: int | None = None
    target_quota_mode: str = "balanced_per_category"
    target_by_category: dict[str, int] = field(default_factory=dict)
    target_available_by_category: dict[str, int] = field(default_factory=dict)
    replay_available_unique: int = 0
    replay_by_category: dict[str, int] = field(default_factory=dict)
    replay_oversampled_count: int = 0
    duplicate_count: int = 0

    @property
    def rule_rows(self) -> int:
        return len(self.rule_examples)

    @property
    def replay_rows(self) -> int:
        return len(self.replay_examples)

    @property
    def total_rows(self) -> int:
        return len(self.examples)

    @property
    def target_replay_ratio(self) -> dict[str, float]:
        total = self.total_rows
        if total == 0:
            return {"target": 0.0, "replay": 0.0}
        return {
            "target": self.rule_rows / total,
            "replay": self.replay_rows / total,
        }


@dataclass(frozen=True)
class TokenizedExample:
    problem_id: str
    category: str
    input_ids: list[int]
    labels: list[int]
    original_length: int
    truncated_length: int


@dataclass(frozen=True)
class TruncationReport:
    original_lengths: list[int]
    truncated_lengths: list[int]
    truncated_examples: int


@dataclass(frozen=True)
class ReplayFilterResult:
    eligible: list[CorpusExample]
    excluded_length_count: int
    excluded_supervised_count: int
    candidate_count: int


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def load_corpus_index(path: Path) -> list[CorpusExample]:
    rows = load_jsonl(path)
    examples: list[CorpusExample] = []
    for row in rows:
        if not row.get("included", True):
            continue
        missing = [
            key for key in ("problem_id", "segment", "category") if key not in row
        ]
        if missing:
            raise ValueError(f"Corpus row is missing {missing}: {row}")
        examples.append(CorpusExample.from_row(row))
    if not examples:
        raise ValueError(f"No included corpus rows found in {path}")
    return examples


def _sample_exact(
    examples: list[CorpusExample], count: int, rng: random.Random
) -> list[CorpusExample]:
    if count >= len(examples):
        selected = examples[:]
        rng.shuffle(selected)
        return selected
    return rng.sample(examples, count)


def _target_counts_proportional(
    available: dict[str, list[CorpusExample]], total: int
) -> dict[str, int]:
    population = {cat: len(rows) for cat, rows in available.items() if rows}
    population_total = sum(population.values())
    if total <= 0 or population_total == 0:
        return {cat: 0 for cat in available}

    raw = {cat: total * count / population_total for cat, count in population.items()}
    counts = {
        cat: min(len(available[cat]), int(math.floor(value)))
        for cat, value in raw.items()
    }
    remaining = total - sum(counts.values())
    order = sorted(
        population,
        key=lambda cat: (raw[cat] - math.floor(raw[cat]), population[cat]),
        reverse=True,
    )
    while remaining > 0:
        progressed = False
        for category in order:
            if counts[category] < len(available[category]):
                counts[category] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return {cat: counts.get(cat, 0) for cat in available}


def sample_replay(
    examples: list[CorpusExample], replay_count: int, rng: random.Random
) -> list[CorpusExample]:
    by_category = {
        category: [example for example in examples if example.category == category]
        for category in REPLAY_CATEGORIES
    }
    targets = _target_counts_proportional(by_category, replay_count)
    selected: list[CorpusExample] = []
    for category in REPLAY_CATEGORIES:
        selected.extend(_sample_exact(by_category[category], targets[category], rng))
    rng.shuffle(selected)
    return selected


def _balanced_cryptarithm_quotas(
    available: dict[str, list[CorpusExample]],
    total: int,
) -> dict[str, int]:
    """Split ``total`` across ``CRYPTARITHM_TARGET_CATEGORIES`` as
    evenly as possible. The extra row (when ``total`` is odd) goes to
    the first category in the tuple — this is deterministic and does
    not depend on the RNG, so two calls with the same ``total`` always
    produce the same per-category quotas.

    Returns a dict ``{category: quota}`` in the same order as
    ``CRYPTARITHM_TARGET_CATEGORIES``.
    """
    if total < 0:
        raise ValueError(f"target_count must be non-negative, got {total}")
    n_categories = len(CRYPTARITHM_TARGET_CATEGORIES)
    if n_categories == 0:
        raise ValueError("CRYPTARITHM_TARGET_CATEGORIES is empty")
    base = total // n_categories
    extra = total - base * n_categories
    quotas: dict[str, int] = {}
    for index, category in enumerate(CRYPTARITHM_TARGET_CATEGORIES):
        quotas[category] = base + (1 if index < extra else 0)
    return quotas


def _select_balanced_cryptarithm(
    available_by_category: dict[str, list[CorpusExample]],
    total: int,
    rng: random.Random,
) -> tuple[list[CorpusExample], dict[str, int]]:
    """Sample ``total`` cryptarithm rows split across the two target
    categories using :func:`_balanced_cryptarithm_quotas`. Returns the
    selected rows and the per-category quota that was applied.

    Raises ``ValueError`` if a category has fewer rows than its
    requested quota; the caller should either lower ``--target-count``
    or repackage with more verified rows.
    """
    quotas = _balanced_cryptarithm_quotas(available_by_category, total)
    selected: list[CorpusExample] = []
    for category in CRYPTARITHM_TARGET_CATEGORIES:
        pool = available_by_category.get(category, [])
        quota = quotas[category]
        if len(pool) < quota:
            raise ValueError(
                f"Requested {quota} {category} rows but only {len(pool)} are "
                f"available. Lower --target-count or repackage the corpus with "
                f"more verified {category} rows."
            )
        selected.extend(_sample_exact(pool, quota, rng))
    return selected, quotas


def _unique_problem_ids(rows: Sequence[CorpusExample]) -> set[str]:
    """Return the set of distinct problem_ids in ``rows``."""
    return {row.problem_id for row in rows}


def _count_duplicate_problem_ids(rows: Sequence[CorpusExample]) -> int:
    """Return the number of distinct problem_ids that appear more than
    once in ``rows`` (i.e. how many rows are duplicates of another
    row in the same selection)."""
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        if row.problem_id in seen:
            duplicates.add(row.problem_id)
        else:
            seen.add(row.problem_id)
    return len(duplicates)


def _enforce_replay_no_oversample(
    *,
    available_unique: int,
    requested: int,
    allow_oversampling: bool,
) -> int:
    """Return the number of rows that would have to be duplicated to
    satisfy ``requested``. Raises ``ValueError`` with a clear message
    if the caller has not explicitly opted in via
    ``allow_oversampling=True``.

    The point of this guard is to make it impossible to silently train
    on duplicated replay rows — which would bias the gradients and
    inflate the apparent dataset size without adding new signal.
    """
    if requested <= available_unique:
        return 0
    oversample = requested - available_unique
    if not allow_oversampling:
        raise ValueError(
            f"Requested replay count {requested} exceeds the number of "
            f"available unique replay rows ({available_unique}). Refusing to "
            f"silently duplicate replay rows. Either lower --replay-count, "
            f"repackage the corpus with more unique replay rows, or pass "
            f"--allow-replay-oversampling to acknowledge the duplication "
            f"explicitly (this will oversample by {oversample} rows)."
        )
    return oversample


def replay_examples_by_category(
    examples: Sequence[CorpusExample],
) -> dict[str, list[CorpusExample]]:
    return {
        category: [example for example in examples if example.category == category]
        for category in REPLAY_CATEGORIES
    }


def public_replay_quotas(replay_count: int) -> dict[str, int]:
    if replay_count < 0:
        raise ValueError("replay_count must be non-negative")
    total = sum(PUBLIC_REPLAY_QUOTAS_512.values())
    raw = {
        category: replay_count * quota / total
        for category, quota in PUBLIC_REPLAY_QUOTAS_512.items()
    }
    quotas = {category: int(math.floor(value)) for category, value in raw.items()}
    remaining = replay_count - sum(quotas.values())
    order = sorted(
        REPLAY_CATEGORIES,
        key=lambda category: (
            raw[category] - math.floor(raw[category]),
            PUBLIC_REPLAY_QUOTAS_512[category],
        ),
        reverse=True,
    )
    for category in order[:remaining]:
        quotas[category] += 1
    return quotas


def replay_quotas_for_mode(
    examples: Sequence[CorpusExample],
    *,
    replay_count: int,
    replay_quota_mode: str,
) -> dict[str, int]:
    if replay_quota_mode == "public_proportional":
        return public_replay_quotas(replay_count)
    if replay_quota_mode == "available_proportional":
        by_category = replay_examples_by_category(examples)
        return _target_counts_proportional(by_category, replay_count)
    raise ValueError(
        f"Unknown replay quota mode {replay_quota_mode!r}; expected {REPLAY_QUOTA_MODES}"
    )


def percentile(lengths: Sequence[int], pct: float) -> int | None:
    if not lengths:
        return None
    ordered = sorted(lengths)
    index = math.ceil(pct / 100 * len(ordered)) - 1
    index = max(0, min(index, len(ordered) - 1))
    return ordered[index]


def replay_length_audit_for_category(
    examples: Sequence[CorpusExample],
) -> dict[str, Any]:
    lengths = [example.token_count for example in examples]
    return {
        "safe_rows_at_1024": sum(1 for length in lengths if length <= 1024),
        "safe_rows_at_2048": sum(1 for length in lengths if length <= 2048),
        "safe_rows_at_4096": sum(1 for length in lengths if length <= 4096),
        "minimum_observed_token_length": min(lengths) if lengths else None,
        "p10_token_length": percentile(lengths, 10),
        "p50_token_length": percentile(lengths, 50),
        "p90_token_length": percentile(lengths, 90),
        "total_rows": len(lengths),
    }


def replay_length_audit(
    examples: Sequence[CorpusExample],
) -> dict[str, dict[str, Any]]:
    by_category = replay_examples_by_category(examples)
    return {
        category: replay_length_audit_for_category(by_category[category])
        for category in REPLAY_CATEGORIES
    }


def format_quota_failure(
    *,
    category: str,
    requested_quota: int,
    safe_rows_available: int,
    audit: dict[str, Any],
) -> str:
    return (
        f"Replay quota cannot be satisfied for {category}: "
        f"requested quota={requested_quota}; "
        f"safe rows available at selected max_seq_length={safe_rows_available}; "
        f"safe rows available at 1024={audit['safe_rows_at_1024']}; "
        f"safe rows available at 2048={audit['safe_rows_at_2048']}; "
        f"safe rows available at 4096={audit['safe_rows_at_4096']}; "
        "minimum observed token length="
        f"{audit['minimum_observed_token_length']}; "
        f"p10={audit['p10_token_length']}; "
        f"p50={audit['p50_token_length']}; "
        f"p90={audit['p90_token_length']}"
    )


def sample_replay_with_quotas(
    examples: list[CorpusExample],
    *,
    quotas: dict[str, int],
    rng: random.Random,
    corpus_dir: Path | None,
    max_seq_length: int,
    replay_length_policy: str,
    enforce_supervised_fit: bool,
) -> tuple[list[CorpusExample], int, int]:
    by_category = replay_examples_by_category(examples)
    selected: list[CorpusExample] = []
    excluded_length_count = 0
    excluded_supervised_count = 0
    audit = replay_length_audit(examples)

    for category in REPLAY_CATEGORIES:
        quota = quotas.get(category, 0)
        if quota <= 0:
            continue

        candidates = by_category[category]
        fitting = [
            example for example in candidates if example.token_count <= max_seq_length
        ]
        excluded_length_count += len(candidates) - len(fitting)
        safe_candidates = fitting[:]

        if replay_length_policy == "allow_truncation":
            truncatable = [
                example
                for example in candidates
                if example.token_count > max_seq_length
            ]
            for example in truncatable:
                removes_supervised = (
                    enforce_supervised_fit
                    and corpus_dir is not None
                    and truncation_removes_supervised_tokens(
                        example,
                        corpus_dir=corpus_dir,
                        max_seq_length=max_seq_length,
                    )
                )
                if removes_supervised:
                    excluded_supervised_count += 1
                else:
                    safe_candidates.append(example)

        if len(safe_candidates) < quota:
            raise ValueError(
                format_quota_failure(
                    category=category,
                    requested_quota=quota,
                    safe_rows_available=len(safe_candidates),
                    audit=audit[category],
                )
            )

        if quota <= len(fitting):
            selected.extend(_sample_exact(fitting, quota, rng))
        else:
            selected.extend(fitting)
            remaining = quota - len(fitting)
            fallback = [
                example for example in safe_candidates if example not in fitting
            ]
            selected.extend(_sample_exact(fallback, remaining, rng))

    rng.shuffle(selected)
    return selected, excluded_length_count, excluded_supervised_count


def truncation_removes_supervised_tokens(
    example: CorpusExample, *, corpus_dir: Path, max_seq_length: int
) -> bool:
    tokens, mask = load_tokens_for_example(example, corpus_dir)
    return len(tokens) > max_seq_length and any(mask[max_seq_length:])


def filter_replay_candidates(
    examples: list[CorpusExample],
    *,
    corpus_dir: Path | None,
    max_seq_length: int | None,
    replay_length_policy: str,
    enforce_supervised_fit: bool,
) -> ReplayFilterResult:
    replay_candidates = [
        example for example in examples if example.category in REPLAY_CATEGORIES
    ]
    if corpus_dir is None or max_seq_length is None:
        return ReplayFilterResult(
            eligible=replay_candidates,
            excluded_length_count=0,
            excluded_supervised_count=0,
            candidate_count=len(replay_candidates),
        )

    eligible: list[CorpusExample] = []
    excluded_length_count = 0
    excluded_supervised_count = 0
    for example in replay_candidates:
        removes_supervised = (
            enforce_supervised_fit
            and truncation_removes_supervised_tokens(
                example,
                corpus_dir=corpus_dir,
                max_seq_length=max_seq_length,
            )
        )
        if removes_supervised:
            excluded_supervised_count += 1
            continue
        if replay_length_policy == "fit_only" and example.token_count > max_seq_length:
            excluded_length_count += 1
            continue
        eligible.append(example)

    return ReplayFilterResult(
        eligible=eligible,
        excluded_length_count=excluded_length_count,
        excluded_supervised_count=excluded_supervised_count,
        candidate_count=len(replay_candidates),
    )


def select_preset(
    examples: list[CorpusExample],
    *,
    preset: str,
    replay_count: int | None,
    seed: int,
    corpus_dir: Path | None = None,
    max_seq_length: int | None = None,
    replay_length_policy: str = "allow_truncation",
    replay_quota_mode: str = "available_proportional",
    target_count: int | None = None,
    allow_replay_oversampling: bool = False,
) -> PresetPlan:
    rng = random.Random(seed)
    rule_examples = [
        example for example in examples if example.category == "rule_induction"
    ]
    if not rule_examples and preset not in (
        "bit_specialist_v1",
        "cryptarithm_specialist_v1",
        BIT_V3_PRESET,
    ):
        raise ValueError("No included rule_induction rows found in corpus")

    if preset == "rule_induction_kaggle_smoke":
        rule_rows = _sample_exact(rule_examples, 8, rng)
        replay_rows = sample_replay(examples, 8, rng)
        selected = rule_rows + replay_rows
        rng.shuffle(selected)
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=rule_rows,
            replay_examples=replay_rows,
            replay_length_policy="allow_truncation",
            replay_quota_mode="available_proportional",
        )

    if preset == "rule_induction_kaggle_pilot":
        quotas = replay_quotas_for_mode(
            examples,
            replay_count=replay_count or 512,
            replay_quota_mode=replay_quota_mode,
        )
        replay_rows, excluded_length_count, excluded_supervised_count = (
            sample_replay_with_quotas(
                examples,
                quotas=quotas,
                rng=rng,
                corpus_dir=corpus_dir,
                max_seq_length=max_seq_length or 1024,
                replay_length_policy=replay_length_policy,
                enforce_supervised_fit=True,
            )
        )
        replay_candidates = [
            example for example in examples if example.category in REPLAY_CATEGORIES
        ]
        rule_rows = _sample_exact(rule_examples, 2000, rng)
        selected = rule_rows + replay_rows
        rng.shuffle(selected)
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=rule_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            excluded_replay_length_count=excluded_length_count,
            excluded_replay_supervised_count=excluded_supervised_count,
            replay_candidate_count=len(replay_candidates),
            replay_quotas=quotas,
            replay_quota_mode=replay_quota_mode,
        )

    if preset == "rule_induction_kaggle_v1":
        if replay_quota_mode == "public_proportional":
            quotas = replay_quotas_for_mode(
                examples,
                replay_count=replay_count or 0,
                replay_quota_mode=replay_quota_mode,
            )
            replay_rows, excluded_length_count, excluded_supervised_count = (
                sample_replay_with_quotas(
                    examples,
                    quotas=quotas,
                    rng=rng,
                    corpus_dir=corpus_dir,
                    max_seq_length=max_seq_length or 1024,
                    replay_length_policy=replay_length_policy,
                    enforce_supervised_fit=True,
                )
            )
            replay_candidates = [
                example for example in examples if example.category in REPLAY_CATEGORIES
            ]
            rule_rows = rule_examples[:]
            selected = rule_rows + replay_rows
            rng.shuffle(selected)
            return PresetPlan(
                preset=preset,
                examples=selected,
                rule_examples=rule_rows,
                replay_examples=replay_rows,
                replay_length_policy=replay_length_policy,
                excluded_replay_length_count=excluded_length_count,
                excluded_replay_supervised_count=excluded_supervised_count,
                replay_candidate_count=len(replay_candidates),
                replay_quotas=quotas,
                replay_quota_mode=replay_quota_mode,
            )

        replay_filter = filter_replay_candidates(
            examples,
            corpus_dir=corpus_dir,
            max_seq_length=max_seq_length,
            replay_length_policy=replay_length_policy,
            enforce_supervised_fit=True,
        )
        rule_rows = rule_examples[:]
        replay_rows = sample_replay(replay_filter.eligible, replay_count or 0, rng)
        selected = rule_rows + replay_rows
        rng.shuffle(selected)
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=rule_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            excluded_replay_length_count=replay_filter.excluded_length_count,
            excluded_replay_supervised_count=replay_filter.excluded_supervised_count,
            replay_candidate_count=replay_filter.candidate_count,
            replay_quota_mode=replay_quota_mode,
        )

    if preset == "bit_specialist_v1":
        targeted_rows = [
            example
            for example in examples
            if example.category == "bit_manipulation"
            and example.rule_family in TARGETED_BIT_FAMILIES
        ]
        if not targeted_rows:
            raise ValueError(
                "No included targeted bit_manipulation rows found in corpus"
            )
        targeted_ids = {example.problem_id for example in targeted_rows}
        replay_pool = [
            example for example in examples if example.problem_id not in targeted_ids
        ]
        quotas = replay_quotas_for_mode(
            replay_pool,
            replay_count=replay_count or 256,
            replay_quota_mode=replay_quota_mode,
        )
        replay_rows, excluded_length_count, excluded_supervised_count = (
            sample_replay_with_quotas(
                replay_pool,
                quotas=quotas,
                rng=rng,
                corpus_dir=corpus_dir,
                max_seq_length=max_seq_length or 1024,
                replay_length_policy=replay_length_policy,
                enforce_supervised_fit=True,
            )
        )
        replay_candidates = [
            example for example in replay_pool if example.category in REPLAY_CATEGORIES
        ]
        selected = targeted_rows + replay_rows
        rng.shuffle(selected)
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=targeted_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            specialist_label="targeted bit",
            excluded_replay_length_count=excluded_length_count,
            excluded_replay_supervised_count=excluded_supervised_count,
            replay_candidate_count=len(replay_candidates),
            replay_quotas=quotas,
            replay_quota_mode=replay_quota_mode,
        )

    if preset == "cryptarithm_specialist_v1":
        # ---- 1. Available target pool, per category ----
        available_by_category: dict[str, list[CorpusExample]] = {
            category: [example for example in examples if example.category == category]
            for category in CRYPTARITHM_TARGET_CATEGORIES
        }
        available_target_total = sum(
            len(rows) for rows in available_by_category.values()
        )
        if available_target_total == 0:
            raise ValueError("No included cryptarithm rows found in corpus")

        # ---- 2. Target count + balanced per-category sampling ----
        # ``target_count=None`` means "use everything available". With a
        # finite ``target_count`` the per-category split is balanced
        # (e.g. 800 -> 400/400, 801 -> 401/400 with the extra row
        # deterministically going to ``cryptarithm_deduce``).
        effective_target_count = target_count
        if effective_target_count is None:
            targeted_rows: list[CorpusExample] = []
            target_by_category: dict[str, int] = {}
            for category in CRYPTARITHM_TARGET_CATEGORIES:
                rows = available_by_category[category]
                targeted_rows.extend(rows)
                target_by_category[category] = len(rows)
        else:
            targeted_rows, target_by_category = _select_balanced_cryptarithm(
                available_by_category, effective_target_count, rng
            )
        targeted_ids = {example.problem_id for example in targeted_rows}

        # ---- 3. Replay pool (exclude target problem_ids) ----
        replay_pool = [
            example for example in examples if example.problem_id not in targeted_ids
        ]
        replay_candidates = [
            example for example in replay_pool if example.category in REPLAY_CATEGORIES
        ]
        available_replay_unique = len(
            _unique_problem_ids(
                [ex for ex in replay_candidates if ex.category in REPLAY_CATEGORIES]
            )
        )

        # ---- 4. Replay count, with explicit oversample guard ----
        effective_replay_count = replay_count if replay_count is not None else 640
        oversampled = _enforce_replay_no_oversample(
            available_unique=available_replay_unique,
            requested=effective_replay_count,
            allow_oversampling=allow_replay_oversampling,
        )

        # ---- 5. Replay quota computation ----
        effective_replay_quota_mode = replay_quota_mode
        if replay_quota_mode == "public_proportional":
            # Cryptarithm rows are the target, so they are intentionally
            # absent from replay. Reallocate replay across the remaining
            # public categories.
            quotas = replay_quotas_for_mode(
                replay_pool,
                replay_count=effective_replay_count,
                replay_quota_mode="available_proportional",
            )
            effective_replay_quota_mode = "available_proportional_non_crypt"
        else:
            quotas = replay_quotas_for_mode(
                replay_pool,
                replay_count=effective_replay_count,
                replay_quota_mode=replay_quota_mode,
            )
        replay_rows, excluded_length_count, excluded_supervised_count = (
            sample_replay_with_quotas(
                replay_pool,
                quotas=quotas,
                rng=rng,
                corpus_dir=corpus_dir,
                max_seq_length=max_seq_length or 1024,
                replay_length_policy=replay_length_policy,
                enforce_supervised_fit=True,
            )
        )

        # If the caller explicitly asked for oversampling, top up the
        # selected replay rows to the requested count by sampling with
        # replacement from the already-selected pool. The ``oversampled``
        # count is recorded in the plan so the dry-run log and the
        # diagnostics JSON can both show it.
        if oversampled > 0 and len(replay_rows) < effective_replay_count:
            shortfall = effective_replay_count - len(replay_rows)
            replay_rows = replay_rows + rng.choices(replay_rows, k=shortfall)

        # ---- 6. Final dedup + plan assembly ----
        replay_by_category: dict[str, int] = {}
        for example in replay_rows:
            replay_by_category[example.category] = (
                replay_by_category.get(example.category, 0) + 1
            )
        selected = targeted_rows + replay_rows
        rng.shuffle(selected)
        duplicate_count = _count_duplicate_problem_ids(selected)
        if duplicate_count > 0 and not allow_replay_oversampling:
            # Sanity check: a non-oversampling run should never produce
            # duplicates. If we see any, it's a bug in the sampling
            # helpers — fail loudly rather than silently training on
            # duplicated rows.
            raise RuntimeError(
                f"Selection contains {duplicate_count} duplicate problem_id(s) "
                f"but --allow-replay-oversampling was not set. This is a bug "
                f"in the sampling helpers; refusing to train on a corrupted "
                f"selection."
            )
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=targeted_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            specialist_label="cryptarithm",
            excluded_replay_length_count=excluded_length_count,
            excluded_replay_supervised_count=excluded_supervised_count,
            replay_candidate_count=len(replay_candidates),
            replay_quotas=quotas,
            replay_quota_mode=effective_replay_quota_mode,
            target_count_requested=target_count,
            target_quota_mode="balanced_per_category",
            target_by_category=target_by_category,
            target_available_by_category={
                category: len(available_by_category[category])
                for category in CRYPTARITHM_TARGET_CATEGORIES
            },
            replay_available_unique=available_replay_unique,
            replay_by_category=replay_by_category,
            replay_oversampled_count=oversampled,
            duplicate_count=duplicate_count,
        )

    if preset == BIT_V3_PRESET:
        bit_rows = [
            example
            for example in examples
            if example.category == "bit_manipulation"
            and example.source_kind == "bit_v3_compact"
        ]
        replay_rows = [
            example for example in examples if example.source_kind == "replay"
        ]
        legacy_bit_replay = [
            example for example in replay_rows if example.category == "bit_manipulation"
        ]
        if len(bit_rows) != BIT_V3_TARGET_COUNT:
            raise ValueError(
                f"{BIT_V3_PRESET} requires {BIT_V3_TARGET_COUNT} v3 bit rows; "
                f"found {len(bit_rows)}"
            )
        if len(replay_rows) != BIT_V3_REPLAY_COUNT:
            raise ValueError(
                f"{BIT_V3_PRESET} requires {BIT_V3_REPLAY_COUNT} replay rows; "
                f"found {len(replay_rows)}"
            )
        if legacy_bit_replay:
            raise ValueError("Legacy bit rows leaked into replay")
        if any(row.source_branch != "reasoner-v3-improvements" for row in bit_rows):
            raise ValueError("Every bit row must come from reasoner-v3-improvements")
        if any(row.verification_result != "passed" for row in bit_rows):
            raise ValueError("Every bit row must be blind-verified")
        if any(row.answer_anchoring_used for row in bit_rows):
            raise ValueError("Answer anchoring is not allowed for bit rows")
        if any(row.legacy_bit_trace for row in bit_rows):
            raise ValueError("Old v1 bit traces are not allowed")
        if any(row.token_count > BIT_V3_MAX_SELECTED_TOKENS for row in examples):
            raise ValueError("Selected rows over the 4096-token build cap")
        gravity_rows = [
            example for example in replay_rows if example.category == "gravity"
        ]
        if len(gravity_rows) < BIT_V3_GRAVITY_FLOOR:
            raise ValueError(
                f"Gravity replay floor failed: {len(gravity_rows)} < "
                f"{BIT_V3_GRAVITY_FLOOR}"
            )
        replay_by_category: dict[str, int] = {}
        for example in replay_rows:
            replay_by_category[example.category] = (
                replay_by_category.get(example.category, 0) + 1
            )
        return PresetPlan(
            preset=preset,
            examples=examples[:],
            rule_examples=bit_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            specialist_label="bit v3 compact",
            replay_candidate_count=len(replay_rows),
            replay_quotas=replay_by_category,
            replay_quota_mode="packaged_stratified",
            target_count_requested=BIT_V3_TARGET_COUNT,
            target_quota_mode="packaged_v3_compact",
            target_by_category={"bit_manipulation": len(bit_rows)},
            target_available_by_category={"bit_manipulation": len(bit_rows)},
            replay_available_unique=len(_unique_problem_ids(replay_rows)),
            replay_by_category=replay_by_category,
            replay_oversampled_count=0,
            duplicate_count=_count_duplicate_problem_ids(examples),
        )

    raise ValueError(f"Unknown preset {preset!r}; expected one of {PRESETS}")


def _validate_archive_member(info: zipfile.ZipInfo) -> None:
    normalized_name = info.filename.replace("\\", "/")
    path = PurePosixPath(normalized_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe path in adapter archive: {info.filename}")
    file_type = (info.external_attr >> 16) & 0o170000
    if file_type == stat.S_IFLNK:
        raise ValueError(f"Symlink is not allowed in adapter archive: {info.filename}")


def extract_adapter_zip(adapter_zip: Path, destination: Path) -> None:
    if not adapter_zip.is_file():
        raise FileNotFoundError(f"Adapter archive not found: {adapter_zip}")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(adapter_zip) as archive:
        for info in archive.infolist():
            _validate_archive_member(info)
        archive.extractall(destination)


def find_adapter_dir(root: Path) -> Path:
    candidates: list[Path] = []
    if (root / "adapter_config.json").is_file() and any(
        (root / filename).is_file() for filename in ADAPTER_WEIGHT_FILES
    ):
        candidates.append(root)
    for config_path in root.rglob("adapter_config.json"):
        adapter_dir = config_path.parent
        if adapter_dir == root:
            continue
        if any((adapter_dir / filename).is_file() for filename in ADAPTER_WEIGHT_FILES):
            candidates.append(adapter_dir)
    unique_candidates = sorted(set(candidates))
    if not unique_candidates:
        raise ValueError(
            "No PEFT adapter found. Expected adapter_config.json and one of "
            f"{ADAPTER_WEIGHT_FILES} in the same directory."
        )
    if len(unique_candidates) > 1:
        raise ValueError(
            "Multiple PEFT adapters found: "
            + ", ".join(str(path) for path in unique_candidates)
        )
    return unique_candidates[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_weight_path(adapter_dir: Path) -> Path:
    for filename in ADAPTER_WEIGHT_FILES:
        path = adapter_dir / filename
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No adapter weight file found in {adapter_dir}; expected {ADAPTER_WEIGHT_FILES}"
    )


def read_safetensors_keys(path: Path) -> list[str]:
    if path.suffix != ".safetensors":
        return []
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        return sorted(handle.keys())


def read_safetensors_metadata(path: Path) -> dict[str, str] | None:
    if path.suffix != ".safetensors":
        return None
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    return dict(metadata) if metadata else None


def read_adapter_config(adapter_dir: Path) -> dict[str, Any]:
    config_path = adapter_dir / "adapter_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid adapter config JSON: {config_path}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Adapter config must be a JSON object: {config_path}")
    return config


def write_adapter_config(adapter_dir: Path, config: dict[str, Any]) -> None:
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def keys_matching_patterns(keys: Sequence[str]) -> dict[str, list[str]]:
    return {
        pattern: [key for key in keys if pattern in key]
        for pattern in KEY_PATTERNS_OF_INTEREST
    }


def concise_list(values: Sequence[str], *, limit: int = MAX_PRINTED_KEYS) -> str:
    shown = list(values[:limit])
    suffix = "" if len(values) <= limit else f" ... ({len(values)} total)"
    return json.dumps(shown) + suffix


def inspect_adapter_structure(adapter_dir: Path, *, label: str) -> dict[str, Any]:
    config = read_adapter_config(adapter_dir)
    weight_path = adapter_weight_path(adapter_dir)
    keys = read_safetensors_keys(weight_path)
    diagnostics: dict[str, Any] = {
        "label": label,
        "path": str(adapter_dir),
        "adapter_config": config,
        "weight_file": weight_path.name,
        "file_size": weight_path.stat().st_size,
        "sha256": sha256_file(weight_path),
        "safetensors_key_count": len(keys),
        "safetensors_keys": keys,
        "missing_keys": [],
        "unexpected_keys": [],
        "keys_containing": keys_matching_patterns(keys),
        "matched_lora_target_modules": [],
        "unmatched_target_parameters": [],
        "target_parameter_matches": {},
        "trainable_parameters_by_family": {},
        "expected_adapter_tensors_missing": [],
    }
    return diagnostics


def remap_lm_head_key(key: str) -> str:
    if key.startswith(LM_HEAD_BACKBONE_PREFIX):
        return LM_HEAD_HF_PREFIX + key.removeprefix(LM_HEAD_BACKBONE_PREFIX)
    return key


def remap_lm_head_safetensors(adapter_dir: Path) -> dict[str, Any]:
    weight_path = adapter_weight_path(adapter_dir)
    if weight_path.suffix != ".safetensors":
        return {
            "weight_file": weight_path.name,
            "remapped_lm_head_keys": [],
            "skipped": "weight file is not safetensors",
        }

    from safetensors.torch import load_file, save_file

    tensors = load_file(weight_path)
    metadata = read_safetensors_metadata(weight_path)
    remapped: dict[str, Any] = {}
    remapped_keys: list[str] = []
    for key, tensor in tensors.items():
        new_key = remap_lm_head_key(key)
        if new_key != key:
            remapped_keys.append(f"{key} -> {new_key}")
        if new_key in remapped:
            raise ValueError(f"Remapped safetensors key collision: {new_key}")
        remapped[new_key] = tensor
    if remapped_keys:
        save_file(remapped, weight_path, metadata=metadata)
    return {
        "weight_file": weight_path.name,
        "remapped_lm_head_keys": sorted(remapped_keys),
        "skipped": None,
    }


def remove_incompatible_target_parameters(adapter_dir: Path) -> dict[str, Any]:
    config = read_adapter_config(adapter_dir)
    original_config = dict(config)
    target_parameters = config.get("target_parameters")
    removed: list[str] = []
    kept: list[str] = []
    if isinstance(target_parameters, list):
        for value in target_parameters:
            target = str(value)
            if target in INCOMPATIBLE_TARGET_PARAMETERS:
                removed.append(target)
            else:
                kept.append(target)
        if removed:
            if kept:
                config["target_parameters"] = kept
            else:
                config.pop("target_parameters", None)
            write_adapter_config(adapter_dir, config)
    return {
        "original_config": original_config,
        "normalized_config": config,
        "removed_incompatible_target_parameters": removed,
        "kept_target_parameters": kept,
    }


def normalize_adapter_for_peft(
    adapter_dir: Path, work_root: Path
) -> tuple[Path, dict[str, Any]]:
    mounted_adapter = inspect_adapter_structure(adapter_dir, label="mounted_original")
    work_root.mkdir(parents=True, exist_ok=True)
    normalized_root = Path(
        tempfile.mkdtemp(prefix="normalized_adapter_", dir=str(work_root))
    )
    normalized_dir = normalized_root / "adapter"
    shutil.copytree(adapter_dir, normalized_dir)

    log(
        "original adapter config: "
        f"{json.dumps(mounted_adapter['adapter_config'], sort_keys=True)}"
    )
    key_report = remap_lm_head_safetensors(normalized_dir)
    config_report = remove_incompatible_target_parameters(normalized_dir)
    log(f"remapped lm_head keys: {concise_list(key_report['remapped_lm_head_keys'])}")
    log(
        "removed incompatible target_parameters: "
        f"{config_report['removed_incompatible_target_parameters']}"
    )
    log(f"normalized adapter output path: {normalized_dir}")

    report = {
        "mounted_adapter": mounted_adapter,
        "normalized_adapter_path": str(normalized_dir),
        **key_report,
        **config_report,
    }
    return normalized_dir, report


def normalize_adapter_key(key: str) -> str:
    return key.replace(".default.", ".")


def compare_adapter_keys(
    expected_keys: Sequence[str],
    actual_keys: Sequence[str],
    *,
    normalize: bool = True,
) -> dict[str, Any]:
    if normalize:
        expected = {normalize_adapter_key(key) for key in expected_keys}
        actual = {normalize_adapter_key(key) for key in actual_keys}
    else:
        expected = set(expected_keys)
        actual = set(actual_keys)
    return {
        "missing_keys": sorted(expected - actual),
        "unexpected_keys": sorted(actual - expected),
        "same_keys": expected == actual,
        "normalized": normalize,
    }


def module_family(parameter_name: str) -> str:
    if "lm_head" in parameter_name:
        return "lm_head"
    if "gate_up_proj" in parameter_name:
        return "gate_up_proj"
    if "down_proj" in parameter_name:
        return "down_proj"
    if "experts" in parameter_name:
        return "experts"
    if "self_attn" in parameter_name or "_attn" in parameter_name:
        return "attention"
    if "mlp" in parameter_name:
        return "mlp"
    if "embed" in parameter_name:
        return "embedding"
    return "other"


def inspect_loaded_adapter(
    model: Any,
    original_adapter: dict[str, Any],
) -> dict[str, Any]:
    config = original_adapter["adapter_config"]
    target_parameters = [
        str(value) for value in (config.get("target_parameters") or [])
    ]
    parameter_names = [name for name, _ in model.named_parameters()]
    target_parameter_matches = {
        target: [name for name in parameter_names if target in name]
        for target in target_parameters
    }
    unmatched_target_parameters = [
        target for target, matches in target_parameter_matches.items() if not matches
    ]

    matched_lora_target_modules: set[str] = set()
    trainable_by_family: dict[str, int] = {}
    expected_adapter_keys: list[str] = []
    checkpoint_key_set = {
        normalize_adapter_key(key) for key in original_adapter["safetensors_keys"]
    }
    for name, parameter in model.named_parameters():
        normalized_name = normalize_adapter_key(name)
        if "lora_" in name:
            matched_lora_target_modules.add(name.rsplit(".lora_", 1)[0])
        if parameter.requires_grad:
            trainable_by_family[module_family(name)] = (
                trainable_by_family.get(module_family(name), 0) + parameter.numel()
            )
        if "lora_" in name or normalized_name in checkpoint_key_set:
            expected_adapter_keys.append(name)

    comparison = compare_adapter_keys(
        expected_adapter_keys,
        original_adapter["safetensors_keys"],
        normalize=True,
    )
    return {
        "matched_lora_target_modules": sorted(matched_lora_target_modules),
        "target_parameter_matches": target_parameter_matches,
        "unmatched_target_parameters": unmatched_target_parameters,
        "trainable_parameters_by_family": dict(sorted(trainable_by_family.items())),
        "expected_adapter_tensors": sorted(expected_adapter_keys),
        "expected_adapter_tensors_missing": comparison["missing_keys"],
        "unexpected_checkpoint_tensors": comparison["unexpected_keys"],
    }


def build_diagnostics_report(
    *,
    mode: str,
    original_adapter: dict[str, Any] | None = None,
    saved_adapter: dict[str, Any] | None = None,
    loaded_adapter: dict[str, Any] | None = None,
    mounted_adapter: dict[str, Any] | None = None,
    normalization: dict[str, Any] | None = None,
    strict: bool = False,
    compatibility_overrides: Sequence[str] = (),
    selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    comparison: dict[str, Any] | None = None
    loaded_original_comparison: dict[str, Any] | None = None
    loaded_saved_comparison: dict[str, Any] | None = None
    if original_adapter is not None and saved_adapter is not None:
        comparison = compare_adapter_keys(
            original_adapter["safetensors_keys"],
            saved_adapter["safetensors_keys"],
            normalize=True,
        )
    if loaded_adapter is not None and original_adapter is not None:
        loaded_original_comparison = compare_adapter_keys(
            loaded_adapter.get("expected_adapter_tensors", []),
            original_adapter["safetensors_keys"],
            normalize=True,
        )
        original_adapter["missing_keys"] = loaded_original_comparison["missing_keys"]
        original_adapter["unexpected_keys"] = loaded_original_comparison[
            "unexpected_keys"
        ]
        for field in (
            "matched_lora_target_modules",
            "unmatched_target_parameters",
            "target_parameter_matches",
            "trainable_parameters_by_family",
            "expected_adapter_tensors_missing",
        ):
            original_adapter[field] = loaded_adapter.get(field, original_adapter[field])
    if loaded_adapter is not None and saved_adapter is not None:
        loaded_saved_comparison = compare_adapter_keys(
            loaded_adapter.get("expected_adapter_tensors", []),
            saved_adapter["safetensors_keys"],
            normalize=True,
        )
        saved_adapter["missing_keys"] = loaded_saved_comparison["missing_keys"]
        saved_adapter["unexpected_keys"] = loaded_saved_comparison["unexpected_keys"]
        for field in (
            "matched_lora_target_modules",
            "unmatched_target_parameters",
            "target_parameter_matches",
            "trainable_parameters_by_family",
            "expected_adapter_tensors_missing",
        ):
            saved_adapter[field] = loaded_adapter.get(field, saved_adapter[field])

    report = {
        "mode": mode,
        "mounted_adapter": mounted_adapter,
        "normalization": normalization,
        "original_adapter": original_adapter,
        "saved_adapter": saved_adapter,
        "loaded_adapter": loaded_adapter,
        "comparison": comparison,
        "loaded_original_comparison": loaded_original_comparison,
        "loaded_saved_comparison": loaded_saved_comparison,
        "selection": selection,
        "compatibility": {
            "strict": strict,
            "overrides": list(compatibility_overrides),
            "errors": [],
            "notes": [
                "In-memory PEFT parameter names include the adapter name "
                "'.default.'; structure comparisons normalize that segment to "
                "match save_pretrained safetensors keys."
            ],
        },
    }
    return report


def validate_adapter_report(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    loaded_adapter = report.get("loaded_adapter") or {}
    comparison = report.get("comparison") or {}
    loaded_saved_comparison = report.get("loaded_saved_comparison") or {}

    missing_expected = list(loaded_adapter.get("expected_adapter_tensors_missing", []))
    if missing_expected:
        errors.append(
            "Expected adapter tensors are missing from the checkpoint: "
            + ", ".join(missing_expected)
        )
    unexpected_checkpoint = list(
        loaded_adapter.get("unexpected_checkpoint_tensors", [])
    )
    if unexpected_checkpoint:
        errors.append(
            "Unexpected checkpoint tensors were loaded: "
            + ", ".join(unexpected_checkpoint)
        )

    unmatched = loaded_adapter.get("unmatched_target_parameters", [])
    if unmatched:
        errors.append(
            "Configured target_parameters matched no model parameters: "
            + ", ".join(unmatched)
        )

    saved_missing = list(loaded_saved_comparison.get("missing_keys", []))
    saved_unexpected = list(loaded_saved_comparison.get("unexpected_keys", []))
    if loaded_saved_comparison and (saved_missing or saved_unexpected):
        errors.append(
            "Saved adapter keys differ from loaded adapter keys. "
            f"missing={saved_missing}; "
            f"unexpected={saved_unexpected}"
        )
    roundtrip_missing = list(comparison.get("missing_keys", []))
    roundtrip_unexpected = list(comparison.get("unexpected_keys", []))
    if comparison and (roundtrip_missing or roundtrip_unexpected):
        errors.append(
            "Round-trip saved adapter keys differ from normalized adapter keys. "
            f"missing={roundtrip_missing}; "
            f"unexpected={roundtrip_unexpected}"
        )
    report["compatibility"]["errors"] = errors
    return errors


def print_adapter_diagnostics(report: dict[str, Any]) -> None:
    for adapter_label in ("mounted_adapter", "original_adapter", "saved_adapter"):
        adapter = report.get(adapter_label)
        if not adapter:
            continue
        log(
            f"{adapter['label']} adapter config: {json.dumps(adapter['adapter_config'], sort_keys=True)}"
        )
        log(
            f"{adapter['label']} weight file: {adapter['weight_file']} "
            f"size={adapter['file_size']} sha256={adapter['sha256']}"
        )
        log(
            f"{adapter['label']} safetensors key count: {adapter['safetensors_key_count']}"
        )
        log(f"{adapter['label']} missing keys: {concise_list(adapter['missing_keys'])}")
        log(
            f"{adapter['label']} unexpected keys: "
            f"{concise_list(adapter['unexpected_keys'])}"
        )
        for pattern, keys in adapter["keys_containing"].items():
            log(f"{adapter['label']} keys containing {pattern!r}: {concise_list(keys)}")

    normalization = report.get("normalization")
    if normalization:
        log(
            "remapped lm_head keys: "
            f"{concise_list(normalization.get('remapped_lm_head_keys', []))}"
        )
        log(
            "removed incompatible target_parameters: "
            f"{normalization.get('removed_incompatible_target_parameters', [])}"
        )
        log(
            "normalized adapter output path: "
            f"{normalization.get('normalized_adapter_path')}"
        )

    loaded = report.get("loaded_adapter")
    if loaded:
        log(f"Matched LoRA target modules: {loaded['matched_lora_target_modules']}")
        log(f"Unmatched target_parameters: {loaded['unmatched_target_parameters']}")
        log(
            "Trainable parameter count by module family: "
            f"{loaded['trainable_parameters_by_family']}"
        )
        log(
            "Expected adapter tensors missing from checkpoint: "
            f"{concise_list(loaded['expected_adapter_tensors_missing'])}"
        )
        log(
            "Unexpected checkpoint tensors: "
            f"{concise_list(loaded['unexpected_checkpoint_tensors'])}"
        )

    errors = report["compatibility"].get("errors", [])
    if errors:
        for error in errors:
            log(f"STRICT VALIDATION ERROR: {error}")


def write_diagnostics_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    log(f"Wrote diagnostics JSON: {path}")


@contextmanager
def resolved_adapter_dir(
    adapter_source: Path | None, extract_root: Path
) -> Iterator[Path | None]:
    if adapter_source is None:
        yield None
        return
    if adapter_source.is_dir():
        yield find_adapter_dir(adapter_source)
        return
    if adapter_source.is_file() and adapter_source.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(
            prefix="baseline_adapter_", dir=str(extract_root)
        ) as temp_dir:
            extracted_root = Path(temp_dir)
            extract_adapter_zip(adapter_source, extracted_root)
            yield find_adapter_dir(extracted_root)
        return
    raise FileNotFoundError(
        f"Adapter source must be a .zip archive or extracted adapter directory: {adapter_source}"
    )


def load_tokens_for_example(
    example: CorpusExample, corpus_dir: Path
) -> tuple[list[int], list[int]]:
    path = example.segment_path(corpus_dir)
    rows = load_jsonl(path)
    tokens: list[int] = []
    mask: list[int] = []
    for row in rows:
        row_tokens = row.get("tokens")
        if not isinstance(row_tokens, list):
            raise ValueError(f"Missing token list in {path}: {row}")
        token_values = [int(token) for token in row_tokens]
        tokens.extend(token_values)
        mask_value = 1 if row.get("type") == "unmasked" else 0
        mask.extend([mask_value] * len(token_values))
    if len(tokens) != len(mask):
        raise ValueError(f"Token/mask length mismatch for {path}")
    if not tokens:
        raise ValueError(f"No tokens found in {path}")
    return tokens, mask


def tokenize_examples(
    examples: Sequence[CorpusExample],
    *,
    corpus_dir: Path,
    max_seq_length: int,
) -> tuple[list[TokenizedExample], TruncationReport]:
    tokenized: list[TokenizedExample] = []
    original_lengths: list[int] = []
    truncated_lengths: list[int] = []
    truncated_examples = 0

    for example in examples:
        tokens, mask = load_tokens_for_example(example, corpus_dir)
        original_length = len(tokens)
        truncated_length = min(original_length, max_seq_length)
        if truncated_length < original_length:
            truncated_examples += 1
        tokens = tokens[:truncated_length]
        mask = mask[:truncated_length]
        original_lengths.append(original_length)
        truncated_lengths.append(truncated_length)

        if len(tokens) < 1:
            continue
        # No manual shift: HF's causal LM head applies the standard
        # `logits[..., :-1, :]` vs `labels[..., 1:]` shift internally. Doing
        # the shift here as well (the previous `tokens[1:]` / `tokens[:-1]`
        # pattern) double-shifts the prediction target and the loss is
        # computed one position off from the supervised span.
        labels = [token if train else -100 for token, train in zip(tokens, mask)]
        if all(label == -100 for label in labels):
            continue
        tokenized.append(
            TokenizedExample(
                problem_id=example.problem_id,
                category=example.category,
                input_ids=tokens,
                labels=labels,
                original_length=original_length,
                truncated_length=truncated_length,
            )
        )

    return (
        tokenized,
        TruncationReport(
            original_lengths=original_lengths,
            truncated_lengths=truncated_lengths,
            truncated_examples=truncated_examples,
        ),
    )


class TokenDataset:
    def __init__(self, examples: Sequence[TokenizedExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        example = self.examples[index]
        return {"input_ids": example.input_ids, "labels": example.labels}


class CausalLmCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        max_len = max(len(feature["input_ids"]) for feature in features)
        input_ids: list[list[int]] = []
        labels: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad_len)
            labels.append(feature["labels"] + [-100] * pad_len)
            attention_mask.append([1] * len(feature["input_ids"]) + [0] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def format_lengths(lengths: Sequence[int], *, limit: int = 16) -> str:
    shown = ", ".join(str(length) for length in lengths[:limit])
    if len(lengths) > limit:
        shown += f", ... ({len(lengths)} total)"
    return shown


def print_truncation_report(report: TruncationReport) -> None:
    log(f"Original token lengths: {format_lengths(report.original_lengths)}")
    log(f"Truncated token lengths: {format_lengths(report.truncated_lengths)}")
    log(f"Truncated examples: {report.truncated_examples}")


def print_replay_length_audit(examples: Sequence[CorpusExample]) -> None:
    log("Replay length coverage audit:")
    audit = replay_length_audit(examples)
    for category in REPLAY_CATEGORIES:
        entry = audit[category]
        log(
            f"  {category}: total={entry['total_rows']}, "
            f"safe@1024={entry['safe_rows_at_1024']}, "
            f"safe@2048={entry['safe_rows_at_2048']}, "
            f"safe@4096={entry['safe_rows_at_4096']}, "
            f"min={entry['minimum_observed_token_length']}, "
            f"p10={entry['p10_token_length']}, "
            f"p50={entry['p50_token_length']}, "
            f"p90={entry['p90_token_length']}"
        )


def selected_group_truncation_count(
    examples: Sequence[CorpusExample], *, max_seq_length: int
) -> int:
    return sum(1 for example in examples if example.token_count > max_seq_length)


def selection_to_diagnostics(plan: PresetPlan) -> dict[str, Any]:
    """Convert a PresetPlan into a JSON-friendly diagnostics payload.

    Used both for the dry-run log (via :func:`print_selection_plan`) and
    for embedding in the adapter diagnostics JSON (via
    :func:`build_diagnostics_report`'s ``selection=`` key).
    """
    target_available_total = sum(plan.target_available_by_category.values())
    ratio = plan.target_replay_ratio
    return {
        "preset": plan.preset,
        "target_count_requested": plan.target_count_requested,
        "target_quota_mode": plan.target_quota_mode,
        "target_available": target_available_total,
        "target_selected": plan.rule_rows,
        "target_available_by_category": dict(
            sorted(plan.target_available_by_category.items())
        ),
        "target_selected_by_category": dict(sorted(plan.target_by_category.items())),
        "replay_available_unique": plan.replay_available_unique,
        "replay_selected": plan.replay_rows,
        "replay_selected_by_category": dict(sorted(plan.replay_by_category.items())),
        "replay_quotas": dict(
            sorted(plan.replay_quotas.items()) if plan.replay_quotas else []
        ),
        "replay_quota_mode": plan.replay_quota_mode,
        "replay_oversampled_count": plan.replay_oversampled_count,
        "duplicate_count": plan.duplicate_count,
        "target_replay_ratio": {
            "target": round(ratio["target"], 4),
            "replay": round(ratio["replay"], 4),
        },
        "total_rows": plan.total_rows,
    }


def print_selection_plan(plan: PresetPlan) -> None:
    """Print the new selection-safe diagnostics block. Idempotent with
    :func:`print_plan`, which only logs the older counts."""
    diag = selection_to_diagnostics(plan)
    log("Selection diagnostics:")
    log(
        "  target: "
        f"requested={diag['target_count_requested']}, "
        f"available={diag['target_available']}, "
        f"selected={diag['target_selected']}, "
        f"quota_mode={diag['target_quota_mode']}"
    )
    log("  target by category (available / selected):")
    target_categories = sorted(
        set(diag["target_available_by_category"])
        | set(diag["target_selected_by_category"])
    )
    for category in target_categories:
        available = diag["target_available_by_category"].get(category, 0)
        selected = diag["target_selected_by_category"].get(category, 0)
        log(f"    {category}: {available} / {selected}")
    log(
        "  replay: "
        f"available_unique={diag['replay_available_unique']}, "
        f"selected={diag['replay_selected']}, "
        f"oversampled={diag['replay_oversampled_count']}, "
        f"quota_mode={diag['replay_quota_mode']}"
    )
    log("  replay by category (selected):")
    for category in REPLAY_CATEGORIES:
        count = diag["replay_selected_by_category"].get(category, 0)
        if count:
            log(f"    {category}: {count}")
    log(
        "  selection ratio: "
        f"target={diag['target_replay_ratio']['target']:.4f} "
        f"({diag['target_selected']}/{diag['total_rows']}), "
        f"replay={diag['target_replay_ratio']['replay']:.4f} "
        f"({diag['replay_selected']}/{diag['total_rows']})"
    )
    log(f"  duplicate problem_id count in final selection: {diag['duplicate_count']}")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def category_stats(examples: Sequence[CorpusExample]) -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    for example in examples:
        entry = stats.setdefault(
            example.category,
            {"rows": 0, "tokens": 0, "masked_tokens": 0, "unmasked_tokens": 0},
        )
        entry["rows"] += 1
        entry["tokens"] += example.token_count
        entry["masked_tokens"] += example.masked_token_count
        entry["unmasked_tokens"] += example.unmasked_token_count
    return stats


def bit_v3_prefix_report(
    examples: Sequence[CorpusExample],
) -> dict[int, dict[str, Any]]:
    report: dict[int, dict[str, Any]] = {}
    for step in BIT_V3_PREFIX_STEPS:
        prefix = list(examples[: step * 8])
        by_category: dict[str, int] = {}
        by_source: dict[str, int] = {}
        supervised_by_category: dict[str, int] = {}
        for example in prefix:
            by_category[example.category] = by_category.get(example.category, 0) + 1
            source = example.source_kind or "unknown"
            by_source[source] = by_source.get(source, 0) + 1
            supervised_by_category[example.category] = (
                supervised_by_category.get(example.category, 0)
                + example.unmasked_token_count
            )
        total_supervised = sum(supervised_by_category.values())
        supervised_share_by_category = {
            category: round(count / total_supervised, 6) if total_supervised else 0.0
            for category, count in supervised_by_category.items()
        }
        report[step] = {
            "rows": len(prefix),
            "source_counts": dict(sorted(by_source.items())),
            "category_counts": dict(sorted(by_category.items())),
            "supervised_tokens_by_category": dict(
                sorted(supervised_by_category.items())
            ),
            "supervised_token_share_by_category": dict(
                sorted(supervised_share_by_category.items())
            ),
        }
    return report


def validate_bit_v3_gate(
    *,
    plan: PresetPlan,
    truncation: TruncationReport,
) -> None:
    if plan.preset != BIT_V3_PRESET:
        return
    errors: list[str] = []
    stats = category_stats(plan.examples)
    total_supervised = sum(entry["unmasked_tokens"] for entry in stats.values())
    bit_supervised = stats.get("bit_manipulation", {}).get("unmasked_tokens", 0)
    bit_share = bit_supervised / total_supervised if total_supervised else 0.0
    legacy_bit_replay = [
        example
        for example in plan.replay_examples
        if example.category == "bit_manipulation"
    ]
    over_cap = [
        example
        for example in plan.examples
        if example.token_count > BIT_V3_MAX_SELECTED_TOKENS
    ]
    gravity_count = sum(
        1 for example in plan.replay_examples if example.category == "gravity"
    )
    if plan.total_rows != BIT_V3_TARGET_COUNT + BIT_V3_REPLAY_COUNT:
        errors.append(f"Selected rows: {plan.total_rows} != 1600")
    if plan.rule_rows != BIT_V3_TARGET_COUNT:
        errors.append(f"Selected bit v3 compact rows: {plan.rule_rows} != 800")
    if plan.replay_rows != BIT_V3_REPLAY_COUNT:
        errors.append(f"Selected replay rows: {plan.replay_rows} != 800")
    if legacy_bit_replay:
        errors.append(f"Legacy bit rows in replay: {len(legacy_bit_replay)} != 0")
    if gravity_count < BIT_V3_GRAVITY_FLOOR:
        errors.append(f"Gravity replay rows: {gravity_count} < 80")
    if over_cap:
        errors.append(f"Selected rows over 4096 tokens: {len(over_cap)} != 0")
    if truncation.truncated_examples:
        errors.append(f"Truncated rows: {truncation.truncated_examples} != 0")
    if not 0.20 <= bit_share <= 0.25:
        errors.append(f"Bit supervised-token share outside 20%-25%: {bit_share:.6f}")

    log("bit_v3_compact_sft_v1 dry-run gate:")
    log(f"  Selected rows: {plan.total_rows}")
    log(f"  Selected bit v3 compact rows: {plan.rule_rows}")
    log(f"  Selected replay rows: {plan.replay_rows}")
    log(f"  Legacy bit rows in replay: {len(legacy_bit_replay)}")
    log(f"  Gravity replay rows: {gravity_count}")
    log(f"  Selected rows over 4096 tokens: {len(over_cap)}")
    log(f"  Truncated rows: {truncation.truncated_examples}")
    log(f"  Bit supervised-token share: {bit_share:.6f}")
    log("bit_v3_compact_sft_v1 prefix composition:")
    for step, entry in bit_v3_prefix_report(plan.examples).items():
        log(
            f"  step {step}: rows={entry['rows']} "
            f"sources={entry['source_counts']} "
            f"categories={entry['category_counts']} "
            f"supervised={entry['supervised_tokens_by_category']} "
            f"supervised_shares={entry['supervised_token_share_by_category']}"
        )
    if errors:
        raise ValueError("bit_v3 dry-run gate failed: " + "; ".join(errors))


def print_plan(
    *,
    base_model_path: Path,
    adapter_path: Path | None,
    corpus_index: Path,
    corpus_dir: Path,
    plan: PresetPlan,
    args: argparse.Namespace,
) -> None:
    log(f"Base-model path: {base_model_path}")
    log(
        f"Adapter path: {adapter_path if adapter_path is not None else '(not provided)'}"
    )
    log(f"Corpus index: {corpus_index}")
    log(f"Corpus dir: {corpus_dir}")
    log(f"Preset: {plan.preset}")
    log(f"Selected rows: {len(plan.examples)}")
    log(f"Selected {plan.specialist_label} rows: {plan.rule_rows}")
    log(f"Selected replay rows: {plan.replay_rows}")
    log(f"Replay quota mode: {plan.replay_quota_mode}")
    # Selection-safe diagnostics surface (target/replay ratio, oversample
    # count, duplicate count). The full breakdown is in
    # ``print_selection_plan``; the two lines here are a quick gut-check.
    if plan.replay_rows > 0:
        ratio = plan.target_replay_ratio
        log(
            "Selection ratio: "
            f"target={ratio['target']:.4f} ({plan.rule_rows}/{plan.total_rows}), "
            f"replay={ratio['replay']:.4f} ({plan.replay_rows}/{plan.total_rows})"
        )
    if plan.replay_oversampled_count > 0:
        log(
            f"WARNING: --allow-replay-oversampling was used; "
            f"{plan.replay_oversampled_count} replay row(s) were duplicated."
        )
    if plan.duplicate_count > 0:
        log(
            f"WARNING: final selection contains {plan.duplicate_count} "
            f"duplicate problem_id(s); inspect selection_to_diagnostics()."
        )
    if plan.replay_quotas:
        log("Replay quotas:")
        for category in REPLAY_CATEGORIES:
            log(f"  {category}: {plan.replay_quotas.get(category, 0)}")
    log(f"Replay length policy: {plan.replay_length_policy}")
    log(f"Replay candidate rows: {plan.replay_candidate_count}")
    log(f"Excluded replay rows due to length: {plan.excluded_replay_length_count}")
    log(
        "Excluded replay rows due to supervised-token truncation: "
        f"{plan.excluded_replay_supervised_count}"
    )
    log(
        "Selected truncated rows: "
        f"{plan.specialist_label}={selected_group_truncation_count(plan.rule_examples, max_seq_length=args.max_seq_length)}, "
        f"replay={selected_group_truncation_count(plan.replay_examples, max_seq_length=args.max_seq_length)}"
    )
    log("Selected categories:")
    for category, stats in sorted(category_stats(plan.examples).items()):
        log(
            f"  {category}: {stats['rows']} rows, {stats['tokens']} tokens, "
            f"{stats['unmasked_tokens']} unmasked"
        )
    log(
        "Planned hyperparameters: "
        f"max_seq_length={args.max_seq_length}, max_steps={args.max_steps}, "
        f"per_device_train_batch_size=1, "
        f"gradient_accumulation_steps={args.gradient_accumulation_steps}, "
        f"learning_rate={args.learning_rate}, replay_count={args.replay_count}, "
        "torch_dtype=bfloat16, gradient_checkpointing=True, use_cache=False"
    )
    if args.seconds_per_step is not None:
        training_seconds = args.seconds_per_step * args.max_steps
        log(f"Estimated training duration: {format_duration(training_seconds)}")
        log(
            "Estimated duration with 8-minute model-load allowance: "
            f"{format_duration(training_seconds + 8 * 60)}"
        )


def require_path(path: Path, *, kind: str) -> None:
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    if kind == "dir" and not path.is_dir():
        raise FileNotFoundError(f"Required directory not found: {path}")


def cuda_allocated_gib() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / 1024**3


def cuda_peak_gib() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024**3


def gpu_name() -> str:
    import torch

    if not torch.cuda.is_available():
        return "CUDA unavailable"
    return str(torch.cuda.get_device_name(0))


def trainable_parameter_summary(model: Any) -> tuple[int, int, float]:
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    pct = trainable / total * 100 if total else 0.0
    return trainable, total, pct


def _freeze_diagnostics(model: Any) -> dict[str, Any]:
    """Compact per-family trainable-parameter snapshot used around the
    post-PEFT freeze. ``module_family`` is the same classifier used by
    ``inspect_loaded_adapter`` so the labels in the diagnostics line up
    with the rest of the report."""
    total_trainable = 0
    lora_trainable = 0
    non_lora_trainable = 0
    embedding_trainable = 0
    trainable_by_family: dict[str, int] = {}
    sample_non_lora_trainable: list[str] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        numel = parameter.numel()
        total_trainable += numel
        family = module_family(name)
        trainable_by_family[family] = trainable_by_family.get(family, 0) + numel
        if "lora_" in name:
            lora_trainable += numel
        else:
            non_lora_trainable += numel
            if len(sample_non_lora_trainable) < 20:
                sample_non_lora_trainable.append(name)
        if family == "embedding":
            embedding_trainable += numel
    return {
        "total_trainable_parameters": total_trainable,
        "lora_trainable_parameters": lora_trainable,
        "non_lora_trainable_parameters": non_lora_trainable,
        "embedding_trainable_parameters": embedding_trainable,
        "trainable_parameters_by_family": dict(sorted(trainable_by_family.items())),
        "sample_non_lora_trainable_names": sample_non_lora_trainable,
    }


def assert_lora_only_trainable(model: Any) -> list[str]:
    """Defense-in-depth: scan the model and return the list of any
    non-LoRA parameters that are still trainable. Raises ``RuntimeError``
    with the offending names if the list is non-empty.

    Used in two places: at the end of :func:`enforce_lora_only_trainable`
    to catch the case where the freeze loop somehow missed a parameter,
    and again immediately before the Hugging Face ``Trainer`` is
    constructed so the optimizer is guaranteed to see only LoRA
    parameters.
    """
    unexpected_trainable = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_" not in name
    ]
    if unexpected_trainable:
        raise RuntimeError(
            "Non-LoRA parameters remain trainable after freeze: "
            + ", ".join(unexpected_trainable[:20])
        )
    return unexpected_trainable


def enforce_lora_only_trainable(model: Any) -> dict[str, Any]:
    """Hard-freeze every non-LoRA parameter on a PeftModel and return a
    pre/post diagnostic pair.

    Why this exists
    ---------------
    ``PeftModel.from_pretrained(..., is_trainable=True)`` does an initial
    freeze + then re-calls ``enable_input_require_grads()`` so the input
    embedding stays in the grad graph (grad-ckpt backprop needs it). The
    side effect is that the embedding weight is left with
    ``requires_grad=True`` — which the Hugging Face ``Trainer`` then picks
    up when it builds its default AdamW from
    ``model.parameters() if p.requires_grad``. Every step nudges the 30B
    base model's token embedding. The saved adapter is consumed against
    the *original* base weights, so the LoRA ends up trained to
    compensate for a perturbation that is not there at inference time.
    The visible symptom is a steep drop in cryptarithm LB (0.86 → 0.48).

    This helper snapshots pre-freeze state, runs the freeze, snapshots
    again, and raises ``RuntimeError`` if any non-LoRA parameter is
    still trainable. The ``Trainer`` is built after this returns, so its
    optimizer is guaranteed to see only LoRA parameters.

    Returns
    -------
    dict with ``pre_freeze`` and ``post_freeze`` keys, each a
    ``_freeze_diagnostics`` payload.
    """
    pre_freeze = _freeze_diagnostics(model)
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            parameter.requires_grad = False
    post_freeze = _freeze_diagnostics(model)
    assert_lora_only_trainable(model)
    return {"pre_freeze": pre_freeze, "post_freeze": post_freeze}


def _log_freeze_diagnostics(stage: str, snapshot: dict[str, Any]) -> None:
    sample = snapshot["sample_non_lora_trainable_names"]
    log(
        f"{stage} trainable: "
        f"total={snapshot['total_trainable_parameters']:,} "
        f"lora={snapshot['lora_trainable_parameters']:,} "
        f"non_lora={snapshot['non_lora_trainable_parameters']:,} "
        f"embedding={snapshot['embedding_trainable_parameters']:,}"
    )
    if sample:
        log(f"{stage} unexpected non-LoRA trainable names: " + ", ".join(sample))


def save_adapter_zip(adapter_dir: Path, output_zip: Path) -> None:
    required = ("adapter_config.json", "adapter_model.safetensors")
    missing = [name for name in required if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Saved adapter is missing required files for evaluator ZIP: {missing}"
        )
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in required:
            archive.write(adapter_dir / filename, arcname=filename)


def validate_submission_zip(output_zip: Path) -> None:
    expected = ["adapter_config.json", "adapter_model.safetensors"]
    with zipfile.ZipFile(output_zip) as archive:
        names = sorted(
            info.filename for info in archive.infolist() if not info.is_dir()
        )
    if names != expected:
        raise ValueError(
            f"Invalid adapter zip contents for {output_zip}: got {names}, "
            f"expected exactly {expected}"
        )


def log_free_disk(path: Path, label: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    log(
        f"free disk {label}: path={path} free={usage.free / 1024**3:.2f} GiB "
        f"total={usage.total / 1024**3:.2f} GiB"
    )


class AdapterCheckpointCallback(TrainerCallback):
    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir

    def _assert_checkpoint_dir_clean(self) -> None:
        tmp_dirs = sorted(self.checkpoint_dir.glob(".tmp_step_*"))
        if tmp_dirs:
            raise RuntimeError(
                "Temporary checkpoint adapter directories remain: "
                + ", ".join(str(path) for path in tmp_dirs)
            )

    def _write_manifest(self, step: int, output_zip: Path) -> None:
        manifest_path = self.checkpoint_dir / "checkpoint_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {"checkpoint_steps": list(BIT_V3_CHECKPOINT_STEPS), "saved": []}
        saved = [
            entry
            for entry in manifest.get("saved", [])
            if int(entry.get("step", -1)) != step
        ]
        saved.append(
            {
                "step": step,
                "path": str(output_zip),
                "contents": ["adapter_config.json", "adapter_model.safetensors"],
            }
        )
        manifest["saved"] = sorted(saved, key=lambda entry: int(entry["step"]))
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        step = int(getattr(state, "global_step", 0))
        if step not in BIT_V3_CHECKPOINT_STEPS:
            return control
        model = kwargs.get("model")
        if model is None:
            raise RuntimeError("Trainer did not provide model to checkpoint callback")
        output_zip = self.checkpoint_dir / f"step_{step:04d}_submission.zip"
        temp_dir = self.checkpoint_dir / f".tmp_step_{step:04d}_adapter"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        log_free_disk(self.checkpoint_dir, f"before checkpoint step {step}")
        model.save_pretrained(temp_dir, safe_serialization=True)
        save_adapter_zip(temp_dir, output_zip)
        validate_submission_zip(output_zip)
        shutil.rmtree(temp_dir)
        self._assert_checkpoint_dir_clean()
        self._write_manifest(step, output_zip)
        log_free_disk(self.checkpoint_dir, f"after checkpoint step {step}")
        log(f"Saved checkpoint adapter ZIP: {output_zip}")
        return control


def inspect_adapter_only(args: argparse.Namespace, adapter_dir: Path) -> int:
    original_adapter = inspect_adapter_structure(adapter_dir, label="original")
    report = build_diagnostics_report(
        mode="inspect_adapter_only",
        original_adapter=original_adapter,
        strict=args.strict_adapter_validation,
        compatibility_overrides=args.compatibility_override,
    )
    print_adapter_diagnostics(report)
    if args.diagnostics_json is not None:
        write_diagnostics_report(report, args.diagnostics_json)
    return 0


def load_base_and_adapter(args: argparse.Namespace, adapter_dir: Path) -> Any:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for loading the 30B base model")

    torch.cuda.reset_peak_memory_stats()
    before_load = cuda_allocated_gib()
    log(f"GPU name: {gpu_name()}")
    log(f"Allocated VRAM before model loading: {before_load:.2f} GiB")
    log(f"Base-model path: {args.base_model}")
    log(f"Adapter path: {adapter_dir}")

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    model = PeftModel.from_pretrained(
        base_model,
        adapter_dir,
        is_trainable=True,
    )
    model.config.use_cache = False
    after_load = cuda_allocated_gib()
    trainable, total, pct = trainable_parameter_summary(model)
    log(f"Trainable parameter count: {trainable:,}")
    log(f"Total parameter count: {total:,}")
    log(f"Percentage trainable: {pct:.6f}%")
    log(f"Allocated VRAM after model loading: {after_load:.2f} GiB")
    return model


def save_adapter_and_diagnose(
    *,
    mode: str,
    args: argparse.Namespace,
    model: Any,
    original_adapter: dict[str, Any],
    loaded_adapter: dict[str, Any],
    mounted_adapter: dict[str, Any] | None = None,
    normalization: dict[str, Any] | None = None,
    selection: dict[str, Any] | None = None,
    zip_source_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_free_disk(Path(args.output_zip).parent, f"before final save ({mode})")
    model.save_pretrained(output_dir, safe_serialization=True)
    packaged_dir = Path(zip_source_dir) if zip_source_dir is not None else output_dir
    save_adapter_zip(packaged_dir, Path(args.output_zip))
    validate_submission_zip(Path(args.output_zip))
    log_free_disk(Path(args.output_zip).parent, f"after final save ({mode})")
    saved_adapter = inspect_adapter_structure(output_dir, label="saved")
    report = build_diagnostics_report(
        mode=mode,
        original_adapter=original_adapter,
        saved_adapter=saved_adapter,
        loaded_adapter=loaded_adapter,
        mounted_adapter=mounted_adapter,
        normalization=normalization,
        strict=args.strict_adapter_validation,
        compatibility_overrides=args.compatibility_override,
        selection=selection,
    )
    validate_adapter_report(report)
    print_adapter_diagnostics(report)
    if args.diagnostics_json is not None:
        write_diagnostics_report(report, args.diagnostics_json)
    if args.strict_adapter_validation and report["compatibility"]["errors"]:
        raise RuntimeError("Strict adapter validation failed")
    log(f"Saved adapter directory: {output_dir}")
    log(f"Packaged adapter directory: {packaged_dir}")
    log(f"Saved adapter ZIP: {args.output_zip}")
    return report


def roundtrip_adapter(args: argparse.Namespace, adapter_dir: Path) -> int:
    normalized_dir, normalization = normalize_adapter_for_peft(
        adapter_dir,
        Path(args.output_dir).parent,
    )
    original_adapter = inspect_adapter_structure(normalized_dir, label="normalized")
    model = load_base_and_adapter(args, normalized_dir)
    loaded_adapter = inspect_loaded_adapter(model, original_adapter)
    save_adapter_and_diagnose(
        mode="roundtrip_only",
        args=args,
        model=model,
        original_adapter=original_adapter,
        loaded_adapter=loaded_adapter,
        mounted_adapter=normalization["mounted_adapter"],
        normalization=normalization,
        zip_source_dir=normalized_dir,
    )
    log("Round-trip validation completed with zero optimizer steps.")
    return 0


def train(
    args: argparse.Namespace,
    plan: PresetPlan,
    adapter_dir: Path,
    tokenized: Sequence[TokenizedExample],
) -> int:
    import torch
    from torch.utils.data import DataLoader, SequentialSampler
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Kaggle-local 30B LoRA training")

    normalized_dir, normalization = normalize_adapter_for_peft(
        adapter_dir,
        Path(args.output_dir).parent,
    )
    original_adapter = inspect_adapter_structure(normalized_dir, label="normalized")

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_base_and_adapter(args, normalized_dir)
    loaded_adapter = inspect_loaded_adapter(model, original_adapter)
    preflight_report = build_diagnostics_report(
        mode="pre_training_validation",
        original_adapter=original_adapter,
        loaded_adapter=loaded_adapter,
        mounted_adapter=normalization["mounted_adapter"],
        normalization=normalization,
        strict=args.strict_adapter_validation,
        compatibility_overrides=args.compatibility_override,
        selection=selection_to_diagnostics(plan),
    )
    validate_adapter_report(preflight_report)
    print_adapter_diagnostics(preflight_report)
    if args.diagnostics_json is not None:
        write_diagnostics_report(preflight_report, args.diagnostics_json)
    if args.strict_adapter_validation and preflight_report["compatibility"]["errors"]:
        raise RuntimeError("Strict adapter validation failed before training")

    if not tokenized:
        raise ValueError("No trainable tokenized examples selected after truncation")

    dataset = TokenDataset(tokenized)
    collator = CausalLmCollator(tokenizer.pad_token_id)

    class OrderedTrainer(Trainer):
        def get_train_dataloader(self) -> DataLoader:
            return DataLoader(
                self.train_dataset,
                batch_size=self.args.train_batch_size,
                sampler=SequentialSampler(self.train_dataset),
                collate_fn=self.data_collator,
                drop_last=self.args.dataloader_drop_last,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
            )

    training_args = TrainingArguments(
        output_dir=str(Path(args.output_dir).parent / "kaggle_lora_trainer_state"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
    )
    callbacks = []
    if plan.preset == BIT_V3_PRESET:
        callbacks.append(AdapterCheckpointCallback(Path(args.checkpoint_dir)))
    trainer = OrderedTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train()

    save_adapter_and_diagnose(
        mode="training",
        args=args,
        model=model,
        original_adapter=original_adapter,
        loaded_adapter=loaded_adapter,
        mounted_adapter=normalization["mounted_adapter"],
        normalization=normalization,
        selection=selection_to_diagnostics(plan),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Kaggle-local continuation training for a Nemotron PEFT LoRA adapter."
    )
    parser.add_argument(
        "--preset", choices=PRESETS, default="rule_induction_kaggle_smoke"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--roundtrip-only", action="store_true")
    parser.add_argument("--inspect-adapter-only", action="store_true")
    parser.add_argument("--strict-adapter-validation", action="store_true")
    parser.add_argument(
        "--compatibility-override",
        action="append",
        choices=COMPATIBILITY_OVERRIDES,
        default=[],
        help=(
            "Record an explicit compatibility note in diagnostics. Strict "
            "normalized round-trip validation still requires all missing and "
            "unexpected key lists to be empty."
        ),
    )
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL_PATH)
    parser.add_argument(
        "--adapter-zip",
        type=Path,
        default=None,
        help="Path to baseline_086.zip, or to an already extracted adapter directory.",
    )
    parser.add_argument("--corpus-index", type=Path, default=Path("corpus.jsonl"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_OUTPUT_ZIP)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--diagnostics-json", type=Path, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--replay-count", type=int, default=None)
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help=(
            "Limit the number of selected cryptarithm rows. The per-category "
            "split is balanced: 800 -> 400 deduce + 400 guess. Odd counts "
            "round deterministically with the extra row going to "
            "cryptarithm_deduce. Pass None (or omit) to use every available "
            "cryptarithm row in the packaged corpus."
        ),
    )
    parser.add_argument(
        "--allow-replay-oversampling",
        action="store_true",
        help=(
            "Allow --replay-count to exceed the number of unique replay rows "
            "in the packaged corpus. Without this flag, oversampling is "
            "refused outright to prevent silent gradient bias from duplicated "
            "replay rows. Use only when you have already considered the "
            "downstream effect on the optimizer state."
        ),
    )
    parser.add_argument(
        "--replay-length-policy",
        choices=REPLAY_LENGTH_POLICIES,
        default=None,
    )
    parser.add_argument(
        "--replay-quota-mode",
        choices=REPLAY_QUOTA_MODES,
        default=None,
    )
    parser.add_argument("--audit-replay-lengths", action="store_true")
    parser.add_argument("--seconds-per-step", type=float, default=None)
    parser.add_argument(
        "--selection-seed",
        type=int,
        default=SAFE_DEFAULT_SELECTION_SEED,
        help=(
            "Seed for deterministic target/replay sampling. Two runs with "
            "the same seed, the same --target-count, and the same packaged "
            "corpus are guaranteed to select the same rows."
        ),
    )
    return parser


def apply_preset_defaults(args: argparse.Namespace) -> None:
    if args.preset == "rule_induction_kaggle_pilot":
        args.max_seq_length = args.max_seq_length or 1024
        args.max_steps = args.max_steps or 160
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
        args.learning_rate = args.learning_rate or 5e-6
        args.replay_count = 512 if args.replay_count is None else args.replay_count
        args.replay_length_policy = args.replay_length_policy or "fit_only"
        args.replay_quota_mode = args.replay_quota_mode or "public_proportional"
    elif args.preset == "rule_induction_kaggle_v1":
        args.max_seq_length = args.max_seq_length or 1024
        args.max_steps = args.max_steps or 1
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
        args.learning_rate = args.learning_rate or 2e-5
        args.replay_length_policy = args.replay_length_policy or "fit_only"
        args.replay_quota_mode = args.replay_quota_mode or "available_proportional"
    elif args.preset == "bit_specialist_v1":
        args.max_seq_length = args.max_seq_length or 1024
        args.max_steps = args.max_steps or 80
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
        args.learning_rate = args.learning_rate or 5e-6
        args.replay_count = 256 if args.replay_count is None else args.replay_count
        args.replay_length_policy = args.replay_length_policy or "fit_only"
        args.replay_quota_mode = args.replay_quota_mode or "public_proportional"
    elif args.preset == BIT_V3_PRESET:
        args.max_seq_length = args.max_seq_length or 8192
        args.max_steps = args.max_steps or 60
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 8
        args.learning_rate = args.learning_rate or 5e-6
        args.target_count = (
            args.target_count if args.target_count is not None else BIT_V3_TARGET_COUNT
        )
        args.replay_count = (
            args.replay_count if args.replay_count is not None else BIT_V3_REPLAY_COUNT
        )
        args.replay_length_policy = args.replay_length_policy or "fit_only"
        args.replay_quota_mode = args.replay_quota_mode or "available_proportional"
        args.selection_seed = BIT_V3_SELECTION_SEED
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = DEFAULT_OUTPUT_DIR
        if args.output_zip == DEFAULT_OUTPUT_ZIP:
            args.output_zip = DEFAULT_OUTPUT_ZIP
    else:
        # Cryptarithm specialist preset — safe defaults for the first
        # patched SFT-only submission. The 800 / 640 / 40 / 5e-6 quartet
        # was chosen because:
        #   * 800 cryptarithm rows (400 deduce + 400 guess) is enough
        #     signal to specialise without overfitting the 30B;
        #   * 640 replay rows (the full packaged pool) is enough
        #     non-target signal to prevent drift;
        #   * the resulting ~55/45 target/replay ratio is gentler than
        #     the original 71/29;
        #   * 40 steps at 5e-6 is the conservative learning rate that
        #     matches the RL trainer's settings.
        if args.preset == "cryptarithm_specialist_v1":
            args.max_seq_length = args.max_seq_length or 8192
            args.max_steps = args.max_steps or SAFE_DEFAULT_MAX_STEPS
            args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
            args.learning_rate = args.learning_rate or SAFE_DEFAULT_LEARNING_RATE
            args.target_count = (
                args.target_count
                if args.target_count is not None
                else SAFE_DEFAULT_TARGET_COUNT
            )
            args.replay_count = (
                args.replay_count
                if args.replay_count is not None
                else SAFE_DEFAULT_REPLAY_COUNT
            )
            args.replay_length_policy = args.replay_length_policy or "fit_only"
            args.replay_quota_mode = args.replay_quota_mode or "public_proportional"
        else:
            args.max_seq_length = args.max_seq_length or 1024
            args.max_steps = args.max_steps or 1
            args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
            args.learning_rate = args.learning_rate or 2e-5
            args.replay_length_policy = args.replay_length_policy or "allow_truncation"
            args.replay_quota_mode = args.replay_quota_mode or "available_proportional"

    if args.roundtrip_only and args.diagnostics_json is None:
        args.diagnostics_json = DEFAULT_DIAGNOSTICS_JSON


def validate_args(args: argparse.Namespace) -> None:
    if args.roundtrip_only and args.inspect_adapter_only:
        raise ValueError(
            "--roundtrip-only and --inspect-adapter-only are mutually exclusive"
        )
    if args.max_seq_length < 2:
        raise ValueError("--max-seq-length must be at least 2")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be at least 1")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("--gradient-accumulation-steps must be at least 1")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.seconds_per_step is not None and args.seconds_per_step <= 0:
        raise ValueError("--seconds-per-step must be positive")
    if getattr(args, "target_count", None) is not None and args.target_count < 0:
        raise ValueError("--target-count must be non-negative")
    if args.replay_count is not None and args.replay_count < 0:
        raise ValueError("--replay-count must be non-negative")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    apply_preset_defaults(args)
    validate_args(args)
    args.base_model = args.base_model.expanduser()
    args.corpus_index = args.corpus_index.expanduser()
    args.corpus_dir = args.corpus_dir.expanduser()
    args.output_dir = args.output_dir.expanduser()
    args.output_zip = args.output_zip.expanduser()
    args.checkpoint_dir = args.checkpoint_dir.expanduser()
    if args.diagnostics_json is not None:
        args.diagnostics_json = args.diagnostics_json.expanduser()
    if args.adapter_zip is not None:
        args.adapter_zip = args.adapter_zip.expanduser()

    if args.inspect_adapter_only:
        if args.adapter_zip is None:
            raise ValueError("--adapter-zip is required for --inspect-adapter-only")
        extract_root = (
            args.diagnostics_json.parent
            if args.diagnostics_json is not None
            else Path(tempfile.gettempdir())
        )
        extract_root.mkdir(parents=True, exist_ok=True)
        with resolved_adapter_dir(args.adapter_zip, extract_root) as adapter_dir:
            if adapter_dir is None:
                raise ValueError("--adapter-zip is required for --inspect-adapter-only")
            return inspect_adapter_only(args, adapter_dir)

    if args.roundtrip_only:
        if args.adapter_zip is None:
            raise ValueError("--adapter-zip is required for --roundtrip-only")
        require_path(args.base_model, kind="dir")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with resolved_adapter_dir(
            args.adapter_zip, args.output_dir.parent
        ) as adapter_dir:
            if adapter_dir is None:
                raise ValueError("--adapter-zip is required for --roundtrip-only")
            try:
                return roundtrip_adapter(args, adapter_dir)
            except RuntimeError as exc:
                message = str(exc).lower()
                if "out of memory" in message or "cuda error: out of memory" in message:
                    log(f"CUDA OOM while loading/saving adapter: {exc}")
                    log(f"Peak VRAM: {cuda_peak_gib():.2f} GiB")
                    log(
                        "Retry with a smaller --max-seq-length before attempting a full run."
                    )
                    return 1
                raise

    require_path(args.corpus_index, kind="file")
    require_path(args.corpus_dir, kind="dir")
    if args.dry_run:
        require_path(args.base_model, kind="dir")
    elif args.adapter_zip is None:
        raise ValueError("--adapter-zip is required unless --dry-run is set")
    else:
        require_path(args.base_model, kind="dir")

    examples = load_corpus_index(args.corpus_index)
    if args.audit_replay_lengths:
        print_replay_length_audit(examples)
    plan = select_preset(
        examples,
        preset=args.preset,
        replay_count=args.replay_count,
        seed=args.selection_seed,
        corpus_dir=args.corpus_dir,
        max_seq_length=args.max_seq_length,
        replay_length_policy=args.replay_length_policy,
        replay_quota_mode=args.replay_quota_mode,
        target_count=getattr(args, "target_count", None),
        allow_replay_oversampling=getattr(args, "allow_replay_oversampling", False),
    )
    extract_root = args.output_dir.parent
    if args.dry_run:
        extract_root = Path(tempfile.gettempdir())
    else:
        extract_root.mkdir(parents=True, exist_ok=True)

    with resolved_adapter_dir(args.adapter_zip, extract_root) as adapter_dir:
        print_plan(
            base_model_path=args.base_model,
            adapter_path=adapter_dir,
            corpus_index=args.corpus_index,
            corpus_dir=args.corpus_dir,
            plan=plan,
            args=args,
        )
        print_selection_plan(plan)
        tokenized, truncation = tokenize_examples(
            plan.examples,
            corpus_dir=args.corpus_dir,
            max_seq_length=args.max_seq_length,
        )
        print_truncation_report(truncation)
        log(f"Trainable tokenized examples: {len(tokenized)}")
        validate_bit_v3_gate(plan=plan, truncation=truncation)

        if args.dry_run:
            # In dry-run we don't load the model, so the adapter
            # diagnostics JSON is never written. The user still wants
            # the selection diagnostics (target/replay ratio, available
            # vs. selected, oversample count, duplicates) recorded so
            # they can inspect the selection without re-running. We
            # write a minimal report containing the selection block.
            if args.diagnostics_json is not None:
                dry_run_report = {
                    "mode": "dry_run",
                    "selection": selection_to_diagnostics(plan),
                    "compatibility": {
                        "strict": args.strict_adapter_validation,
                        "overrides": list(args.compatibility_override),
                        "errors": [],
                        "notes": [
                            "Dry-run report: only selection diagnostics are "
                            "populated. The full adapter diagnostics are "
                            "written only after training."
                        ],
                    },
                }
                write_diagnostics_report(dry_run_report, args.diagnostics_json)
            log("DRY RUN: validated paths and corpus selection; model was not loaded.")
            return 0
        if adapter_dir is None:
            raise ValueError("--adapter-zip is required for training")

        try:
            return train(args, plan, adapter_dir, tokenized)
        except RuntimeError as exc:
            message = str(exc).lower()
            if "out of memory" in message or "cuda error: out of memory" in message:
                log(f"CUDA OOM while loading/training model: {exc}")
                log(f"Peak VRAM: {cuda_peak_gib():.2f} GiB")
                log(
                    "Retry with a smaller --max-seq-length before attempting a full run."
                )
                return 1
            raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Interrupted; exiting cleanly.")
        raise SystemExit(130)
