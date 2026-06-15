#!/usr/bin/env python3
"""Kaggle-local PEFT LoRA continuation training for replay-heavy cryptarithm SFT.

One-step smoke run:

    python3 scripts/kaggle_train_lora.py \
      --preset cryptarithm_replay_30_70_v1 \
      --adapter-zip /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip \
      --max-steps 1

Dry run without loading the 30B model:

    python3 scripts/kaggle_train_lora.py \
      --preset cryptarithm_replay_30_70_v1 \
      --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import stat
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

# Module-scope import: the AdapterCheckpointCallback class below
# subclasses TrainerCallback, so the symbol must be available at class
# definition time. The earlier transformers imports in this file are
# local to the train() function, so they are not in scope here.
from transformers.trainer_callback import TrainerCallback

DEFAULT_BASE_MODEL_PATH = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/crypt30_replay70_adapter")
DEFAULT_OUTPUT_ZIP = Path("/kaggle/working/submission.zip")
DEFAULT_DIAGNOSTICS_JSON = Path("/kaggle/working/baseline_roundtrip_diagnostics.json")
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
PRESETS = (
    "rule_induction_kaggle_smoke",
    "rule_induction_kaggle_pilot",
    "rule_induction_kaggle_v1",
    "bit_specialist_v1",
    "diverse_reasoning_sft_v1",
    "cryptarithm_replay_30_70_v1",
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
DIVERSE_TARGET_CATEGORIES = (
    "bit_manipulation",
    "cryptarithm_guess",
    "cryptarithm_deduce",
)
CRYPTARITHM_TARGET_CATEGORIES = ("cryptarithm_deduce", "cryptarithm_guess")
CRYPTARITHM_REPLAY_STEPS = (10, 20, 30, 40, 50, 60)
# Held-out canary evaluation (read-only diagnostic; off by default).
DEFAULT_CANARY_JSONL = (
    Path(__file__).resolve().parent.parent / "canary" / "heldout_canary_v1.jsonl"
)
DEFAULT_CANARY_STEPS = "0,5,10,20,40"
DEFAULT_CANARY_MAX_NEW_TOKENS = 512
DEFAULT_CANARY_RESULTS_JSON = Path("/kaggle/working/diverse_sft_v1_canary_results.json")
# Adapter-only checkpoint sweep (opt-in, off by default).
CHECKPOINT_MANIFEST_FILENAME = "checkpoint_manifest.json"
CHECKPOINT_ZIP_NAME_FORMAT = "step_{step:04d}_submission.zip"
# Safety threshold for free disk space before a checkpoint save. Kaggle
# /kaggle/working is ~20 GiB; four 2-3 GiB checkpoint zips need at
# least 12 GiB after one save. We require 5 GiB headroom before
# starting a save so the temporary unzipped adapter dir (≈ adapter
# size, comparable to a final zip) can be staged.
MIN_FREE_BYTES_BEFORE_CHECKPOINT_SAVE = 5 * 1024**3
# Matches reasoning.py extract_answer / metric_reference.extract_final_answer.
BOXED_ANSWER_PATTERN = r"\\boxed\{([^}]*)(?:\}|$)"
# Must match corpus.py / build_corpus_from_safe_mix.py PROMPT_SUFFIX so canary
# prompts are formatted exactly like the packaged training prompts.
CANARY_PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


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

    @property
    def rule_rows(self) -> int:
        return len(self.rule_examples)

    @property
    def replay_rows(self) -> int:
        return len(self.replay_examples)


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


def stratified_order(
    examples: Sequence[CorpusExample],
    *,
    seed: int,
    category_order: Sequence[str],
) -> list[CorpusExample]:
    """Deterministically interleave categories to keep early prefixes balanced."""
    rng = random.Random(seed)
    by_category: dict[str, list[CorpusExample]] = {
        category: [] for category in category_order
    }
    for example in examples:
        by_category.setdefault(example.category, []).append(example)
    for rows in by_category.values():
        rows.sort(key=lambda example: example.problem_id)
        rng.shuffle(rows)

    total = sum(len(rows) for rows in by_category.values())
    target_counts = {category: len(rows) for category, rows in by_category.items()}
    used = {category: 0 for category in by_category}
    output: list[CorpusExample] = []
    while len(output) < total:
        position = len(output) + 1
        available = [
            category
            for category, rows in by_category.items()
            if used[category] < len(rows)
        ]
        category = max(
            available,
            key=lambda cat: (
                target_counts[cat] * position / total - used[cat],
                -category_order.index(cat) if cat in category_order else -999,
            ),
        )
        output.append(by_category[category][used[category]])
        used[category] += 1
    return output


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
) -> PresetPlan:
    rng = random.Random(seed)
    rule_examples = [
        example for example in examples if example.category == "rule_induction"
    ]
    if not rule_examples and preset not in (
        "bit_specialist_v1",
        "diverse_reasoning_sft_v1",
        "cryptarithm_replay_30_70_v1",
    ):
        raise ValueError("No included rule_induction rows found in corpus")

    if preset == "cryptarithm_replay_30_70_v1":
        cryptarithm_rows = [
            example
            for example in examples
            if example.category in CRYPTARITHM_TARGET_CATEGORIES
        ]
        replay_rows = [
            example for example in examples if example.category in REPLAY_CATEGORIES
        ]
        if len(cryptarithm_rows) != 480 or len(replay_rows) != 1120:
            raise ValueError(
                "cryptarithm_replay_30_70_v1 expects exactly "
                f"480 cryptarithm rows and 1120 replay rows, got "
                f"{len(cryptarithm_rows)} and {len(replay_rows)}"
            )
        counts = category_stats(cryptarithm_rows)
        if counts.get("cryptarithm_deduce", {}).get("rows", 0) != 320:
            raise ValueError("expected 320 cryptarithm_deduce rows")
        if counts.get("cryptarithm_guess", {}).get("rows", 0) != 160:
            raise ValueError("expected 160 cryptarithm_guess rows")
        selected = stratified_order(
            [*cryptarithm_rows, *replay_rows],
            seed=seed,
            category_order=(
                "cryptarithm_deduce",
                "cryptarithm_guess",
                *REPLAY_CATEGORIES,
            ),
        )
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=cryptarithm_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            specialist_label="cryptarithm",
            replay_candidate_count=len(replay_rows),
            replay_quotas={
                category: sum(
                    1 for example in replay_rows if example.category == category
                )
                for category in REPLAY_CATEGORIES
            },
            replay_quota_mode=replay_quota_mode,
        )

    if preset == "diverse_reasoning_sft_v1":
        target_rows = [
            example
            for example in examples
            if example.category in DIVERSE_TARGET_CATEGORIES
        ]
        replay_rows = [
            example
            for example in examples
            if example.category not in DIVERSE_TARGET_CATEGORIES
        ]
        if not target_rows:
            raise ValueError("No included diverse target-category rows found in corpus")
        selected = target_rows + replay_rows
        rng.shuffle(selected)
        return PresetPlan(
            preset=preset,
            examples=selected,
            rule_examples=target_rows,
            replay_examples=replay_rows,
            replay_length_policy=replay_length_policy,
            specialist_label="diverse target",
            replay_candidate_count=len(replay_rows),
            replay_quota_mode=replay_quota_mode,
        )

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

        if len(tokens) < 2:
            continue
        # No manual pre-shift: the model's ForCausalLMLoss handles the
        # internal shift (pad+labels[..., 1:]). input_ids and labels have
        # the same length; the model's shift drops labels[0] and pads
        # -100 at the end, so effective supervision lives at indices
        # 1..N-1 of the original mask.
        labels = [
            token if train else -100 for token, train in zip(tokens, mask, strict=True)
        ]
        # Skip rows with no effective supervision after the model's shift
        # (i.e. mask[1:] has no 1s).
        if not any(mask[1:]):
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


def prefix_composition_rows(
    examples: Sequence[CorpusExample],
    *,
    rows_per_step: int,
    steps: Sequence[int],
) -> list[tuple[int, int, dict[str, int]]]:
    rows: list[tuple[int, int, dict[str, int]]] = []
    for step in steps:
        prefix_rows = min(len(examples), step * rows_per_step)
        counts = {
            category: count
            for category, count in sorted(
                Counter(example.category for example in examples[:prefix_rows]).items()
            )
        }
        rows.append((step, prefix_rows, counts))
    return rows


def cryptarithm_count(counts: dict[str, int]) -> int:
    return sum(counts.get(category, 0) for category in CRYPTARITHM_TARGET_CATEGORIES)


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
    total_tokens = 0
    total_supervised_tokens = 0
    for category, stats in sorted(category_stats(plan.examples).items()):
        total_tokens += stats["tokens"]
        total_supervised_tokens += stats["unmasked_tokens"]
        log(
            f"  {category}: {stats['rows']} rows, {stats['tokens']} tokens, "
            f"{stats['unmasked_tokens']} supervised_tokens"
        )
    log(f"Selected token count: {total_tokens}")
    log(f"Selected supervised-token count: {total_supervised_tokens}")
    if plan.preset == "cryptarithm_replay_30_70_v1":
        rows_per_step = args.gradient_accumulation_steps
        log("Checkpoint prefix composition:")
        for step, prefix_rows, counts in prefix_composition_rows(
            plan.examples,
            rows_per_step=rows_per_step,
            steps=CRYPTARITHM_REPLAY_STEPS,
        ):
            crypt_rows = cryptarithm_count(counts)
            replay_rows = prefix_rows - crypt_rows
            category_text = ", ".join(
                f"{category}={counts.get(category, 0)}"
                for category in (
                    "cryptarithm_deduce",
                    "cryptarithm_guess",
                    *REPLAY_CATEGORIES,
                )
            )
            log(
                f"  step {step}: rows={prefix_rows}, "
                f"cryptarithm={crypt_rows}, replay={replay_rows}, {category_text}"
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


def save_adapter_zip(adapter_dir: Path, output_zip: Path) -> None:
    required = ("adapter_config.json", "adapter_model.safetensors")
    missing = [name for name in required if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Saved adapter is missing required files for evaluator ZIP: {missing}"
        )
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in required:
            archive.write(adapter_dir / name, arcname=name)


def parse_save_adapter_steps(spec: str) -> tuple[int, ...]:
    """Parse the comma-separated ``--save-adapter-steps`` value.

    Empty string disables the feature. Non-empty values are sorted and
    deduplicated, with each step required to be a positive integer.
    Returns an empty tuple when the feature is disabled.
    """
    spec = spec.strip()
    if not spec:
        return ()
    steps: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            raise ValueError(f"--save-adapter-steps: empty token in {spec!r}")
        try:
            step = int(token)
        except ValueError as exc:
            raise ValueError(
                f"--save-adapter-steps: non-integer token {token!r} in {spec!r}"
            ) from exc
        if step < 1:
            raise ValueError(
                f"--save-adapter-steps: step must be positive (got {step} in {spec!r})"
            )
        if step not in steps:
            steps.append(step)
    return tuple(sorted(steps))


def _free_bytes(path: Path) -> int:
    """Return free disk bytes on the filesystem that hosts ``path``."""
    return shutil.disk_usage(str(path)).free


def _checkpoint_zip_path(checkpoint_dir: Path, step: int) -> Path:
    return checkpoint_dir / CHECKPOINT_ZIP_NAME_FORMAT.format(step=step)


def copy_checkpoint_zip_to_output(checkpoint_zip: Path, output_zip: Path) -> str:
    """Copy a saved checkpoint zip to the trainer's final output path and
    verify the SHA256 of the destination matches the source.

    This is the byte-identical handoff used when ``--save-adapter-steps``
    includes ``--max-steps``: the step-N checkpoint zip is the final
    submission zip, so the trainer reuses the bytes rather than
    re-saving the model.
    """
    if not checkpoint_zip.is_file():
        raise FileNotFoundError(f"final checkpoint zip missing: {checkpoint_zip}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_zip, output_zip)
    source_sha = sha256_file(checkpoint_zip)
    output_sha = sha256_file(output_zip)
    if source_sha != output_sha:
        raise RuntimeError(
            "final zip SHA256 mismatch after copy: "
            f"source={source_sha} output={output_sha}"
        )
    return output_sha


class AdapterCheckpointCallback(TrainerCallback):
    """Save the live PEFT adapter to a per-step submission zip at
    requested optimizer steps.

    Fires from a HuggingFace ``TrainerCallback.on_step_end`` hook — i.e.
    AFTER the optimizer has applied the weight update and AFTER
    ``state.global_step`` has been incremented. The saved adapter
    therefore reflects the requested number of completed optimizer
    steps. The temporary unzipped adapter directory is staged under
    the checkpoint dir, packaged into a submission-ready zip, validated,
    and removed.

    Disabled when ``save_steps`` is empty: the callback is a no-op for
    every step.
    """

    def __init__(
        self,
        *,
        save_steps: tuple[int, ...],
        checkpoint_dir: Path,
        rows_per_step: int,
        total_rows: int,
        max_steps: int,
        output_zip: Path,
        min_free_bytes: int = MIN_FREE_BYTES_BEFORE_CHECKPOINT_SAVE,
    ) -> None:
        self.save_steps = save_steps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.rows_per_step = max(int(rows_per_step), 1)
        self.total_rows = max(int(total_rows), 1)
        self.max_steps = int(max_steps)
        self.output_zip = Path(output_zip)
        self.min_free_bytes = int(min_free_bytes)
        self._saved_steps: set[int] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.save_steps)

    def checkpoint_zip_path(self, step: int) -> Path:
        return _checkpoint_zip_path(self.checkpoint_dir, step)

    def on_step_end(
        self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any
    ) -> None:
        if not self.save_steps:
            return
        step = int(state.global_step)
        if step not in self.save_steps or step in self._saved_steps:
            return
        if model is None:
            raise RuntimeError(
                "AdapterCheckpointCallback.on_step_end received model=None"
            )
        self._save_checkpoint(model, step)

    def _save_checkpoint(self, model: Any, step: int) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        free_before = _free_bytes(self.checkpoint_dir)
        if free_before < self.min_free_bytes:
            raise RuntimeError(
                f"Insufficient disk space for checkpoint save at step {step}: "
                f"free={free_before:,} bytes < required={self.min_free_bytes:,} bytes"
            )
        log(f"[sft-checkpoint] pre-save step={step} free_bytes={free_before:,}")

        checkpoint_zip = self.checkpoint_zip_path(step)
        # tempfile.TemporaryDirectory cleans itself up on context exit.
        with tempfile.TemporaryDirectory(
            dir=self.checkpoint_dir, prefix=f".tmp_step_{step:04d}_"
        ) as tmp:
            tmp_path = Path(tmp)
            model.save_pretrained(tmp_path, safe_serialization=True)
            save_adapter_zip(tmp_path, checkpoint_zip)
            zip_bytes = checkpoint_zip.stat().st_size
            zip_sha = sha256_file(checkpoint_zip)
            with zipfile.ZipFile(checkpoint_zip) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError(
                        f"checkpoint zip CRC failure at step {step}: {checkpoint_zip}"
                    )
                members = sorted(archive.namelist())
            expected = sorted(["adapter_config.json", "adapter_model.safetensors"])
            if members != expected:
                raise RuntimeError(
                    f"checkpoint zip members at step {step} are {members}, "
                    f"expected {expected}"
                )
            rows_consumed = step * self.rows_per_step
            coverage = rows_consumed / self.total_rows
            entry = {
                "step": step,
                "rows_consumed": rows_consumed,
                "dataset_coverage_fraction": coverage,
                "zip_path": str(checkpoint_zip),
                "zip_bytes": zip_bytes,
                "zip_sha256": zip_sha,
                "zip_member_names": members,
            }
            self._append_manifest_entry(entry)
        # TemporaryDirectory has now been removed; verify.
        leftovers = sorted(self.checkpoint_dir.glob(f".tmp_step_{step:04d}_*"))
        if leftovers:
            raise RuntimeError(
                f"temporary adapter dir not removed after save at step {step}: "
                f"{leftovers}"
            )

        free_after = _free_bytes(self.checkpoint_dir)
        log(f"[sft-checkpoint] post-save step={step} free_bytes={free_after:,}")
        log(
            f"[sft-checkpoint] step={step} rows={rows_consumed} "
            f"coverage={coverage:.4f} zip={checkpoint_zip} "
            f"sha256={zip_sha} bytes={zip_bytes:,} free_bytes={free_after:,}"
        )
        print(
            f"[sft-checkpoint] step={step} rows={rows_consumed} "
            f"coverage={coverage:.4f} zip={checkpoint_zip} "
            f"sha256={zip_sha}",
            flush=True,
        )
        self._saved_steps.add(step)

    def _append_manifest_entry(self, entry: dict[str, Any]) -> None:
        manifest_path = self.checkpoint_dir / CHECKPOINT_MANIFEST_FILENAME
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
        else:
            manifest = {"checkpoints": []}
        manifest.setdefault("checkpoints", []).append(entry)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def extract_final_answer(text: str) -> str:
    """Extract the answer from \\boxed{...}, matching reasoning.py extract_answer."""
    matches = re.findall(BOXED_ANSWER_PATTERN, text)
    if matches:
        non_empty = [m.strip() for m in matches if m.strip()]
        if non_empty:
            return non_empty[-1]
        return matches[-1].strip()
    return ""


def compare_answer(stored_answer: str, predicted: str) -> bool:
    """Verify a predicted answer, matching reasoning.py compare_answer.

    Binary strings compare strictly; numbers compare with rel_tol=1e-2;
    everything else compares case-insensitively as strings.
    """
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    if re.fullmatch(r"[01]+", stored_answer):
        return predicted.lower() == stored_answer.lower()
    try:
        stored_num = float(stored_answer)
        predicted_num = float(predicted)
        return math.isclose(stored_num, predicted_num, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored_answer.lower()


@dataclass(frozen=True)
class CanaryExample:
    id: str
    category: str
    prompt: str
    answer: str


def load_canary_examples(path: Path) -> list[CanaryExample]:
    rows = load_jsonl(path)
    examples: list[CanaryExample] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for row in rows:
        missing = [
            key for key in ("id", "category", "prompt", "answer") if not row.get(key)
        ]
        if missing:
            raise ValueError(f"Canary row is missing {missing}: {row}")
        example = CanaryExample(
            id=str(row["id"]),
            category=str(row["category"]),
            prompt=str(row["prompt"]),
            answer=str(row["answer"]),
        )
        if example.id in seen_ids:
            raise ValueError(f"Duplicate canary id: {example.id}")
        if example.prompt in seen_prompts:
            raise ValueError(f"Duplicate canary prompt for id: {example.id}")
        seen_ids.add(example.id)
        seen_prompts.add(example.prompt)
        examples.append(example)
    if not examples:
        raise ValueError(f"No canary rows found in {path}")
    return examples


def parse_canary_steps(spec: str) -> tuple[int, ...]:
    try:
        steps = sorted({int(part.strip()) for part in spec.split(",") if part.strip()})
    except ValueError as exc:
        raise ValueError(f"Invalid --canary-steps value: {spec!r}") from exc
    if not steps:
        raise ValueError("--canary-steps must list at least one step")
    if steps[0] < 0:
        raise ValueError("--canary-steps must be non-negative")
    return tuple(steps)


def generate_canary_text(
    model: Any, tokenizer: Any, prompt: str, *, max_new_tokens: int
) -> str:
    """Greedy, read-only generation with the already-loaded model."""
    import torch

    messages = [{"role": "user", "content": prompt + CANARY_PROMPT_SUFFIX}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
        return_tensors="pt",
    )
    # apply_chat_template may return a bare tensor or a BatchEncoding / mapping
    # ({"input_ids": ..., "attention_mask": ...}) depending on the tokenizer.
    if hasattr(encoded, "keys"):
        input_ids = encoded["input_ids"]
        attention_mask = encoded.get("attention_mask")
    else:
        input_ids = encoded
        attention_mask = None
    input_ids = input_ids.to(model.device)
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=(
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id
            ),
        )
    generated = output[0, input_ids.shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True)
    del output, generated, input_ids, attention_mask
    return text


def _release_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class CanaryEvaluator:
    """Read-only held-out accuracy probe; never touches optimizer state."""

    def __init__(
        self,
        *,
        examples: Sequence[CanaryExample],
        steps: Sequence[int],
        max_new_tokens: int,
        results_path: Path | None,
        fail_fast: bool = False,
        generate_fn: Any = generate_canary_text,
    ) -> None:
        self.examples = list(examples)
        self.steps = tuple(steps)
        self.max_new_tokens = max_new_tokens
        self.results_path = results_path
        self.fail_fast = fail_fast
        self.generate_fn = generate_fn
        self.results: list[dict[str, Any]] = []
        self.evaluated_steps: set[int] = set()
        self.baseline_step: int | None = None
        self.baseline_accuracy: float | None = None

    def pending(self, step: int) -> bool:
        return step in self.steps and step not in self.evaluated_steps

    def evaluate(self, model: Any, tokenizer: Any, step: int) -> dict[str, Any] | None:
        if not self.pending(step):
            return None
        self.evaluated_steps.add(step)
        was_training = bool(getattr(model, "training", False))
        if hasattr(model, "eval"):
            model.eval()
        started = time.perf_counter()
        per_example: list[dict[str, Any]] = []
        try:
            for example in self.examples:
                generated_text = self.generate_fn(
                    model,
                    tokenizer,
                    example.prompt,
                    max_new_tokens=self.max_new_tokens,
                )
                extracted = extract_final_answer(generated_text)
                format_ok = bool(extracted)
                correct = format_ok and compare_answer(example.answer, extracted)
                per_example.append(
                    {
                        "id": example.id,
                        "category": example.category,
                        "prompt": example.prompt,
                        "expected_answer": example.answer,
                        "generated_text": generated_text,
                        "extracted_answer": extracted,
                        "correct": correct,
                        "format_ok": format_ok,
                    }
                )
        finally:
            if was_training and hasattr(model, "train"):
                model.train()
        _release_cuda_cache()
        runtime_seconds = time.perf_counter() - started

        per_category: dict[str, dict[str, Any]] = {}
        for row in per_example:
            entry = per_category.setdefault(row["category"], {"correct": 0, "total": 0})
            entry["total"] += 1
            entry["correct"] += int(row["correct"])
        for entry in per_category.values():
            entry["accuracy"] = entry["correct"] / entry["total"]
        overall_correct = sum(int(row["correct"]) for row in per_example)
        overall_total = len(per_example)
        result = {
            "step": step,
            "overall_correct": overall_correct,
            "overall_total": overall_total,
            "overall_accuracy": overall_correct / overall_total,
            "format_failure_count": sum(
                1 for row in per_example if not row["format_ok"]
            ),
            "runtime_seconds": runtime_seconds,
            "per_category": dict(sorted(per_category.items())),
            "per_example": per_example,
        }
        self.results.append(result)
        self.write_results()
        self.print_result(result)
        self.check_drop(result)
        if self.baseline_accuracy is None:
            self.baseline_step = step
            self.baseline_accuracy = result["overall_accuracy"]
        return result

    def print_result(self, result: dict[str, Any]) -> None:
        step = result["step"]
        print(
            f"[canary] step={step} "
            f"overall={result['overall_correct']}/{result['overall_total']} "
            f"accuracy={result['overall_accuracy']:.4f} "
            f"format_failures={result['format_failure_count']} "
            f"runtime_s={result['runtime_seconds']:.1f}",
            flush=True,
        )
        categories = " ".join(
            f"{category}={entry['correct']}/{entry['total']}"
            for category, entry in result["per_category"].items()
        )
        print(f"[canary] step={step} {categories}", flush=True)

    def check_drop(self, result: dict[str, Any]) -> str | None:
        """Warn on catastrophic accuracy collapse relative to the baseline.

        Catastrophic means accuracy < 0.5 * baseline or <= baseline - 0.35.
        Observational by default; aborts only when fail_fast is enabled.
        """
        baseline = self.baseline_accuracy
        if baseline is None or result["step"] == self.baseline_step:
            return None
        accuracy = result["overall_accuracy"]
        if accuracy < 0.5 * baseline or accuracy <= baseline - 0.35:
            warning = (
                f"accuracy dropped from {baseline:.2f} at step "
                f"{self.baseline_step} to {accuracy:.2f} at step {result['step']}"
            )
            print(f"[canary-warning] {warning}", flush=True)
            if self.fail_fast:
                raise RuntimeError(f"canary fail-fast: {warning}")
            return warning
        return None

    def write_results(self) -> None:
        if self.results_path is None:
            return
        payload = {
            "canary_steps": list(self.steps),
            "canary_max_new_tokens": self.max_new_tokens,
            "canary_example_count": len(self.examples),
            "results": self.results,
        }
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        self.results_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )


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
) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    save_adapter_zip(output_dir, Path(args.output_zip))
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
    )
    validate_adapter_report(report)
    print_adapter_diagnostics(report)
    if args.diagnostics_json is not None:
        write_diagnostics_report(report, args.diagnostics_json)
    if args.strict_adapter_validation and report["compatibility"]["errors"]:
        raise RuntimeError("Strict adapter validation failed")
    log(f"Saved adapter directory: {output_dir}")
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
    from transformers import (
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Kaggle-local 30B LoRA training")

    class StepLogCallback(TrainerCallback):
        """Logging-only: one compact line per optimizer step."""

        def __init__(self) -> None:
            self._step_started: float | None = None

        def on_train_begin(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        def on_step_begin(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            self._step_started = time.perf_counter()

        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, float] | None = None,
            **kwargs: Any,
        ) -> None:
            if not logs or "loss" not in logs:
                return
            step_seconds = (
                time.perf_counter() - self._step_started
                if self._step_started is not None
                else float("nan")
            )
            grad_norm = logs.get("grad_norm")
            grad_norm_text = "na" if grad_norm is None else f"{grad_norm:.4f}"
            print(
                f"[sft-step] step={state.global_step} "
                f"loss={logs['loss']:.4f} "
                f"lr={logs.get('learning_rate', float('nan')):.3e} "
                f"grad_norm={grad_norm_text} "
                f"step_s={step_seconds:.2f} "
                f"peak_gpu_gb={cuda_peak_gib():.2f}",
                flush=True,
            )

    class CanaryEvalCallback(TrainerCallback):
        """Read-only held-out eval at configured optimizer steps."""

        def __init__(self, evaluator: CanaryEvaluator, tokenizer: Any) -> None:
            self.evaluator = evaluator
            self.tokenizer = tokenizer

        def on_train_begin(
            self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any
        ) -> None:
            # Step 0: after model load, before any optimizer update.
            self.evaluator.evaluate(model, self.tokenizer, step=0)

        def on_step_end(
            self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any
        ) -> None:
            self.evaluator.evaluate(model, self.tokenizer, step=state.global_step)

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
    callbacks: list[Any] = [StepLogCallback()]
    save_steps = parse_save_adapter_steps(args.save_adapter_steps)
    checkpoint_callback: AdapterCheckpointCallback | None = None
    if save_steps:
        checkpoint_callback = AdapterCheckpointCallback(
            save_steps=save_steps,
            checkpoint_dir=args.adapter_checkpoint_dir,
            rows_per_step=args.gradient_accumulation_steps,
            total_rows=len(tokenized),
            max_steps=args.max_steps,
            output_zip=args.output_zip,
        )
        callbacks.append(checkpoint_callback)
        log(
            f"Adapter checkpoint saving enabled: steps={list(save_steps)} "
            f"dir={args.adapter_checkpoint_dir} rows_per_step="
            f"{args.gradient_accumulation_steps} total_rows={len(tokenized)}"
        )
    if args.run_canary_eval:
        canary_examples = load_canary_examples(args.canary_jsonl)
        canary_steps = parse_canary_steps(args.canary_steps)
        evaluator = CanaryEvaluator(
            examples=canary_examples,
            steps=canary_steps,
            max_new_tokens=args.canary_max_new_tokens,
            results_path=args.canary_results_json,
            fail_fast=args.canary_fail_fast,
        )
        callbacks.append(CanaryEvalCallback(evaluator, tokenizer))
        log(
            f"Canary eval enabled: {len(canary_examples)} examples at steps "
            f"{list(canary_steps)} (max_new_tokens={args.canary_max_new_tokens}, "
            f"fail_fast={args.canary_fail_fast})"
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train()

    if checkpoint_callback is not None and args.max_steps in save_steps:
        # The final step's checkpoint zip IS the final submission. Copy
        # the bytes rather than re-saving the model so the two artifacts
        # are guaranteed to be byte-identical.
        final_zip = checkpoint_callback.checkpoint_zip_path(args.max_steps)
        final_sha = copy_checkpoint_zip_to_output(final_zip, Path(args.output_zip))
        log(
            f"Final submission zip: {args.output_zip} (copied from "
            f"{final_zip}, sha256={final_sha})"
        )
    else:
        save_adapter_and_diagnose(
            mode="training",
            args=args,
            model=model,
            original_adapter=original_adapter,
            loaded_adapter=loaded_adapter,
            mounted_adapter=normalization["mounted_adapter"],
            normalization=normalization,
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
    parser.add_argument("--diagnostics-json", type=Path, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--replay-count", type=int, default=None)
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
    parser.add_argument("--selection-seed", type=int, default=None)
    parser.add_argument(
        "--run-canary-eval",
        action="store_true",
        help="Run the read-only held-out canary evaluation during training.",
    )
    parser.add_argument("--canary-jsonl", type=Path, default=DEFAULT_CANARY_JSONL)
    parser.add_argument("--canary-steps", type=str, default=DEFAULT_CANARY_STEPS)
    parser.add_argument(
        "--canary-max-new-tokens", type=int, default=DEFAULT_CANARY_MAX_NEW_TOKENS
    )
    parser.add_argument(
        "--canary-results-json", type=Path, default=DEFAULT_CANARY_RESULTS_JSON
    )
    parser.add_argument(
        "--canary-fail-fast",
        action="store_true",
        help=(
            "Abort training on a catastrophic canary accuracy drop. "
            "Off by default; warnings are observational."
        ),
    )
    parser.add_argument(
        "--save-adapter-steps",
        type=str,
        default=None,
        help=(
            "Comma-separated list of optimizer steps at which to save "
            "an adapter-only submission zip. Empty (the default) "
            "disables the feature. Example: '50,100,150,200'."
        ),
    )
    parser.add_argument(
        "--adapter-checkpoint-dir",
        type=Path,
        default=None,
        help=(
            "Directory to write per-step adapter checkpoint zips and "
            "checkpoint_manifest.json. Required when "
            "--save-adapter-steps is non-empty."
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
    elif args.preset == "diverse_reasoning_sft_v1":
        args.max_seq_length = args.max_seq_length or 8192
        args.max_steps = args.max_steps or 40
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
        args.learning_rate = args.learning_rate or 5e-6
        args.replay_length_policy = args.replay_length_policy or "fit_only"
        args.replay_quota_mode = args.replay_quota_mode or "public_proportional"
        args.selection_seed = args.selection_seed or 20260611
        args.save_adapter_steps = args.save_adapter_steps or ""
    elif args.preset == "cryptarithm_replay_30_70_v1":
        args.max_seq_length = args.max_seq_length or 8192
        args.max_steps = args.max_steps or 60
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 8
        args.learning_rate = args.learning_rate or 5e-6
        args.replay_count = 1120 if args.replay_count is None else args.replay_count
        args.replay_length_policy = args.replay_length_policy or "fit_only"
        args.replay_quota_mode = args.replay_quota_mode or "available_proportional"
        args.selection_seed = args.selection_seed or 20260612
        args.save_adapter_steps = args.save_adapter_steps or "10,20,30,40,50,60"
        if args.adapter_checkpoint_dir is None:
            args.adapter_checkpoint_dir = Path(
                "/kaggle/working/crypt30_replay70_checkpoints"
            )
    else:
        args.max_seq_length = args.max_seq_length or 1024
        args.max_steps = args.max_steps or 1
        args.gradient_accumulation_steps = args.gradient_accumulation_steps or 1
        args.learning_rate = args.learning_rate or 2e-5
        args.replay_length_policy = args.replay_length_policy or "allow_truncation"
        args.replay_quota_mode = args.replay_quota_mode or "available_proportional"
        args.selection_seed = args.selection_seed or 20260605
        args.save_adapter_steps = args.save_adapter_steps or ""

    args.selection_seed = args.selection_seed or 20260605
    args.save_adapter_steps = args.save_adapter_steps or ""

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
    if args.run_canary_eval:
        parse_canary_steps(args.canary_steps)
        if args.canary_max_new_tokens < 1:
            raise ValueError("--canary-max-new-tokens must be at least 1")
    save_steps = parse_save_adapter_steps(args.save_adapter_steps)
    if save_steps and args.adapter_checkpoint_dir is None:
        raise ValueError(
            "--adapter-checkpoint-dir is required when --save-adapter-steps is non-empty"
        )
    for step in save_steps:
        if step > args.max_steps:
            raise ValueError(
                f"--save-adapter-steps step {step} is greater than --max-steps {args.max_steps}"
            )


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
    if args.diagnostics_json is not None:
        args.diagnostics_json = args.diagnostics_json.expanduser()
    if args.adapter_zip is not None:
        args.adapter_zip = args.adapter_zip.expanduser()
    args.canary_jsonl = args.canary_jsonl.expanduser()
    args.canary_results_json = args.canary_results_json.expanduser()
    if args.run_canary_eval:
        require_path(args.canary_jsonl, kind="file")
        canary_preflight = load_canary_examples(args.canary_jsonl)
        log(f"Canary file OK: {len(canary_preflight)} rows at {args.canary_jsonl}")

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
        tokenized, truncation = tokenize_examples(
            plan.examples,
            corpus_dir=args.corpus_dir,
            max_seq_length=args.max_seq_length,
        )
        print_truncation_report(truncation)
        log(f"Trainable tokenized examples: {len(tokenized)}")

        if args.dry_run:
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
