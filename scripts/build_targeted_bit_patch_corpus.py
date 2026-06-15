#!/usr/bin/env python3
"""Build a targeted bit-manipulation patch SFT corpus for Kaggle.

Ready-to-run Kaggle corpus build:

    python3 scripts/build_targeted_bit_patch_corpus.py \
      --input-files /kaggle/input/datasets/satyasrinivasanandh/trace-repair-bundle/*.jsonl \
      --output-root /kaggle/working/targeted_bit_patch_corpus \
      --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
      --target-max 120 \
      --total-rows 600 \
      --seed 123

Light patch training command:

    python3 scripts/kaggle_train_lora.py \
      --preset bit_specialist_v1 \
      --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
      --adapter-zip /kaggle/input/datasets/satyasrinivasanandh/0-86-baseline-model \
      --corpus-index /kaggle/working/targeted_bit_patch_corpus/corpus.jsonl \
      --corpus-dir /kaggle/working/targeted_bit_patch_corpus/corpus \
      --output-dir /kaggle/working/targeted_bit_patch_adapter \
      --output-zip /kaggle/working/submission.zip \
      --checkpoint-dir /kaggle/working/targeted_bit_patch_checkpoints \
      --diagnostics-json /kaggle/working/targeted_bit_patch_diagnostics.json \
      --max-seq-length 2048 \
      --max-steps 75 \
      --gradient-accumulation-steps 8 \
      --learning-rate 8e-6 \
      --lr-scheduler-type cosine \
      --warmup-steps 5 \
      --replay-count 0 \
      --target-count 600
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
CHAT_TOKENIZER_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
TOKENIZER_PATH = Path("tokenizer.json")
SEGMENT_NAME = "synthetic.jsonl"
BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}")
BITSTRING_RE = re.compile(r"^[01]{1,64}$")
LOOP_RE = re.compile(r"(.{20,120})\1\1", re.DOTALL)

REASONING_ERROR_HINTS = (
    "reason",
    "logic",
    "precision",
    "calculation",
    "wrong",
    "mismatch",
    "incorrect",
    "format",
)
JUNK_ERROR_HINTS = ("timeout", "empty", "no_output", "no output", "parse", "junk")
REPAIR_FIELD_NAMES = (
    "corrected_completion",
    "corrected_trace",
    "repair_completion",
    "repaired_completion",
    "repaired_trace",
    "fixed_completion",
    "fixed_trace",
    "completion",
)
REPLAY_FIELD_NAMES = (
    "model_completion",
    "model_response",
    "response",
    "output",
    "trace",
    "completion",
)


class BuildError(RuntimeError):
    pass


@dataclass
class ProblemBundle:
    problem_id: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    prompt: str | None = None
    answer: str | None = None
    category: str | None = None
    raw_rule_family: str | None = None
    prompt_hash: str | None = None
    was_baseline_correct: bool | None = None
    error_type: str | None = None
    latest_num_gen_tokens: int | None = None
    correct_run_names: list[str] = field(default_factory=list)
    completion_candidates: list[tuple[str, str]] = field(default_factory=list)
    replay_candidates: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class SelectedExample:
    problem_id: str
    prompt: str
    completion: str
    answer: str
    category: str
    raw_rule_family: str
    source_kind: str
    example_role: str
    was_baseline_correct: bool
    error_type: str | None
    op_family: str
    prompt_token_count: int
    completion_token_count: int
    token_count: int
    rank_score: tuple[Any, ...]


def log(message: str) -> None:
    print(f"[build_targeted_bit_patch_corpus] {message}", flush=True)


def load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise BuildError(f"invalid JSON at {path}:{line_number}") from exc
                if isinstance(value, dict):
                    rows.append(value)
        return rows

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BuildError(f"invalid JSON file: {path}") from exc
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    if isinstance(value, dict):
        for key in ("rows", "examples", "items", "data", "problems"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [row for row in nested if isinstance(row, dict)]
        return [value]
    return []


def get_problem_id(row: dict[str, Any]) -> str | None:
    for key in ("problem_id", "prompt_id", "id", "task_id"):
        value = row.get(key)
        if value:
            return str(value)
    return None


def normalize_answer(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    boxed = BOXED_RE.findall(text)
    if boxed:
        text = boxed[-1].strip()
    return text


def is_valid_bitstring(value: str | None) -> bool:
    return bool(value and BITSTRING_RE.fullmatch(value.strip()))


def truthy_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "correct", "pass", "passed", "1"}:
            return True
        if lowered in {"false", "no", "wrong", "incorrect", "fail", "failed", "0"}:
            return False
    return None


def infer_baseline_correct(row: dict[str, Any]) -> bool | None:
    for key in (
        "was_baseline_correct",
        "baseline_correct",
        "latest_correct",
        "correct",
        "is_correct",
    ):
        inferred = truthy_bool(row.get(key))
        if inferred is not None:
            return inferred
    if "any_correct" in row:
        return truthy_bool(row.get("any_correct"))
    expected = normalize_answer(
        row.get("ground_truth")
        or row.get("ground_truth_answer")
        or row.get("answer")
        or row.get("target")
    )
    extracted = normalize_answer(
        row.get("extracted_answer")
        or row.get("latest_extracted")
        or row.get("model_answer")
        or row.get("prediction")
    )
    if expected and extracted:
        return expected == extracted
    return None


def source_kind_for(path: Path, row: dict[str, Any], field_name: str | None = None) -> str:
    name = path.name.lower()
    if "minibatch" in name and "repair" in name:
        return "short_repaired_trace"
    if "repair" in name or "corrected" in name or "fixed" in name:
        return "repaired_trace"
    if field_name and field_name != "completion":
        return field_name
    if row.get("source_kind"):
        return str(row["source_kind"])
    if row.get("source"):
        return str(row["source"])
    return path.stem


def add_unique_candidate(
    candidates: list[tuple[str, str]], source_kind: str, completion: Any
) -> None:
    if not isinstance(completion, str):
        return
    text = completion.strip()
    if not text:
        return
    if "\\boxed{" not in text:
        return
    if (source_kind, text) not in candidates:
        candidates.append((source_kind, text))


def update_bundle_from_row(
    bundle: ProblemBundle, row: dict[str, Any], source_path: Path
) -> None:
    bundle.rows.append(row)
    bundle.prompt = first_text(bundle.prompt, row, ("prompt", "question_prompt", "input"))
    bundle.answer = (
        bundle.answer
        or normalize_answer(
            row.get("answer")
            or row.get("ground_truth")
            or row.get("ground_truth_answer")
            or row.get("target")
            or row.get("expected_answer")
        )
    )
    bundle.category = bundle.category or text_or_none(row.get("category"))
    bundle.raw_rule_family = bundle.raw_rule_family or text_or_none(
        row.get("raw_rule_family")
        or row.get("rule_family")
        or row.get("operator_family")
        or row.get("template_family")
    )
    bundle.prompt_hash = bundle.prompt_hash or text_or_none(row.get("prompt_hash"))
    inferred_correct = infer_baseline_correct(row)
    if inferred_correct is not None:
        # Any explicit wrong signal wins over "any_correct" style aggregate fields.
        if bundle.was_baseline_correct is None or inferred_correct is False:
            bundle.was_baseline_correct = inferred_correct
    bundle.error_type = bundle.error_type or text_or_none(
        row.get("error_type") or row.get("error") or row.get("failure_type")
    )
    if isinstance(row.get("latest_num_gen_tokens"), int):
        bundle.latest_num_gen_tokens = int(row["latest_num_gen_tokens"])
    latest_run = text_or_none(row.get("latest_run"))
    if inferred_correct is True and latest_run:
        add_unique_text(bundle.correct_run_names, latest_run)
    runs = row.get("runs")
    if isinstance(runs, list):
        for run in runs:
            if not isinstance(run, dict):
                continue
            if truthy_bool(run.get("correct")) is True:
                run_name = text_or_none(run.get("run"))
                if run_name:
                    add_unique_text(bundle.correct_run_names, run_name)
    for field_name in REPAIR_FIELD_NAMES:
        source_kind = source_kind_for(source_path, row, field_name)
        add_unique_candidate(
            bundle.completion_candidates, source_kind, row.get(field_name)
        )
    for field_name in REPLAY_FIELD_NAMES:
        source_kind = source_kind_for(source_path, row, field_name)
        add_unique_candidate(bundle.replay_candidates, source_kind, row.get(field_name))


def first_text(current: str | None, row: dict[str, Any], keys: Sequence[str]) -> str | None:
    if current:
        return current
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return current


def text_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def add_unique_text(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def read_problem_sidecar(problem_id: str) -> dict[str, Any] | None:
    path = Path("problems") / f"{problem_id}.jsonl"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    return None
                return value if isinstance(value, dict) else None
    return None


def supplement_from_problem_sidecars(bundles: dict[str, ProblemBundle]) -> None:
    for problem_id, bundle in bundles.items():
        if bundle.prompt and bundle.answer and bundle.category:
            continue
        sidecar = read_problem_sidecar(problem_id)
        if sidecar is None:
            continue
        bundle.prompt = bundle.prompt or text_or_none(sidecar.get("prompt"))
        bundle.answer = bundle.answer or normalize_answer(sidecar.get("answer"))
        bundle.category = bundle.category or text_or_none(sidecar.get("category"))


def looks_like_bit_problem(bundle: ProblemBundle) -> bool:
    if bundle.category == "bit_manipulation":
        return True
    haystack = " ".join(
        text
        for text in (
            bundle.category,
            bundle.raw_rule_family,
            bundle.prompt,
        )
        if text
    ).lower()
    return "bit" in haystack and (
        "xor" in haystack or "binary" in haystack or "8-bit" in haystack
    )


def detect_operation_family(bundle: ProblemBundle, completion: str | None = None) -> str:
    raw = bundle.raw_rule_family
    if raw:
        return normalize_family(raw)
    haystack = " ".join(
        text for text in (bundle.prompt, completion) if isinstance(text, str)
    ).lower()
    checks = (
        ("rotate", ("rotate", "rotation", "rotl", "rotr")),
        ("shift", ("shift", "<<", ">>")),
        ("xor", (" xor ", "exclusive")),
        ("and", (" and ", "&")),
        ("or", (" or ", "|")),
        ("not", (" not ", "complement", "flip")),
        ("mask", ("mask",)),
        ("toggle", ("toggle",)),
        ("set_clear", ("set bit", "clear bit", "forced", "force")),
        ("choice_majority", ("majority", "maj", "choice", "choose", "ch(")),
    )
    padded = f" {haystack} "
    for family, needles in checks:
        if any(needle in padded for needle in needles):
            return family
    return "unknown"


def normalize_family(value: str) -> str:
    lowered = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    if not lowered:
        return "unknown"
    parts = {part for part in lowered.split("_") if part}
    if "maj" in parts or "majority" in lowered or "choice" in lowered or "c" in parts:
        return "choice_majority"
    for family in ("rotate", "shift", "xor", "and", "or", "not", "mask", "toggle"):
        if family in lowered:
            return family
    if "set" in lowered or "clear" in lowered:
        return "set_clear"
    if parts == {"i"}:
        return "identity"
    return lowered


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def has_repeated_loop(text: str) -> bool:
    if LOOP_RE.search(text):
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 8:
        return False
    counts = Counter(lines)
    return any(count >= 4 and len(line) > 12 for line, count in counts.items())


def compress_completion(completion: str, answer: str, max_words: int) -> str:
    text = completion.strip()
    if count_words(text) <= max_words:
        return ensure_boxed(text, answer)

    sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
    keep: list[str] = []
    priority = (
        "rule",
        "mask",
        "shift",
        "rotate",
        "xor",
        "and",
        "or",
        "not",
        "flip",
        "test input",
        "applying",
        "gives",
    )
    for sentence in sentences:
        lowered = sentence.lower()
        if "\\boxed{" in sentence or any(term in lowered for term in priority):
            keep.append(sentence.strip())
        if count_words(" ".join(keep)) >= max_words:
            break
    if not keep:
        keep = sentences[:3]
    compact = " ".join(keep).strip()
    words = compact.split()
    if len(words) > max_words:
        compact = " ".join(words[:max_words]).rstrip(" ,;:.") + "."
    return ensure_boxed(compact, answer)


def ensure_boxed(completion: str, answer: str) -> str:
    completion = completion.rstrip()
    boxed = BOXED_RE.findall(completion)
    if boxed and boxed[-1].strip() == answer:
        return completion
    if boxed:
        completion = BOXED_RE.sub("", completion).rstrip()
    return f"{completion}\n\\boxed{{{answer}}}"


def choose_shortest_valid_completion(
    candidates: Sequence[tuple[str, str]],
    answer: str,
    *,
    target_word_ceiling: int,
) -> tuple[str, str] | None:
    valid: list[tuple[int, str, str]] = []
    for source_kind, completion in candidates:
        boxed = normalize_answer(completion)
        if boxed != answer:
            continue
        valid.append((count_words(completion), source_kind, completion))
    if not valid:
        return None
    _, source_kind, completion = min(valid, key=lambda item: (item[0], item[1]))
    completion = compress_completion(completion, answer, target_word_ceiling)
    return source_kind, completion


def choose_replay_completion(
    candidates: Sequence[tuple[str, str]], answer: str, *, max_words: int
) -> tuple[str, str] | None:
    valid: list[tuple[int, str, str]] = []
    for source_kind, completion in candidates:
        boxed = normalize_answer(completion)
        words = count_words(completion)
        if boxed != answer or words > max_words or has_repeated_loop(completion):
            continue
        valid.append((words, source_kind, completion.strip()))
    if not valid:
        return None
    _, source_kind, completion = min(valid, key=lambda item: (abs(item[0] - 80), item[0]))
    return source_kind, completion


def load_tokenizers(base_model: Path | None, *, dry_run: bool) -> tuple[Any | None, Any | None]:
    if dry_run and not TOKENIZER_PATH.exists():
        return None, None
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        if dry_run:
            log("tokenizers is unavailable; dry-run token counts will be word estimates")
            return None, None
        raise BuildError("tokenizers is required to write corpus token files") from exc

    if not TOKENIZER_PATH.exists():
        if dry_run:
            return None, None
        raise BuildError(f"missing local tokenizer file: {TOKENIZER_PATH}")
    completion_tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        if dry_run:
            log("transformers is unavailable; dry-run prompt token counts will be estimates")
            return completion_tokenizer, None
        raise BuildError("transformers is required to write corpus token files") from exc

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sources: list[str] = []
    if base_model is not None and base_model.exists():
        sources.append(str(base_model))
    sources.append(CHAT_TOKENIZER_NAME)
    last_error: Exception | None = None
    for source in sources:
        try:
            chat_tokenizer = AutoTokenizer.from_pretrained(
                source,
                trust_remote_code=True,
                local_files_only=True,
            )
            return completion_tokenizer, chat_tokenizer
        except Exception as exc:  # pragma: no cover - depends on local HF cache
            last_error = exc
            continue
    if dry_run:
        log(f"chat tokenizer unavailable; dry-run prompt counts are estimates: {last_error}")
        return completion_tokenizer, None
    raise BuildError(
        "could not load chat tokenizer from --base-model or local HF cache"
    ) from last_error


def strip_materialized_completion(text: str, answer: str) -> str:
    """Convert a decoded corpus segment back to a completion body."""
    text = text.strip()
    text = text.replace("<|im_end|>", "").strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[0].strip()
    return ensure_boxed(text, answer)


def find_token_run_file(
    roots: Sequence[Path], problem_id: str, run_name: str
) -> Path | None:
    json_name = run_name.replace(".jsonl", ".json")
    for root in roots:
        if not root.exists():
            continue
        candidates = [
            root / "tokens" / problem_id / json_name,
            root / problem_id / json_name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        matches = list(root.glob(f"*/tokens/{problem_id}/{json_name}"))
        if matches:
            return matches[0]
    return None


def supplement_replay_from_token_runs(
    bundles: dict[str, ProblemBundle],
    *,
    token_roots: Sequence[Path],
    completion_tokenizer: Any | None,
) -> Counter[str]:
    report: Counter[str] = Counter()
    if completion_tokenizer is None:
        report["token_run_decode_unavailable"] += 1
        return report
    for bundle in bundles.values():
        if bundle.was_baseline_correct is not True:
            continue
        if not looks_like_bit_problem(bundle):
            continue
        answer = normalize_answer(bundle.answer)
        if not answer:
            continue
        for run_name in bundle.correct_run_names:
            token_path = find_token_run_file(token_roots, bundle.problem_id, run_name)
            if token_path is None:
                report["correct_token_run_missing"] += 1
                continue
            try:
                payload = json.loads(token_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                report["correct_token_run_unreadable"] += 1
                continue
            tokens = payload.get("tokens")
            if not isinstance(tokens, list):
                report["correct_token_run_missing_tokens"] += 1
                continue
            mask = payload.get("mask")
            if isinstance(mask, list) and len(mask) == len(tokens):
                decoded_tokens = [int(t) for t, m in zip(tokens, mask) if int(m) == 1]
            else:
                decoded_tokens = [int(t) for t in tokens]
            if not decoded_tokens:
                report["correct_token_run_empty_unmasked"] += 1
                continue
            completion = strip_materialized_completion(
                completion_tokenizer.decode(decoded_tokens),
                answer,
            )
            if normalize_answer(completion) != answer:
                report["correct_token_run_decoded_wrong_answer"] += 1
                continue
            add_unique_candidate(
                bundle.replay_candidates,
                f"decoded_token_run:{token_path.parent.parent.parent.name}",
                completion,
            )
            report["correct_token_run_decoded"] += 1
            break
    return report


def tokenize_materialized(
    prompt: str,
    completion: str,
    answer: str,
    completion_tokenizer: Any,
    chat_tokenizer: Any,
) -> tuple[list[int], list[int], int, int]:
    completion_text = f"{ensure_boxed(completion, answer)}\n</think>\n\\boxed{{{answer}}}<|im_end|>"
    completion_ids = completion_tokenizer.encode(
        completion_text, add_special_tokens=False
    ).ids
    messages = [{"role": "user", "content": prompt + PROMPT_SUFFIX}]
    prompt_ids = chat_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    tokens = list(prompt_ids) + list(completion_ids)
    mask = [0] * len(prompt_ids) + [1] * len(completion_ids)
    return tokens, mask, len(prompt_ids), len(completion_ids)


def estimated_counts(
    prompt: str,
    completion: str,
    completion_tokenizer: Any | None,
) -> tuple[int, int, int]:
    if completion_tokenizer is None:
        prompt_count = max(1, math.ceil(count_words(prompt) * 1.35))
        completion_count = max(1, math.ceil(count_words(completion) * 1.35))
    else:
        prompt_count = max(1, len(completion_tokenizer.encode(prompt).ids))
        completion_count = max(1, len(completion_tokenizer.encode(completion).ids))
    return prompt_count, completion_count, prompt_count + completion_count


def build_segments(tokens: list[int], mask: list[int]) -> list[dict[str, Any]]:
    if not tokens:
        return []
    segments: list[dict[str, Any]] = []
    seg_start = 0
    current_type = "unmasked" if mask[0] == 1 else "masked"
    for i in range(1, len(tokens)):
        token_type = "unmasked" if mask[i] == 1 else "masked"
        if token_type != current_type:
            segments.append(
                {"type": current_type, "pos": seg_start, "tokens": tokens[seg_start:i]}
            )
            seg_start = i
            current_type = token_type
    segments.append({"type": current_type, "pos": seg_start, "tokens": tokens[seg_start:]})
    return segments


def percentile(values: Sequence[int], q: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return ordered[idx]


def stats(values: Sequence[int]) -> dict[str, int | None]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "p25": percentile(values, 0.25),
        "median": percentile(values, 0.5),
        "p75": percentile(values, 0.75),
        "max": max(values) if values else None,
    }


def rank_target(
    bundle: ProblemBundle,
    completion: str,
    op_family: str,
    rng: random.Random,
) -> tuple[Any, ...]:
    error = (bundle.error_type or "").lower()
    if any(hint in error for hint in REASONING_ERROR_HINTS):
        error_rank = 0
    elif any(hint in error for hint in JUNK_ERROR_HINTS):
        error_rank = 2
    else:
        error_rank = 1
    token_hint = bundle.latest_num_gen_tokens or 0
    return (error_rank, -token_hint, count_words(completion), op_family, rng.random())


def round_robin_diverse(
    examples: list[SelectedExample], limit: int, rng: random.Random
) -> list[SelectedExample]:
    if limit >= len(examples):
        selected = examples[:]
        selected.sort(key=lambda example: example.rank_score)
        return selected
    by_family: dict[str, list[SelectedExample]] = defaultdict(list)
    for example in examples:
        by_family[example.op_family].append(example)
    for rows in by_family.values():
        rows.sort(key=lambda example: example.rank_score)
    families = sorted(by_family, key=lambda family: (len(by_family[family]), family))
    selected: list[SelectedExample] = []
    while families and len(selected) < limit:
        for family in list(families):
            rows = by_family[family]
            if rows and len(selected) < limit:
                selected.append(rows.pop(0))
            if not rows:
                families.remove(family)
    if len(selected) < limit:
        rest = [example for rows in by_family.values() for example in rows]
        rng.shuffle(rest)
        selected.extend(rest[: limit - len(selected)])
    return selected


def sample_replay(
    examples: list[SelectedExample],
    count: int,
    rng: random.Random,
) -> list[SelectedExample]:
    if count <= 0:
        return []
    by_family: dict[str, list[SelectedExample]] = defaultdict(list)
    for example in examples:
        by_family[example.op_family].append(example)
    for rows in by_family.values():
        rng.shuffle(rows)
    selected: list[SelectedExample] = []
    families = sorted(by_family)
    while families and len(selected) < count:
        for family in list(families):
            rows = by_family[family]
            if rows and len(selected) < count:
                selected.append(rows.pop())
            if not rows:
                families.remove(family)
    return selected


def make_report(
    *,
    total_rows_read: int,
    bundles: dict[str, ProblemBundle],
    wrong_candidates: list[SelectedExample],
    replay_candidates: list[SelectedExample],
    selected_targets: list[SelectedExample],
    selected_replay: list[SelectedExample],
    skipped: Counter[str],
    dry_run: bool,
) -> dict[str, Any]:
    target_counts = [row.completion_token_count for row in selected_targets]
    replay_counts = [row.completion_token_count for row in selected_replay]
    selected = selected_targets + selected_replay
    return {
        "dry_run": dry_run,
        "total_candidate_rows_read": total_rows_read,
        "unique_problem_ids_seen": len(bundles),
        "wrong_target_candidates_found": len(wrong_candidates),
        "correct_replay_candidates_found": len(replay_candidates),
        "selected_target_rows": len(selected_targets),
        "selected_replay_rows": len(selected_replay),
        "total_selected_rows": len(selected),
        "token_length_stats": {
            "target_completions": stats(target_counts),
            "replay_completions": stats(replay_counts),
        },
        "operation_family_counts": {
            "target_candidates": dict(Counter(row.op_family for row in wrong_candidates)),
            "replay_candidates": dict(Counter(row.op_family for row in replay_candidates)),
            "selected_targets": dict(Counter(row.op_family for row in selected_targets)),
            "selected_replay": dict(Counter(row.op_family for row in selected_replay)),
        },
        "skipped_rows": dict(sorted(skipped.items())),
        "sample_target_example": sample_for_report(selected_targets),
        "sample_replay_example": sample_for_report(selected_replay),
    }


def sample_for_report(rows: Sequence[SelectedExample]) -> dict[str, Any] | None:
    if not rows:
        return None
    row = rows[0]
    return {
        "problem_id": row.problem_id,
        "answer": row.answer,
        "source_kind": row.source_kind,
        "example_role": row.example_role,
        "was_baseline_correct": row.was_baseline_correct,
        "error_type": row.error_type,
        "completion_token_count": row.completion_token_count,
        "prompt_preview": row.prompt[:240],
        "completion_preview": row.completion[:500],
    }


def collect_candidates(
    bundles: dict[str, ProblemBundle],
    *,
    completion_tokenizer: Any | None,
    chat_tokenizer: Any | None,
    max_seq_length: int,
    rng: random.Random,
) -> tuple[list[SelectedExample], list[SelectedExample], Counter[str]]:
    skipped: Counter[str] = Counter()
    wrong_candidates: list[SelectedExample] = []
    replay_candidates: list[SelectedExample] = []

    replay_word_lengths = [
        count_words(completion)
        for bundle in bundles.values()
        if bundle.was_baseline_correct is True
        for _, completion in bundle.replay_candidates
        if not has_repeated_loop(completion)
    ]
    replay_median = percentile(replay_word_lengths, 0.5) or 90
    target_word_ceiling = max(80, int(replay_median * 1.4))
    replay_word_ceiling = max(64, int(replay_median * 1.4))

    for bundle in bundles.values():
        if not looks_like_bit_problem(bundle):
            skipped["not_bit_manipulation"] += 1
            continue
        answer = normalize_answer(bundle.answer)
        if not is_valid_bitstring(answer):
            skipped["invalid_or_missing_bitstring_answer"] += 1
            continue
        if not bundle.prompt:
            skipped["missing_prompt"] += 1
            continue
        assert answer is not None
        op_family = detect_operation_family(bundle)
        if bundle.was_baseline_correct is True:
            chosen = choose_replay_completion(
                bundle.replay_candidates,
                answer,
                max_words=replay_word_ceiling,
            )
            if chosen is None:
                skipped["correct_missing_short_replay_completion"] += 1
                continue
            source_kind, completion = chosen
            prompt_count, completion_count, token_count = get_counts(
                bundle.prompt,
                completion,
                answer,
                completion_tokenizer,
                chat_tokenizer,
            )
            if token_count > max_seq_length:
                skipped["correct_replay_too_long_for_max_seq_length"] += 1
                continue
            replay_candidates.append(
                SelectedExample(
                    problem_id=bundle.problem_id,
                    prompt=bundle.prompt,
                    completion=completion,
                    answer=answer,
                    category="bit_manipulation",
                    raw_rule_family=bundle.raw_rule_family or op_family,
                    source_kind=source_kind,
                    example_role="right_replay",
                    was_baseline_correct=True,
                    error_type=bundle.error_type,
                    op_family=op_family,
                    prompt_token_count=prompt_count,
                    completion_token_count=completion_count,
                    token_count=token_count,
                    rank_score=(completion_count, op_family, rng.random()),
                )
            )
            continue

        chosen = choose_shortest_valid_completion(
            bundle.completion_candidates,
            answer,
            target_word_ceiling=target_word_ceiling,
        )
        if chosen is None:
            skipped["wrong_missing_valid_corrected_completion"] += 1
            continue
        source_kind, completion = chosen
        prompt_count, completion_count, token_count = get_counts(
            bundle.prompt,
            completion,
            answer,
            completion_tokenizer,
            chat_tokenizer,
        )
        if token_count > max_seq_length:
            skipped["target_fix_too_long_for_max_seq_length"] += 1
            continue
        wrong_candidates.append(
            SelectedExample(
                problem_id=bundle.problem_id,
                prompt=bundle.prompt,
                completion=completion,
                answer=answer,
                category="bit_manipulation",
                raw_rule_family=bundle.raw_rule_family or op_family,
                source_kind=source_kind,
                example_role="target_wrong_fix",
                was_baseline_correct=False,
                error_type=bundle.error_type,
                op_family=op_family,
                prompt_token_count=prompt_count,
                completion_token_count=completion_count,
                token_count=token_count,
                rank_score=rank_target(bundle, completion, op_family, rng),
            )
        )

    wrong_candidates = round_robin_diverse(wrong_candidates, len(wrong_candidates), rng)
    return wrong_candidates, replay_candidates, skipped


def get_counts(
    prompt: str,
    completion: str,
    answer: str,
    completion_tokenizer: Any | None,
    chat_tokenizer: Any | None,
) -> tuple[int, int, int]:
    if completion_tokenizer is not None and chat_tokenizer is not None:
        tokens, mask, prompt_count, completion_count = tokenize_materialized(
            prompt, completion, answer, completion_tokenizer, chat_tokenizer
        )
        return prompt_count, completion_count, len(tokens)
    return estimated_counts(prompt, completion, completion_tokenizer)


def write_corpus(
    selected: Sequence[SelectedExample],
    output_root: Path,
    completion_tokenizer: Any,
    chat_tokenizer: Any,
) -> None:
    corpus_dir = output_root / "corpus"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_root / "corpus.jsonl"
    with index_path.open("w", encoding="utf-8") as index_file:
        for example in selected:
            tokens, mask, prompt_count, completion_count = tokenize_materialized(
                example.prompt,
                example.completion,
                example.answer,
                completion_tokenizer,
                chat_tokenizer,
            )
            out_dir = corpus_dir / example.problem_id
            out_dir.mkdir(parents=True, exist_ok=True)
            segment_path = out_dir / SEGMENT_NAME
            with segment_path.open("w", encoding="utf-8") as segment_file:
                for segment in build_segments(tokens, mask):
                    json.dump(segment, segment_file, separators=(",", ":"))
                    segment_file.write("\n")
            row = {
                "problem_id": example.problem_id,
                "segment": SEGMENT_NAME,
                "category": "bit_manipulation",
                "puzzle_type": "bit_manipulation",
                "included": True,
                "rule_family": "single_transform",
                "raw_rule_family": example.raw_rule_family,
                "answer": example.answer,
                "source_kind": example.source_kind,
                "example_role": example.example_role,
                "was_baseline_correct": example.was_baseline_correct,
                "error_type": example.error_type,
                "masked_token_count": prompt_count,
                "unmasked_token_count": completion_count,
                "completion_token_count": completion_count,
                "prompt_token_count": prompt_count,
                "token_count": len(tokens),
            }
            json.dump(row, index_file, sort_keys=True)
            index_file.write("\n")


def verify_written_corpus(output_root: Path) -> None:
    index_path = output_root / "corpus.jsonl"
    for line_number, line in enumerate(index_path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        segment_path = output_root / "corpus" / row["problem_id"] / row["segment"]
        if not segment_path.is_file():
            raise BuildError(f"missing segment for {row['problem_id']}: {segment_path}")
        masked = unmasked = 0
        for segment in load_json_or_jsonl(segment_path):
            token_count = len(segment.get("tokens", []))
            if segment.get("type") == "unmasked":
                unmasked += token_count
            else:
                masked += token_count
        if masked != row["masked_token_count"] or unmasked != row["unmasked_token_count"]:
            raise BuildError(f"segment/index token mismatch at corpus.jsonl:{line_number}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-files", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/kaggle/working/targeted_bit_patch_corpus"),
    )
    parser.add_argument("--base-model", type=Path, default=None)
    parser.add_argument("--target-max", type=int, default=120)
    parser.add_argument("--total-rows", type=int, default=600)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument(
        "--token-run-roots",
        nargs="*",
        type=Path,
        default=[Path("training/sft")],
        help=(
            "Optional roots containing generated token artifacts such as "
            "training/sft/<run>/tokens/<problem_id>/<run_file>.json. These are "
            "used only to recover correct baseline replay completions when the "
            "input JSONL has run metadata but no response text."
        ),
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.target_max <= 0:
        raise BuildError("--target-max must be positive")
    if args.total_rows <= 0:
        raise BuildError("--total-rows must be positive")

    rng = random.Random(args.seed)
    bundles: dict[str, ProblemBundle] = {}
    total_rows_read = 0
    for path in args.input_files:
        if not path.exists():
            raise BuildError(f"input file does not exist: {path}")
        for row in load_json_or_jsonl(path):
            total_rows_read += 1
            problem_id = get_problem_id(row)
            if not problem_id:
                continue
            bundle = bundles.setdefault(problem_id, ProblemBundle(problem_id=problem_id))
            update_bundle_from_row(bundle, row, path)
    supplement_from_problem_sidecars(bundles)

    completion_tokenizer, chat_tokenizer = load_tokenizers(args.base_model, dry_run=args.dry_run)
    token_run_report = supplement_replay_from_token_runs(
        bundles,
        token_roots=args.token_run_roots,
        completion_tokenizer=completion_tokenizer,
    )
    wrong_candidates, replay_candidates, skipped = collect_candidates(
        bundles,
        completion_tokenizer=completion_tokenizer,
        chat_tokenizer=chat_tokenizer,
        max_seq_length=args.max_seq_length,
        rng=rng,
    )
    skipped.update(token_run_report)

    target_count = min(len(wrong_candidates), args.target_max, args.total_rows)
    selected_targets = round_robin_diverse(wrong_candidates, target_count, rng)
    replay_needed = max(0, args.total_rows - len(selected_targets))
    selected_replay = sample_replay(replay_candidates, replay_needed, rng)
    if len(selected_replay) < replay_needed:
        skipped["not_enough_replay_to_fill_total"] += replay_needed - len(selected_replay)
    selected = sorted(selected_targets + selected_replay, key=lambda row: row.problem_id)

    report = make_report(
        total_rows_read=total_rows_read,
        bundles=bundles,
        wrong_candidates=wrong_candidates,
        replay_candidates=replay_candidates,
        selected_targets=selected_targets,
        selected_replay=selected_replay,
        skipped=skipped,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if completion_tokenizer is None or chat_tokenizer is None:
        raise BuildError("tokenizers are required outside --dry-run")
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_corpus(selected, args.output_root, completion_tokenizer, chat_tokenizer)
    verify_written_corpus(args.output_root)
    report["output"] = {
        "corpus_index": str(args.output_root / "corpus.jsonl"),
        "corpus_dir": str(args.output_root / "corpus"),
        "build_report": str(args.output_root / "build_report.json"),
        "corpus_index_sha256": hashlib.sha256(
            (args.output_root / "corpus.jsonl").read_bytes()
        ).hexdigest(),
    }
    (args.output_root / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    log(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
