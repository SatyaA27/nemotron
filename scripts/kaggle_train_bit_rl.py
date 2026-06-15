#!/usr/bin/env python3
"""Kaggle-local bit-manipulation RL LoRA trainer.

This is intentionally separate from the SFT trainer. It uses corpus rows only
to recover bit prompts and gold answers, then samples model completions and
optimizes the sampled completion logprob with prompt-grouped advantages.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import stat
import tempfile
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_BASE_MODEL_PATH = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)
DEFAULT_CORPUS_INDEX = Path("/kaggle/working/repaired_bit_trainer_corpus/corpus.jsonl")
DEFAULT_CORPUS_DIR = Path("/kaggle/working/repaired_bit_trainer_corpus/corpus")
DEFAULT_OUTPUT_DIR = Path("/kaggle/working/bit_rl_adapter")
DEFAULT_OUTPUT_ZIP = Path("/kaggle/working/submission.zip")
DEFAULT_CHECKPOINT_DIR = Path("/kaggle/working/bit_rl_checkpoints")
DEFAULT_DIAGNOSTICS_JSON = Path("/kaggle/working/bit_rl_diagnostics.json")
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
OUTPUT_ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
BOXED_ANSWER_PATTERN = r"\\boxed\{([^}]*)(?:\}|$)"
BITSTRING_PATTERN = r"(?<![01])([01]{2,})(?![01])"
WRONG_REWARD_CAP = 0.35
DEFAULT_VALID_BOX_REWARD = 0.0
DEFAULT_SAME_LENGTH_REWARD = 0.0
DEFAULT_HAMMING_REWARD_COEF = 0.0
DEFAULT_INTERMEDIATE_CHECK_REWARD = 0.0
DEFAULT_SELF_CORRECTION_REWARD = 0.0
DEFAULT_MULTIPLE_BOX_PENALTY = 0.0
DEFAULT_INVALID_BITSTRING_PENALTY = 0.0
DEFAULT_LOOP_PENALTY = 0.0
DEFAULT_CONTRADICTION_PENALTY = 0.0
COMPETITION_INSTRUCTION = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
PROMPT_STYLES = ("eval_chat",)


def log(message: str) -> None:
    print(f"[kaggle_train_bit_rl] {message}", flush=True)


@dataclass(frozen=True)
class BitPrompt:
    problem_id: str
    raw_prompt: str
    user_content: str
    wrapped_prompt: str
    answer: str
    category: str = "bit_manipulation"
    prompt_source: str = "unknown"

    @property
    def prompt(self) -> str:
        return self.wrapped_prompt


@dataclass(frozen=True)
class RewardConfig:
    format_reward: float = 0.0
    valid_box_reward: float = DEFAULT_VALID_BOX_REWARD
    same_length_reward: float = DEFAULT_SAME_LENGTH_REWARD
    hamming_reward_coef: float = DEFAULT_HAMMING_REWARD_COEF
    intermediate_check_reward: float = DEFAULT_INTERMEDIATE_CHECK_REWARD
    self_correction_reward: float = DEFAULT_SELF_CORRECTION_REWARD
    multiple_box_penalty: float = DEFAULT_MULTIPLE_BOX_PENALTY
    invalid_bitstring_penalty: float = DEFAULT_INVALID_BITSTRING_PENALTY
    loop_penalty: float = DEFAULT_LOOP_PENALTY
    contradiction_penalty: float = DEFAULT_CONTRADICTION_PENALTY


@dataclass(frozen=True)
class OperationAnalysis:
    family: str | None
    expected_bitstrings: tuple[str, ...]
    input_bitstrings: tuple[str, ...]
    details: dict[str, Any]


@dataclass
class RewardInfo:
    reward: float
    pred: str
    has_box: bool
    multiple_box: bool
    exact: bool
    wrong: bool
    no_box: bool
    invalid_bitstring: bool
    partial_reward: bool
    hamming_similarity: float | None
    base_exact_reward: float
    valid_box_reward_applied: float
    same_length_reward_applied: float
    format_reward_applied: float
    hamming_reward: float
    intermediate_reward: float
    self_correction_reward_applied: float
    penalties: dict[str, float]
    penalty_reasons: list[str]
    matched_intermediates: list[str]
    total_reward_before_cap: float
    total_reward_after_cap: float
    operation_family: str | None


@dataclass
class RolloutRecord:
    problem_id: str
    raw_prompt: str
    user_content: str
    wrapped_prompt: str
    answer: str
    completion: str
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    reward: float
    advantage: float
    pred: str
    has_box: bool
    multiple_box: bool
    exact: bool
    no_box: bool
    invalid_bitstring: bool
    partial_reward: bool
    hamming_similarity: float | None
    reward_debug: dict[str, Any]


def now_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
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


def require_path(path: Path, *, kind: str) -> None:
    if kind == "file" and not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    if kind == "dir" and not path.is_dir():
        raise FileNotFoundError(f"Required directory not found: {path}")
    if kind == "exists" and not path.exists():
        raise FileNotFoundError(f"Required path not found: {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    unique = sorted(set(candidates))
    if not unique:
        raise ValueError(
            "No PEFT adapter found. Expected adapter_config.json and one of "
            f"{ADAPTER_WEIGHT_FILES} in the same directory."
        )
    if len(unique) > 1:
        raise ValueError("Multiple PEFT adapters found: " + ", ".join(str(p) for p in unique))
    return unique[0]


@contextmanager
def resolved_adapter_dir(adapter_source: Path, extract_root: Path) -> Iterator[Path]:
    if adapter_source.is_dir():
        yield find_adapter_dir(adapter_source)
        return
    if adapter_source.is_file() and adapter_source.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="bit_rl_adapter_", dir=str(extract_root)) as tmp:
            extracted_root = Path(tmp)
            extract_adapter_zip(adapter_source, extracted_root)
            yield find_adapter_dir(extracted_root)
        return
    raise FileNotFoundError(
        f"Adapter source must be a .zip archive or extracted adapter directory: {adapter_source}"
    )


def load_prompt_lookup(paths: Sequence[Path]) -> dict[str, str]:
    prompts: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix.lower() == ".csv":
            with path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pid = row.get("id") or row.get("problem_id")
                    prompt = row.get("prompt") or row.get("question") or row.get("problem")
                    if pid and prompt:
                        prompts.setdefault(str(pid), str(prompt))
        else:
            for row in read_jsonl(path):
                pid = row.get("id") or row.get("problem_id")
                prompt = row.get("prompt") or row.get("question") or row.get("problem")
                if pid and prompt:
                    prompts.setdefault(str(pid), str(prompt))
    return prompts


def first_prompt_text_from_row(row: dict[str, Any]) -> tuple[str | None, str]:
    for key in ("prompt", "question", "problem", "problem_text", "text"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), f"index:{key}"
    return None, "none"


def build_user_content(raw_prompt: str) -> str:
    return raw_prompt.strip() + COMPETITION_INSTRUCTION


def build_rl_prompt(
    raw_prompt: str,
    tokenizer: Any,
    *,
    prompt_style: str = "eval_chat",
) -> str:
    if prompt_style != "eval_chat":
        raise ValueError(f"Unknown prompt style {prompt_style!r}; expected {PROMPT_STYLES}")
    user_content = build_user_content(raw_prompt)
    try:
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
    except Exception as exc:
        log(f"chat template prompt build failed ({exc}); falling back to user_content")
        return user_content


def decode_masked_prompt(tokenizer: Any, segment_path: Path) -> str:
    rows = read_jsonl(segment_path)
    for row in rows:
        if row.get("type") != "masked":
            continue
        tokens = row.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            raise ValueError(f"Masked row has no tokens: {segment_path}")
        return str(tokenizer.decode([int(t) for t in tokens], skip_special_tokens=True)).strip()
    raise ValueError(f"No masked prompt row found in {segment_path}")


def is_bitstring(value: str) -> bool:
    return re.fullmatch(r"[01]+", value.strip()) is not None


def extract_bitstrings(text: str, *, min_len: int = 2) -> list[str]:
    return [m for m in re.findall(BITSTRING_PATTERN, text) if len(m) >= min_len]


def invert_bits(bits: str) -> str:
    return "".join("1" if char == "0" else "0" for char in bits)


def logical_shift_left(bits: str, amount: int) -> str:
    amount = max(0, min(amount, len(bits)))
    return bits[amount:] + ("0" * amount)


def logical_shift_right(bits: str, amount: int) -> str:
    amount = max(0, min(amount, len(bits)))
    return ("0" * amount) + bits[: len(bits) - amount]


def rotate_left(bits: str, amount: int) -> str:
    if not bits:
        return bits
    amount %= len(bits)
    return bits[amount:] + bits[:amount]


def rotate_right(bits: str, amount: int) -> str:
    if not bits:
        return bits
    amount %= len(bits)
    return bits[-amount:] + bits[:-amount] if amount else bits


def binary_op(left: str, right: str, op: str) -> str:
    width = min(len(left), len(right))
    left = left[-width:]
    right = right[-width:]
    if op == "and":
        return "".join("1" if a == "1" and b == "1" else "0" for a, b in zip(left, right))
    if op == "or":
        return "".join("1" if a == "1" or b == "1" else "0" for a, b in zip(left, right))
    if op == "xor":
        return "".join("1" if a != b else "0" for a, b in zip(left, right))
    raise ValueError(f"unknown binary op: {op}")


def find_shift_amount(text: str, *, default: int = 1) -> int:
    patterns = (
        r"(?:by|shift(?:ed)?\s+by|rotate(?:d)?\s+by)\s+(\d+)",
        r"(?:<<|>>|<<<|>>>)\s*(\d+)",
        r"\b(\d+)\s+(?:places?|positions?|bits?)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return default


def find_bit_index(text: str) -> int | None:
    match = re.search(r"\bbit\s+(?:index\s+)?(\d+)\b", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def set_bit(bits: str, index_from_right: int, value: str) -> str:
    if index_from_right < 0 or index_from_right >= len(bits):
        return bits
    chars = list(bits)
    chars[len(bits) - 1 - index_from_right] = value
    return "".join(chars)


def toggle_bit(bits: str, index_from_right: int) -> str:
    if index_from_right < 0 or index_from_right >= len(bits):
        return bits
    chars = list(bits)
    pos = len(bits) - 1 - index_from_right
    chars[pos] = "1" if chars[pos] == "0" else "0"
    return "".join(chars)


def first_same_length_pair(bitstrings: Sequence[str]) -> tuple[str, str] | None:
    for i, left in enumerate(bitstrings):
        for right in bitstrings[i + 1 :]:
            if len(left) == len(right):
                return left, right
    if len(bitstrings) >= 2:
        return bitstrings[0], bitstrings[1]
    return None


def analyze_prompt_operation(prompt: str) -> OperationAnalysis:
    text = prompt.lower()
    bitstrings = extract_bitstrings(prompt)
    expected: set[str] = set()
    family: str | None = None
    details: dict[str, Any] = {}

    if not bitstrings:
        return OperationAnalysis(None, (), (), {})

    if re.search(r"\b(?:rotate|rot)\s*(?:left|l)\b|\brol\b|<<<", text):
        bits = bitstrings[0]
        amount = find_shift_amount(prompt)
        expected.add(rotate_left(bits, amount))
        family = "rotate_left"
        details = {"amount": amount}
    elif re.search(r"\b(?:rotate|rot)\s*(?:right|r)\b|\bror\b|>>>", text):
        bits = bitstrings[0]
        amount = find_shift_amount(prompt)
        expected.add(rotate_right(bits, amount))
        family = "rotate_right"
        details = {"amount": amount}
    elif re.search(r"\b(?:left\s+shift|shift\s+left|shl)\b|<<", text):
        bits = bitstrings[0]
        amount = find_shift_amount(prompt)
        expected.add(logical_shift_left(bits, amount))
        family = "left_shift"
        details = {"amount": amount}
    elif re.search(r"\b(?:right\s+shift|shift\s+right|shr)\b|>>", text):
        bits = bitstrings[0]
        amount = find_shift_amount(prompt)
        expected.add(logical_shift_right(bits, amount))
        family = "right_shift"
        details = {"amount": amount}
    elif re.search(r"\b(?:not|invert|inversion|complement|flip all bits)\b", text):
        bits = bitstrings[0]
        expected.add(invert_bits(bits))
        family = "not"
    elif re.search(r"\b(?:xor|exclusive or)\b|\^", text):
        pair = first_same_length_pair(bitstrings)
        if pair is not None:
            expected.add(binary_op(pair[0], pair[1], "xor"))
            family = "xor"
    elif re.search(r"\b(?:and|mask)\b|&", text):
        pair = first_same_length_pair(bitstrings)
        if pair is not None:
            expected.add(binary_op(pair[0], pair[1], "and"))
            family = "mask" if "mask" in text else "and"
    elif re.search(r"\b(?:or)\b|\|", text):
        pair = first_same_length_pair(bitstrings)
        if pair is not None:
            expected.add(binary_op(pair[0], pair[1], "or"))
            family = "or"
    elif re.search(r"\bset\s+bit\b", text):
        index = find_bit_index(prompt)
        if index is not None:
            expected.add(set_bit(bitstrings[0], index, "1"))
            family = "set_bit"
            details = {"bit_index_from_right": index}
    elif re.search(r"\bclear\s+bit\b", text):
        index = find_bit_index(prompt)
        if index is not None:
            expected.add(set_bit(bitstrings[0], index, "0"))
            family = "clear_bit"
            details = {"bit_index_from_right": index}
    elif re.search(r"\btoggle\s+bit\b|\bflip\s+bit\b", text):
        index = find_bit_index(prompt)
        if index is not None:
            expected.add(toggle_bit(bitstrings[0], index))
            family = "toggle_bit"
            details = {"bit_index_from_right": index}
    elif re.search(r"\b(?:add|addition|sum|\+)\b", text):
        pair = first_same_length_pair(bitstrings)
        if pair is not None:
            width = max(len(pair[0]), len(pair[1]))
            total = int(pair[0], 2) + int(pair[1], 2)
            expected.add(format(total, "b").zfill(width))
            expected.add(format(total % (1 << width), f"0{width}b"))
            family = "binary_addition"
    elif re.search(r"\b(?:subtract|subtraction|minus|-)\b", text):
        pair = first_same_length_pair(bitstrings)
        if pair is not None:
            width = max(len(pair[0]), len(pair[1]))
            diff = int(pair[0], 2) - int(pair[1], 2)
            expected.add(format(diff % (1 << width), f"0{width}b"))
            family = "binary_subtraction"

    return OperationAnalysis(
        family=family,
        expected_bitstrings=tuple(sorted(expected)),
        input_bitstrings=tuple(bitstrings),
        details=details,
    )


def build_prompt_set(
    *,
    corpus_index: Path,
    corpus_dir: Path,
    tokenizer: Any,
    prompt_style: str = "eval_chat",
) -> tuple[list[BitPrompt], dict[str, Any]]:
    rows = read_jsonl(corpus_index)
    prompt_lookup = load_prompt_lookup(
        [
            corpus_index.parent / "train.csv",
            corpus_index.parent / "problems.jsonl",
            Path.cwd() / "train.csv",
            Path.cwd() / "problems.jsonl",
        ]
    )
    prompts: list[BitPrompt] = []
    seen_problem_ids: set[str] = set()
    skipped_duplicate = 0
    skipped_invalid_gold = 0
    skipped_missing_answer = 0
    prompt_sources: dict[str, int] = defaultdict(int)

    for row in rows:
        if not row.get("included", True):
            continue
        if row.get("category") != "bit_manipulation":
            continue
        problem_id = str(row.get("problem_id") or row.get("id") or "").strip()
        if not problem_id:
            continue
        if problem_id in seen_problem_ids:
            skipped_duplicate += 1
            continue
        answer = str(row.get("answer", "")).strip()
        if not answer:
            skipped_missing_answer += 1
            continue
        if not is_bitstring(answer):
            skipped_invalid_gold += 1
            continue

        prompt, source = first_prompt_text_from_row(row)
        if prompt is None and problem_id in prompt_lookup:
            prompt = prompt_lookup[problem_id].strip()
            source = "prompt_lookup"
        if prompt is None:
            segment = str(row.get("segment") or "synthetic.jsonl")
            segment_path = corpus_dir / problem_id / segment
            prompt = decode_masked_prompt(tokenizer, segment_path)
            source = "decoded_masked"

        seen_problem_ids.add(problem_id)
        prompt_sources[source] += 1
        raw_prompt = prompt.strip()
        user_content = build_user_content(raw_prompt)
        prompts.append(
            BitPrompt(
                problem_id=problem_id,
                raw_prompt=raw_prompt,
                user_content=user_content,
                wrapped_prompt=build_rl_prompt(
                    raw_prompt,
                    tokenizer,
                    prompt_style=prompt_style,
                ),
                answer=answer,
                prompt_source=source,
            )
        )

    if not prompts:
        raise ValueError(f"No valid bit_manipulation prompts built from {corpus_index}")
    diagnostics = {
        "index_rows": len(rows),
        "total_prompts": len(prompts),
        "skipped_duplicate_problem_ids": skipped_duplicate,
        "skipped_missing_answer": skipped_missing_answer,
        "skipped_invalid_gold_bitstring": skipped_invalid_gold,
        "prompt_sources": dict(sorted(prompt_sources.items())),
    }
    return prompts, diagnostics


def extract_boxed_answer(text: str) -> tuple[str, int]:
    matches = re.findall(BOXED_ANSWER_PATTERN, text)
    if not matches:
        return "", 0
    non_empty = [m.strip() for m in matches if m.strip()]
    if non_empty:
        return non_empty[-1], len(matches)
    return matches[-1].strip(), len(matches)


def extract_boxed_answers(text: str) -> list[str]:
    return [m.strip() for m in re.findall(BOXED_ANSWER_PATTERN, text)]


def has_repetition_loop(text: str, boxed_answers: Sequence[str]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    normalized_lines = [
        re.sub(r"\s+", " ", line.strip().lower())
        for line in text.splitlines()
        if len(line.strip()) >= 8
    ]
    line_counts = Counter(normalized_lines)
    repeated_lines = [line for line, count in line_counts.items() if count >= 2]
    if repeated_lines:
        reasons.append("repeated_near_identical_lines")
    box_counts = Counter(answer for answer in boxed_answers if answer)
    if any(count >= 2 for count in box_counts.values()):
        reasons.append("repeated_boxed_answer")
    return bool(reasons), reasons


def detect_wrong_result_claims(
    completion: str, analysis: OperationAnalysis
) -> list[str]:
    if analysis.family is None or not analysis.expected_bitstrings:
        return []
    wrong: list[str] = []
    allowed = set(analysis.expected_bitstrings) | set(analysis.input_bitstrings)
    family_tokens = set(analysis.family.split("_"))
    for line in completion.splitlines():
        lowered = line.lower()
        if not any(token in lowered for token in family_tokens):
            continue
        if not re.search(r"(?:=|->|=>|\bis\b|\bresult\b)", lowered):
            continue
        for bits in extract_bitstrings(line):
            if bits not in allowed and len(bits) in {len(v) for v in allowed}:
                wrong.append(bits)
    return wrong


def detect_contradictions(
    *,
    pred: str,
    gold: str,
    boxed_answers: Sequence[str],
    completion: str,
    analysis: OperationAnalysis,
) -> list[str]:
    reasons: list[str] = []
    if pred and is_bitstring(pred) and len(pred) != len(gold):
        reasons.append("wrong_length_final_box")
    unique_boxes = {answer for answer in boxed_answers if answer}
    if len(unique_boxes) > 1:
        reasons.append("different_boxed_answers")
    if (
        analysis.family == "not"
        and analysis.input_bitstrings
        and analysis.expected_bitstrings
        and is_bitstring(pred)
        and len(pred) == len(analysis.input_bitstrings[0])
        and pred not in analysis.expected_bitstrings
    ):
        source = analysis.input_bitstrings[0]
        unchanged = sum(a == b for a, b in zip(source, pred, strict=True))
        if unchanged > len(source) / 2:
            reasons.append("not_operation_left_bits_unchanged")
    wrong_claims = detect_wrong_result_claims(completion, analysis)
    if wrong_claims:
        reasons.append("wrong_parseable_intermediate_claim")
    return reasons


def intermediate_reward_for_completion(
    completion: str,
    analysis: OperationAnalysis,
    coefficient: float,
) -> tuple[float, list[str]]:
    if coefficient <= 0 or not analysis.expected_bitstrings:
        return 0.0, []
    response_bits = set(extract_bitstrings(completion))
    matched = sorted(set(analysis.expected_bitstrings) & response_bits)
    if not matched:
        return 0.0, []
    return coefficient * (len(matched) / len(analysis.expected_bitstrings)), matched


def score_completion(
    completion: str,
    gold: str,
    *,
    prompt: str = "",
    config: RewardConfig | None = None,
    hamming_reward_coef: float | None = None,
    format_reward: float | None = None,
) -> RewardInfo:
    if config is None:
        config = RewardConfig(
            hamming_reward_coef=0.0 if hamming_reward_coef is None else hamming_reward_coef,
            format_reward=0.0 if format_reward is None else format_reward,
            valid_box_reward=0.0,
            same_length_reward=0.0,
            intermediate_check_reward=0.0,
            self_correction_reward=0.0,
            multiple_box_penalty=0.0,
            invalid_bitstring_penalty=0.0,
            loop_penalty=0.0,
            contradiction_penalty=0.0,
        )
    pred, box_count = extract_boxed_answer(completion)
    boxed_answers = extract_boxed_answers(completion)
    has_box = box_count > 0
    multiple_box = box_count > 1
    no_box = not has_box
    pred_clean = pred.strip()
    gold_clean = gold.strip()
    exact = pred_clean == gold_clean
    invalid_final_bitstring = bool(pred_clean) and not is_bitstring(pred_clean)
    analysis = analyze_prompt_operation(prompt)
    valid_same_length = (
        is_bitstring(pred_clean)
        and is_bitstring(gold_clean)
        and len(pred_clean) == len(gold_clean)
    )
    valid_box_reward_applied = (
        config.valid_box_reward if not exact and has_box and is_bitstring(pred_clean) else 0.0
    )
    same_length_reward_applied = (
        config.same_length_reward
        if not exact and has_box and pred_clean and len(pred_clean) == len(gold_clean)
        else 0.0
    )
    format_reward_applied = config.format_reward if not exact and has_box else 0.0
    hamming_similarity: float | None = None
    hamming_reward = 0.0
    if not exact and valid_same_length and config.hamming_reward_coef > 0:
        distance = sum(a != b for a, b in zip(pred_clean, gold_clean, strict=True))
        hamming_similarity = 1.0 - distance / max(1, len(gold_clean))
        hamming_reward = config.hamming_reward_coef * hamming_similarity
    intermediate_reward, matched_intermediates = intermediate_reward_for_completion(
        completion, analysis, config.intermediate_check_reward
    )
    if exact:
        intermediate_reward = 0.0
        matched_intermediates = []
    self_correction_reward_applied = 0.0
    if exact and len(boxed_answers) > 1 and any(
        answer and answer != gold_clean for answer in boxed_answers[:-1]
    ):
        self_correction_reward_applied = config.self_correction_reward

    loop_detected, loop_reasons = has_repetition_loop(completion, boxed_answers)
    contradiction_reasons = detect_contradictions(
        pred=pred_clean,
        gold=gold_clean,
        boxed_answers=boxed_answers,
        completion=completion,
        analysis=analysis,
    )
    penalties: dict[str, float] = {}
    penalty_reasons: list[str] = []
    if multiple_box and config.multiple_box_penalty > 0:
        penalties["multiple_box_penalty"] = config.multiple_box_penalty
    if invalid_final_bitstring and config.invalid_bitstring_penalty > 0:
        penalties["invalid_bitstring_penalty"] = config.invalid_bitstring_penalty
    if loop_detected and config.loop_penalty > 0:
        penalties["loop_penalty"] = config.loop_penalty
        penalty_reasons.extend(loop_reasons)
    if contradiction_reasons and config.contradiction_penalty > 0:
        penalties["contradiction_penalty"] = config.contradiction_penalty
        penalty_reasons.extend(contradiction_reasons)

    base_exact_reward = 1.0 if exact else 0.0
    total_before_cap = (
        base_exact_reward
        + valid_box_reward_applied
        + same_length_reward_applied
        + format_reward_applied
        + hamming_reward
        + intermediate_reward
        + self_correction_reward_applied
        - sum(penalties.values())
    )
    if no_box or invalid_final_bitstring:
        reward = 0.0
    elif exact:
        reward = max(1.0, total_before_cap)
    else:
        reward = min(WRONG_REWARD_CAP, max(0.0, total_before_cap))
    return RewardInfo(
        reward=reward,
        pred=pred_clean,
        has_box=has_box,
        multiple_box=multiple_box,
        exact=exact,
        wrong=not exact,
        no_box=no_box,
        invalid_bitstring=invalid_final_bitstring,
        partial_reward=(not exact) and reward > 0,
        hamming_similarity=hamming_similarity,
        base_exact_reward=base_exact_reward,
        valid_box_reward_applied=valid_box_reward_applied,
        same_length_reward_applied=same_length_reward_applied,
        format_reward_applied=format_reward_applied,
        hamming_reward=hamming_reward,
        intermediate_reward=intermediate_reward,
        self_correction_reward_applied=self_correction_reward_applied,
        penalties=penalties,
        penalty_reasons=penalty_reasons,
        matched_intermediates=matched_intermediates,
        total_reward_before_cap=total_before_cap,
        total_reward_after_cap=reward,
        operation_family=analysis.family,
    )


def reward_debug_payload(
    *,
    record: RolloutRecord,
    step: int | None = None,
    sample_index: int | None = None,
) -> dict[str, Any]:
    payload = dict(record.reward_debug)
    payload.update(
        {
            "step": step,
            "sample_index": sample_index,
            "problem_id": record.problem_id,
            "prompt_id": record.problem_id,
            "raw_prompt": record.raw_prompt,
            "user_content": record.user_content,
            "wrapped_prompt": record.wrapped_prompt,
            "chat_prompt": record.wrapped_prompt,
            "gold": record.answer,
            "extracted_box": record.pred,
            "exact_correct": record.exact,
            "reward": record.reward,
            "no_box": record.no_box,
            "response": record.completion[:2000],
            "total_reward_after_cap": record.reward,
            "response_text": record.completion[:2000],
        }
    )
    return payload


def append_reward_debug_rows(path: Path, records: Sequence[RolloutRecord], *, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for sample_index, record in enumerate(records):
            f.write(
                json.dumps(
                    reward_debug_payload(record=record, step=step, sample_index=sample_index),
                    sort_keys=True,
                )
                + "\n"
            )


def save_adapter_zip(adapter_dir: Path, output_zip: Path) -> dict[str, Any]:
    missing = [name for name in OUTPUT_ADAPTER_FILES if not (adapter_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Adapter is missing files required for output zip: {missing}")
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in OUTPUT_ADAPTER_FILES:
            archive.write(adapter_dir / name, arcname=name)
    with zipfile.ZipFile(output_zip) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"CRC failure in {output_zip}: {bad}")
        members = sorted(archive.namelist())
    return {
        "path": str(output_zip),
        "bytes": output_zip.stat().st_size,
        "sha256": sha256_file(output_zip),
        "members": members,
    }


def copy_adapter_checkpoint(source_adapter_dir: Path, checkpoint_dir: Path, step: int) -> Path:
    target = checkpoint_dir / f"checkpoint-{step}"
    tmp = checkpoint_dir / f".tmp-checkpoint-{step}"
    if tmp.exists():
        shutil.rmtree(tmp)
    if target.exists():
        shutil.rmtree(target)
    tmp.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_ADAPTER_FILES:
        shutil.copy2(source_adapter_dir / name, tmp / name)
    readme = source_adapter_dir / "README.md"
    if readme.is_file():
        shutil.copy2(readme, tmp / "README.md")
    tmp.rename(target)
    return target


def enforce_checkpoint_limit(checkpoint_dir: Path, save_total_limit: int) -> None:
    if save_total_limit <= 0:
        return
    checkpoints = sorted(
        [p for p in checkpoint_dir.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    for old in checkpoints[:-save_total_limit]:
        shutil.rmtree(old)


def load_tokenizer(base_model: Path) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(base_model),
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_trainable_model(base_model: Path, adapter_dir: Path) -> Any:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    try:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            str(base_model),
            quantization_config=quant,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
        )
    except Exception as exc:
        log(f"4-bit load failed ({exc}); falling back to bf16 auto map")
        base = AutoModelForCausalLM.from_pretrained(
            str(base_model),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
        )
    base.config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()

    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    model.config.use_cache = False
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            parameter.requires_grad = False
    return model


def model_input_device(model: Any) -> Any:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def generate_one_completion(
    *,
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, list[int], list[int]]:
    import torch

    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    prompt_ids = [int(x) for x in encoded["input_ids"][0].tolist()]
    device = model_input_device(model)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_kwargs.update(
            {
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
            }
        )
    else:
        generation_kwargs["do_sample"] = False
    with torch.no_grad():
        output = model.generate(**encoded, **generation_kwargs)
    output_ids = [int(x) for x in output[0].tolist()]
    completion_ids = output_ids[len(prompt_ids) :]
    completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
    return completion, prompt_ids, completion_ids


def sample_rollouts(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[BitPrompt],
    rng: random.Random,
    prompts_per_step: int,
    samples_per_prompt: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    reward_config: RewardConfig,
) -> list[RolloutRecord]:
    chosen = rng.sample(list(prompts), k=min(prompts_per_step, len(prompts)))
    records: list[RolloutRecord] = []
    for prompt in chosen:
        group: list[RolloutRecord] = []
        for _ in range(samples_per_prompt):
            completion, prompt_ids, completion_ids = generate_one_completion(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt.wrapped_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            reward_info = score_completion(
                completion,
                prompt.answer,
                prompt=prompt.raw_prompt,
                config=reward_config,
            )
            reward_debug = {
                "prompt_id": prompt.problem_id,
                "problem_id": prompt.problem_id,
                "raw_prompt": prompt.raw_prompt,
                "user_content": prompt.user_content,
                "wrapped_prompt": prompt.wrapped_prompt,
                "chat_prompt": prompt.wrapped_prompt,
                "gold": prompt.answer,
                "extracted_box": reward_info.pred,
                "exact_correct": reward_info.exact,
                "reward": reward_info.reward,
                "no_box": reward_info.no_box,
                "base_exact_reward": reward_info.base_exact_reward,
                "valid_box_reward_applied": reward_info.valid_box_reward_applied,
                "same_length_reward_applied": reward_info.same_length_reward_applied,
                "format_reward_applied": reward_info.format_reward_applied,
                "hamming_similarity": reward_info.hamming_similarity,
                "hamming_reward": reward_info.hamming_reward,
                "intermediate_reward": reward_info.intermediate_reward,
                "self_correction_reward": reward_info.self_correction_reward_applied,
                "penalties": reward_info.penalties,
                "penalty_reasons": reward_info.penalty_reasons,
                "matched_intermediates": reward_info.matched_intermediates,
                "operation_family": reward_info.operation_family,
                "total_reward_before_cap": reward_info.total_reward_before_cap,
                "total_reward_after_cap": reward_info.total_reward_after_cap,
                "response": completion[:2000],
                "response_text": completion[:2000],
            }
            group.append(
                RolloutRecord(
                    problem_id=prompt.problem_id,
                    raw_prompt=prompt.raw_prompt,
                    user_content=prompt.user_content,
                    wrapped_prompt=prompt.wrapped_prompt,
                    answer=prompt.answer,
                    completion=completion,
                    prompt_token_ids=prompt_ids,
                    completion_token_ids=completion_ids,
                    reward=reward_info.reward,
                    advantage=0.0,
                    pred=reward_info.pred,
                    has_box=reward_info.has_box,
                    multiple_box=reward_info.multiple_box,
                    exact=reward_info.exact,
                    no_box=reward_info.no_box,
                    invalid_bitstring=reward_info.invalid_bitstring,
                    partial_reward=reward_info.partial_reward,
                    hamming_similarity=reward_info.hamming_similarity,
                    reward_debug=reward_debug,
                )
            )
        mean_reward = sum(r.reward for r in group) / max(1, len(group))
        for record in group:
            record.advantage = record.reward - mean_reward
        records.extend(group)
    return records


def train_on_rollouts(
    *,
    model: Any,
    records: Sequence[RolloutRecord],
    learning_rate: float,
) -> dict[str, Any]:
    import torch
    from torch.optim import AdamW

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
    optimizer.zero_grad(set_to_none=True)

    losses: list[float] = []
    completion_token_counts: list[int] = []
    skipped_empty_completion = 0
    total_completion_tokens = 0
    objective_terms: list[Any] = []

    for record in records:
        if not record.completion_token_ids:
            skipped_empty_completion += 1
            continue
        input_ids = record.prompt_token_ids + record.completion_token_ids
        labels = [-100] * len(record.prompt_token_ids) + record.completion_token_ids
        if len(input_ids) < 2 or not any(label != -100 for label in labels[1:]):
            skipped_empty_completion += 1
            continue
        device = model_input_device(model)
        ids = torch.tensor([input_ids], device=device)
        lab = torch.tensor([labels], device=device)
        attn = torch.ones_like(ids)
        out = model(input_ids=ids, attention_mask=attn, labels=None)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = lab[:, 1:].contiguous()
        mask_bool = shift_labels != -100
        safe_labels = shift_labels.masked_fill(~mask_bool, 0)
        logp_all = torch.log_softmax(shift_logits.float(), dim=-1)
        token_logp = logp_all.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)
        mask = mask_bool.float()
        n_tokens = int(mask.sum().item())
        if n_tokens == 0:
            skipped_empty_completion += 1
            continue
        mean_completion_logp = (token_logp * mask).sum() / mask.sum().clamp_min(1.0)
        advantage = torch.tensor(float(record.advantage), device=device)
        objective_terms.append(advantage.detach() * mean_completion_logp)
        completion_token_counts.append(n_tokens)
        total_completion_tokens += n_tokens

    if not objective_terms:
        return {
            "loss": 0.0,
            "skipped_empty_completion": skipped_empty_completion,
            "completion_tokens": total_completion_tokens,
            "completion_token_counts": completion_token_counts,
            "updated": False,
            "grad_norm": 0.0,
        }

    loss = -torch.stack(objective_terms).mean()
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().item())
    optimizer.step()
    losses.append(float(loss.detach().item()))
    return {
        "loss": sum(losses) / len(losses),
        "skipped_empty_completion": skipped_empty_completion,
        "completion_tokens": total_completion_tokens,
        "completion_token_counts": completion_token_counts,
        "updated": True,
        "grad_norm": grad_norm,
    }


def rollout_stats(records: Sequence[RolloutRecord]) -> dict[str, Any]:
    rewards = [r.reward for r in records]
    completion_lengths = [len(r.completion_token_ids) for r in records]
    wrong = [r for r in records if not r.exact]
    component_names = (
        "valid_box_reward_applied",
        "same_length_reward_applied",
        "hamming_reward",
        "intermediate_reward",
        "self_correction_reward",
    )
    component_means = {
        f"mean_{name}": (
            sum(float(r.reward_debug.get(name, 0.0)) for r in records) / len(records)
            if records
            else 0.0
        )
        for name in component_names
    }
    return {
        "rollouts": len(records),
        "mean_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "shaped_reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "exact_accuracy": sum(1 for r in records if r.exact) / len(records) if records else 0.0,
        "box_rate": sum(1 for r in records if not r.no_box) / len(records) if records else 0.0,
        "exact_count": sum(1 for r in records if r.exact),
        "no_box_count": sum(1 for r in records if r.no_box),
        "multiple_box_count": sum(1 for r in records if r.multiple_box),
        "wrong_count": len(wrong),
        "invalid_bitstring_count": sum(1 for r in records if r.invalid_bitstring),
        "partial_reward_count": sum(1 for r in records if r.partial_reward),
        "avg_completion_length": (
            sum(completion_lengths) / len(completion_lengths) if completion_lengths else 0.0
        ),
        "mean_advantage": (
            sum(r.advantage for r in records) / len(records) if records else 0.0
        ),
        "nonzero_advantages": sum(1 for r in records if abs(r.advantage) > 1e-8),
        **component_means,
    }


def write_final_adapter(model: Any, output_dir: Path) -> Path:
    tmp = output_dir.with_name(output_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp), safe_serialization=True)
    tmp.rename(output_dir)
    return output_dir


def reward_config_from_args(args: argparse.Namespace) -> RewardConfig:
    return RewardConfig(
        format_reward=args.format_reward,
        valid_box_reward=args.valid_box_reward,
        same_length_reward=args.same_length_reward,
        hamming_reward_coef=args.hamming_reward_coef,
        intermediate_check_reward=args.intermediate_check_reward,
        self_correction_reward=args.self_correction_reward,
        multiple_box_penalty=args.multiple_box_penalty,
        invalid_bitstring_penalty=args.invalid_bitstring_penalty,
        loop_penalty=args.loop_penalty,
        contradiction_penalty=args.contradiction_penalty,
    )


def first_str_value(row: dict[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ""


def trace_completion_text(row: dict[str, Any]) -> str:
    return first_str_value(
        row,
        (
            "completion",
            "response",
            "generated",
            "generated_text",
            "trace",
            "text",
            "output",
        ),
    )


def trace_gold_answer(row: dict[str, Any]) -> str:
    return first_str_value(row, ("answer", "gold", "gold_answer", "target", "expected")).strip()


def trace_prompt_text(row: dict[str, Any]) -> str:
    return first_str_value(row, ("prompt", "question", "problem", "problem_text")).strip()


def trace_problem_id(row: dict[str, Any], fallback: str) -> str:
    value = row.get("problem_id") or row.get("prompt_id") or row.get("id")
    return str(value) if value is not None else fallback


def analyze_trace_files(paths: Sequence[Path], config: RewardConfig) -> dict[str, Any]:
    counters: Counter[str] = Counter()
    wrong_answers: Counter[str] = Counter()
    operation_families: Counter[str] = Counter()
    hamming_distances: list[int] = []
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total = 0

    for path in paths:
        for row_index, row in enumerate(read_jsonl(path), 1):
            total += 1
            completion = trace_completion_text(row)
            gold = trace_gold_answer(row)
            prompt = trace_prompt_text(row)
            problem_id = trace_problem_id(row, f"{path.name}:{row_index}")
            if not completion:
                counters["missing_completion"] += 1
                continue
            if not gold:
                counters["missing_gold"] += 1
                continue

            info = score_completion(completion, gold, prompt=prompt, config=config)
            analysis = analyze_prompt_operation(prompt)
            if analysis.family is not None:
                operation_families[analysis.family] += 1
            if info.no_box:
                counters["no_box"] += 1
            if info.multiple_box:
                counters["multiple_box"] += 1
            if info.invalid_bitstring:
                counters["invalid_bitstring"] += 1
            if info.pred and is_bitstring(info.pred) and len(info.pred) != len(gold):
                counters["wrong_length"] += 1
            if info.penalties.get("loop_penalty"):
                counters["loop"] += 1
            if not info.exact:
                counters["wrong"] += 1
                wrong_answers[info.pred or "<no_box>"] += 1
                if is_bitstring(info.pred) and len(info.pred) == len(gold):
                    distance = sum(a != b for a, b in zip(info.pred, gold, strict=True))
                    hamming_distances.append(distance)
            else:
                counters["exact"] += 1

            caught_by: list[str] = []
            if info.valid_box_reward_applied:
                caught_by.append("valid_box_reward")
            if info.same_length_reward_applied:
                caught_by.append("same_length_reward")
            if info.hamming_reward:
                caught_by.append("hamming_reward")
            if info.intermediate_reward:
                caught_by.append("intermediate_check_reward")
            if info.penalties:
                caught_by.extend(info.penalties)
            for component in caught_by:
                if len(examples[component]) >= 5:
                    continue
                examples[component].append(
                    {
                        "problem_id": problem_id,
                        "gold": gold,
                        "extracted_box": info.pred,
                        "exact": info.exact,
                        "operation_family": info.operation_family,
                        "reward": info.reward,
                        "penalties": info.penalties,
                        "response_preview": completion[:600],
                    }
                )

    denom = max(1, total - counters["missing_completion"] - counters["missing_gold"])
    avg_hamming = sum(hamming_distances) / len(hamming_distances) if hamming_distances else None
    return {
        "created_at": now_ts(),
        "trace_files": [str(path) for path in paths],
        "total_rows": total,
        "scored_rows": denom,
        "counts": dict(sorted(counters.items())),
        "rates": {
            "no_box_rate": counters["no_box"] / denom,
            "multiple_box_rate": counters["multiple_box"] / denom,
            "invalid_bitstring_rate": counters["invalid_bitstring"] / denom,
            "wrong_length_rate": counters["wrong_length"] / denom,
            "repeated_line_or_loop_rate": counters["loop"] / denom,
            "exact_rate": counters["exact"] / denom,
        },
        "average_hamming_distance_wrong_same_length": avg_hamming,
        "wrong_same_length_count": len(hamming_distances),
        "common_wrong_answer_patterns": wrong_answers.most_common(20),
        "operation_families": operation_families.most_common(),
        "examples_by_reward_component": dict(examples),
    }


def analyze_traces(args: argparse.Namespace) -> int:
    paths = list(args.analyze_traces or [])
    if not paths:
        raise ValueError("--analyze-traces requires at least one JSONL file")
    for path in paths:
        require_path(path, kind="file")
    report = analyze_trace_files(paths, reward_config_from_args(args))
    json_dump(args.diagnostics_json, report)
    log(
        "trace analysis: "
        f"rows={report['total_rows']} scored={report['scored_rows']} "
        f"exact_rate={report['rates']['exact_rate']:.4f} "
        f"no_box_rate={report['rates']['no_box_rate']:.4f}"
    )
    log(f"Wrote trace reward report: {args.diagnostics_json}")
    return 0


def dry_run(args: argparse.Namespace) -> int:
    require_path(args.base_model, kind="dir")
    require_path(args.corpus_index, kind="file")
    require_path(args.corpus_dir, kind="dir")
    if args.adapter_zip is not None:
        require_path(args.adapter_zip, kind="exists")
    tokenizer = load_tokenizer(args.base_model)
    prompts, data_diag = build_prompt_set(
        corpus_index=args.corpus_index,
        corpus_dir=args.corpus_dir,
        tokenizer=tokenizer,
        prompt_style=args.prompt_style,
    )
    log(f"DRY RUN: bit prompts={len(prompts)}")
    for index, prompt in enumerate(prompts[:3], 1):
        raw_preview = prompt.raw_prompt.replace("\n", " ")[:300]
        user_preview = prompt.user_content.replace("\n", " ")[:300]
        wrapped_preview = prompt.wrapped_prompt.replace("\n", " ")[:300]
        log(
            f"sample {index}: problem_id={prompt.problem_id} answer={prompt.answer} "
            f"source={prompt.prompt_source} raw_prompt={raw_preview!r} "
            f"user_content={user_preview!r} wrapped_prompt={wrapped_preview!r}"
        )
    diagnostics = {
        "created_at": now_ts(),
        "dry_run": True,
        "base_model": str(args.base_model),
        "adapter_zip": str(args.adapter_zip) if args.adapter_zip is not None else None,
        "corpus_index": str(args.corpus_index),
        "corpus_dir": str(args.corpus_dir),
        **data_diag,
        "max_steps": args.max_steps,
        "prompts_per_step": args.prompts_per_step,
        "samples_per_prompt": args.samples_per_prompt,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "kl_coef": args.kl_coef,
        "format_reward": args.format_reward,
        "valid_box_reward": args.valid_box_reward,
        "same_length_reward": args.same_length_reward,
        "hamming_reward_coef": args.hamming_reward_coef,
        "intermediate_check_reward": args.intermediate_check_reward,
        "self_correction_reward": args.self_correction_reward,
        "multiple_box_penalty": args.multiple_box_penalty,
        "invalid_bitstring_penalty": args.invalid_bitstring_penalty,
        "loop_penalty": args.loop_penalty,
        "contradiction_penalty": args.contradiction_penalty,
        "prompt_style": args.prompt_style,
        "sample_prompts": [
            {
                "problem_id": prompt.problem_id,
                "gold": prompt.answer,
                "raw_prompt": prompt.raw_prompt,
                "user_content": prompt.user_content,
                "wrapped_prompt": prompt.wrapped_prompt,
                "chat_prompt": prompt.wrapped_prompt,
                "prompt_source": prompt.prompt_source,
            }
            for prompt in prompts[:3]
        ],
    }
    json_dump(args.diagnostics_json, diagnostics)
    log(f"DRY RUN: wrote diagnostics JSON: {args.diagnostics_json}")
    return 0


def train(args: argparse.Namespace) -> int:
    require_path(args.base_model, kind="dir")
    require_path(args.adapter_zip, kind="exists")
    require_path(args.corpus_index, kind="file")
    require_path(args.corpus_dir, kind="dir")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.base_model)
    prompts, data_diag = build_prompt_set(
        corpus_index=args.corpus_index,
        corpus_dir=args.corpus_dir,
        tokenizer=tokenizer,
        prompt_style=args.prompt_style,
    )
    log(f"Loaded {len(prompts)} bit prompts")

    diagnostics: dict[str, Any] = {
        "created_at": now_ts(),
        "dry_run": False,
        "base_model": str(args.base_model),
        "adapter_zip": str(args.adapter_zip),
        "corpus_index": str(args.corpus_index),
        "corpus_dir": str(args.corpus_dir),
        **data_diag,
        "max_steps": args.max_steps,
        "prompts_per_step": args.prompts_per_step,
        "samples_per_prompt": args.samples_per_prompt,
        "max_new_tokens": args.max_new_tokens,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "kl_coef": args.kl_coef,
        "format_reward": args.format_reward,
        "valid_box_reward": args.valid_box_reward,
        "same_length_reward": args.same_length_reward,
        "hamming_reward_coef": args.hamming_reward_coef,
        "intermediate_check_reward": args.intermediate_check_reward,
        "self_correction_reward": args.self_correction_reward,
        "multiple_box_penalty": args.multiple_box_penalty,
        "invalid_bitstring_penalty": args.invalid_bitstring_penalty,
        "loop_penalty": args.loop_penalty,
        "contradiction_penalty": args.contradiction_penalty,
        "reward_debug_jsonl": (
            str(args.reward_debug_jsonl) if args.reward_debug_jsonl is not None else None
        ),
        "prompt_style": args.prompt_style,
        "smoke_rollout_only": args.smoke_rollout_only,
        "kl_status": (
            "disabled_kl_coef_0"
            if args.kl_coef == 0
            else "disabled_memory_safe_no_reference_model"
        ),
        "checkpoints": [],
        "steps": [],
    }
    if args.kl_coef > 0:
        log(
            "KL penalty requested, but this memory-safe trainer does not load a "
            "second 30B reference model; proceeding with KL disabled."
        )

    extract_root = args.output_dir.parent
    with resolved_adapter_dir(args.adapter_zip, extract_root) as adapter_dir:
        model = load_trainable_model(args.base_model, adapter_dir)
        rng = random.Random(args.seed)
        reward_config = reward_config_from_args(args)
        if args.reward_debug_jsonl is not None and args.reward_debug_jsonl.exists():
            args.reward_debug_jsonl.unlink()

        if args.smoke_rollout_only:
            smoke_max_new_tokens = max(args.max_new_tokens, 1024)
            records = sample_rollouts(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                rng=rng,
                prompts_per_step=args.prompts_per_step,
                samples_per_prompt=args.samples_per_prompt,
                max_new_tokens=smoke_max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                reward_config=reward_config,
            )
            stats = rollout_stats(records)
            if args.reward_debug_jsonl is not None:
                append_reward_debug_rows(args.reward_debug_jsonl, records, step=0)
            diagnostics["smoke_rollout"] = stats
            diagnostics["smoke_rollout_generation"] = {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_new_tokens": smoke_max_new_tokens,
                "prompt_style": args.prompt_style,
            }
            diagnostics["smoke_rollout_debug_preview"] = [
                reward_debug_payload(record=record, step=0, sample_index=index)
                for index, record in enumerate(records[:3])
            ]
            diagnostics["completed_at"] = now_ts()
            json_dump(args.diagnostics_json, diagnostics)
            log(
                "SMOKE ROLLOUT: "
                f"box_rate={stats['box_rate']:.4f} "
                f"exact_rate={stats['exact_accuracy']:.4f} "
                f"shaped_reward={stats['shaped_reward_mean']:.4f} "
                f"rollouts={stats['rollouts']}"
            )
            log("SMOKE ROLLOUT: no optimizer step was run.")
            return 0

        for step in range(1, args.max_steps + 1):
            started = time.time()
            records = sample_rollouts(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                rng=rng,
                prompts_per_step=args.prompts_per_step,
                samples_per_prompt=args.samples_per_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                reward_config=reward_config,
            )
            if args.reward_debug_jsonl is not None:
                append_reward_debug_rows(args.reward_debug_jsonl, records, step=step)
            stats = rollout_stats(records)
            train_stats = train_on_rollouts(
                model=model,
                records=records,
                learning_rate=args.learning_rate,
            )
            step_diag = {
                "step": step,
                "elapsed_seconds": round(time.time() - started, 3),
                **stats,
                **{f"train_{key}": value for key, value in train_stats.items()},
                "reward_debug_preview": [
                    reward_debug_payload(record=record, step=step, sample_index=index)
                    for index, record in enumerate(records[:3])
                ],
            }
            diagnostics["steps"].append(step_diag)
            log(
                "step "
                f"{step}/{args.max_steps}: shaped_reward={stats['shaped_reward_mean']:.4f} "
                f"box={stats['box_rate']:.4f} "
                f"exact={stats['exact_accuracy']:.4f} "
                f"no_box={stats['no_box_count']} wrong={stats['wrong_count']} "
                f"partial={stats['partial_reward_count']} "
                f"avg_len={stats['avg_completion_length']:.1f}"
            )

            if args.save_steps > 0 and (step % args.save_steps == 0 or step == args.max_steps):
                with tempfile.TemporaryDirectory(
                    prefix=f"bit_rl_step_{step}_", dir=str(args.checkpoint_dir)
                ) as tmp:
                    tmp_adapter = Path(tmp) / "adapter"
                    model.save_pretrained(str(tmp_adapter), safe_serialization=True)
                    checkpoint = copy_adapter_checkpoint(tmp_adapter, args.checkpoint_dir, step)
                enforce_checkpoint_limit(args.checkpoint_dir, args.save_total_limit)
                checkpoint_entry = {
                    "step": step,
                    "path": str(checkpoint),
                    "files": sorted(p.name for p in checkpoint.iterdir() if p.is_file()),
                }
                diagnostics["checkpoints"].append(checkpoint_entry)
                log(f"saved checkpoint-{step}: {checkpoint}")

            json_dump(args.diagnostics_json, diagnostics)

        final_adapter = write_final_adapter(model, args.output_dir)
        zip_info = save_adapter_zip(final_adapter, args.output_zip)
        diagnostics["final_adapter_dir"] = str(final_adapter)
        diagnostics["final_output_zip"] = zip_info
        diagnostics["completed_at"] = now_ts()
        json_dump(args.diagnostics_json, diagnostics)
        log(f"Final adapter dir: {final_adapter}")
        log(
            f"Final output zip: {args.output_zip} "
            f"sha256={zip_info['sha256']} bytes={zip_info['bytes']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL_PATH)
    parser.add_argument("--adapter-zip", type=Path, required=False)
    parser.add_argument("--corpus-index", type=Path, default=DEFAULT_CORPUS_INDEX)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_OUTPUT_ZIP)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--diagnostics-json", type=Path, default=DEFAULT_DIAGNOSTICS_JSON)
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default="eval_chat")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--samples-per-prompt", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--kl-coef", type=float, default=0.0)
    parser.add_argument("--format-reward", type=float, default=0.0)
    parser.add_argument("--valid-box-reward", type=float, default=DEFAULT_VALID_BOX_REWARD)
    parser.add_argument("--same-length-reward", type=float, default=DEFAULT_SAME_LENGTH_REWARD)
    parser.add_argument("--hamming-reward-coef", type=float, default=DEFAULT_HAMMING_REWARD_COEF)
    parser.add_argument(
        "--intermediate-check-reward",
        type=float,
        default=DEFAULT_INTERMEDIATE_CHECK_REWARD,
    )
    parser.add_argument(
        "--self-correction-reward",
        type=float,
        default=DEFAULT_SELF_CORRECTION_REWARD,
    )
    parser.add_argument(
        "--multiple-box-penalty",
        type=float,
        default=DEFAULT_MULTIPLE_BOX_PENALTY,
    )
    parser.add_argument(
        "--invalid-bitstring-penalty",
        type=float,
        default=DEFAULT_INVALID_BITSTRING_PENALTY,
    )
    parser.add_argument("--loop-penalty", type=float, default=DEFAULT_LOOP_PENALTY)
    parser.add_argument(
        "--contradiction-penalty",
        type=float,
        default=DEFAULT_CONTRADICTION_PENALTY,
    )
    parser.add_argument("--reward-debug-jsonl", type=Path, default=None)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument(
        "--smoke-rollout-only",
        action="store_true",
        help=(
            "Sample one rollout batch, print box/exact rates, write diagnostics, "
            "and exit before training."
        ),
    )
    parser.add_argument(
        "--analyze-traces",
        nargs="+",
        type=Path,
        default=None,
        metavar="TRACE_JSONL",
        help="Analyze existing trace JSONL files and write a deterministic reward report.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if args.prompts_per_step < 1:
        raise ValueError("--prompts-per-step must be >= 1")
    if args.samples_per_prompt < 1:
        raise ValueError("--samples-per-prompt must be >= 1")
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1")
    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")
    if args.kl_coef < 0:
        raise ValueError("--kl-coef must be nonnegative")
    if args.format_reward < 0:
        raise ValueError("--format-reward must be nonnegative")
    if args.valid_box_reward < 0:
        raise ValueError("--valid-box-reward must be nonnegative")
    if args.same_length_reward < 0:
        raise ValueError("--same-length-reward must be nonnegative")
    if args.hamming_reward_coef < 0:
        raise ValueError("--hamming-reward-coef must be nonnegative")
    if args.intermediate_check_reward < 0:
        raise ValueError("--intermediate-check-reward must be nonnegative")
    if args.self_correction_reward < 0:
        raise ValueError("--self-correction-reward must be nonnegative")
    if args.multiple_box_penalty < 0:
        raise ValueError("--multiple-box-penalty must be nonnegative")
    if args.invalid_bitstring_penalty < 0:
        raise ValueError("--invalid-bitstring-penalty must be nonnegative")
    if args.loop_penalty < 0:
        raise ValueError("--loop-penalty must be nonnegative")
    if args.contradiction_penalty < 0:
        raise ValueError("--contradiction-penalty must be nonnegative")
    if args.save_steps < 0:
        raise ValueError("--save-steps must be nonnegative")
    if args.save_total_limit < 0:
        raise ValueError("--save-total-limit must be nonnegative")
    if args.analyze_traces is None and not args.dry_run and args.adapter_zip is None:
        raise ValueError("--adapter-zip is required unless --dry-run is set")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    for attr in (
        "base_model",
        "adapter_zip",
        "corpus_index",
        "corpus_dir",
        "output_dir",
        "output_zip",
        "checkpoint_dir",
        "diagnostics_json",
        "reward_debug_jsonl",
    ):
        value = getattr(args, attr)
        if value is not None:
            setattr(args, attr, value.expanduser())
    if args.analyze_traces is not None:
        args.analyze_traces = [path.expanduser() for path in args.analyze_traces]
    validate_args(args)
    if args.analyze_traces is not None:
        return analyze_traces(args)
    if args.dry_run:
        return dry_run(args)
    return train(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("Interrupted; exiting cleanly.")
        raise SystemExit(130)
