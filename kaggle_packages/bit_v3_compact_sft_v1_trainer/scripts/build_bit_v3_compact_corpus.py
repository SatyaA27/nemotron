#!/usr/bin/env python3
"""Build the bit_v3_compact_sft_v1 SFT corpus.

This is a local packaging script, not a trainer. It produces:

* corpus.jsonl
* corpus/<problem_id>/synthetic.jsonl
* data_candidate_pools/bit_v3_compact_sft_v1/{accepted,rejected,manifest}.jsonl
* selection_report.json

The bit rows are solved blind with the v3 bit reasoner from this checkout.
Replay rows are copied read-only from the proven diverse SFT replay package.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVAL_DIR = PACKAGE_ROOT / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_contract import load_frozen_canary  # noqa: E402
from reasoners.bit_manipulation import reasoning_bit_manipulation  # noqa: E402
from reasoners.store_types import Problem  # noqa: E402
from reasoning import extract_answer  # noqa: E402

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
PRESET = "bit_v3_compact_sft_v1"
SOURCE_BRANCH = "reasoner-v3-improvements"
SELECTION_SEED = 20260612
MAX_SELECTED_TOKENS = 4096
BIT_ROWS = 800
REPLAY_ROWS = 800
GRAVITY_FLOOR = 80
PREFIX_STEPS = (12, 24, 36, 48, 60)
REPLAY_SOURCE_DEFAULT = Path(
    "/Users/satya_anandh/Developer/nemotron-mythos-data/"
    "kaggle_packages/diverse_reasoning_sft_v1_trainer"
)
REPLAY_ALIAS: dict[str, str] = {
    "gravity": "physics_gravity",
    "cipher": "text_cipher",
    "numeral": "roman_numeral",
}
REPLAY_CATEGORIES = (
    "gravity",
    "cipher",
    "unit_conversion",
    "numeral",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "cryptarithm_deduce",
    "cryptarithm_guess",
)


@dataclass(frozen=True)
class BuiltRow:
    problem_id: str
    category: str
    answer: str
    masked_token_count: int
    unmasked_token_count: int
    token_count: int
    segment: str = "synthetic.jsonl"
    source_kind: str = "replay"
    generator_family: str | None = None
    inferred_rule: str | None = None
    reasoner_version: str | None = None
    source_branch: str | None = None
    source_commit: str | None = None
    blind_answer: str | None = None
    verification_result: str | None = None
    trace_token_count: int | None = None
    final_packaged_token_count: int | None = None
    answer_anchoring_used: bool = False
    legacy_bit_trace: bool = False
    heldout_overlap: bool = False
    normalized_prompt: str | None = None

    def to_index(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "problem_id": self.problem_id,
            "segment": self.segment,
            "category": self.category,
            "masked_token_count": self.masked_token_count,
            "unmasked_token_count": self.unmasked_token_count,
            "token_count": self.token_count,
            "answer": self.answer,
            "included": True,
            "source_kind": self.source_kind,
        }
        optional = {
            "generator_family": self.generator_family,
            "inferred_rule": self.inferred_rule,
            "reasoner_version": self.reasoner_version,
            "source_branch": self.source_branch,
            "source_commit": self.source_commit,
            "blind_answer": self.blind_answer,
            "verification_result": self.verification_result,
            "trace_token_count": self.trace_token_count,
            "final_packaged_token_count": self.final_packaged_token_count,
            "answer_anchoring_used": self.answer_anchoring_used,
            "legacy_bit_trace": self.legacy_bit_trace,
            "heldout_overlap": self.heldout_overlap,
            "normalized_prompt": self.normalized_prompt,
        }
        payload.update({k: v for k, v in optional.items() if v is not None})
        return payload


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def build_segments(tokens: list[int], mask: list[int]) -> list[dict[str, Any]]:
    if len(tokens) != len(mask):
        raise ValueError("token/mask length mismatch")
    segments: list[dict[str, Any]] = []
    start = 0
    current = "unmasked" if mask[0] else "masked"
    for index in range(1, len(tokens)):
        kind = "unmasked" if mask[index] else "masked"
        if kind != current:
            segments.append(
                {"type": current, "pos": start, "tokens": tokens[start:index]}
            )
            start = index
            current = kind
    segments.append({"type": current, "pos": start, "tokens": tokens[start:]})
    return segments


def write_segments(
    corpus_dir: Path, row: BuiltRow, segments: Sequence[dict[str, Any]]
) -> None:
    out_dir = corpus_dir / row.problem_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / row.segment, segments)


def load_train_prompts() -> tuple[dict[str, str], dict[str, str]]:
    prompts: dict[str, str] = {}
    answers: dict[str, str] = {}
    with (ROOT / "train.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts[row["id"]] = row["prompt"]
            answers[row["id"]] = row["answer"]
    return prompts, answers


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_heldout_prompts(package_root: Path = PACKAGE_ROOT) -> set[str]:
    _, rows, _ = load_frozen_canary(package_root)
    return {normalize_prompt(str(row["prompt"])) for row in rows}


def load_tokenizers():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    raw_tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    try:
        chat_tokenizer = AutoTokenizer.from_pretrained(
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception:
        chat_tokenizer = None
    return raw_tokenizer, chat_tokenizer


def tokenize_prompt(prompt: str, raw_tokenizer: Any, chat_tokenizer: Any) -> list[int]:
    if chat_tokenizer is not None:
        return list(
            chat_tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt + PROMPT_SUFFIX}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
    wrapped = (
        "<|im_start|>user\n"
        f"{prompt}{PROMPT_SUFFIX}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    return list(raw_tokenizer.encode(wrapped, add_special_tokens=False).ids)


def tokenize_completion(text: str, raw_tokenizer: Any) -> list[int]:
    return list(raw_tokenizer.encode(text, add_special_tokens=False).ids)


def sanitize_trace(trace: str) -> str:
    lines: list[str] = []
    for raw_line in trace.splitlines():
        line = raw_line.rstrip()
        if "I will put my final answer inside \\boxed{}" in line:
            continue
        if "✓" in line:
            line = line.replace("✓", "OK")
        if "✗" in line:
            line = line.replace("✗", "FAIL")
        lines.append(line)
    return "\n".join(lines).strip()


def boxed_answers(text: str) -> list[str]:
    return re.findall(r"\\boxed\{([^}]*)\}", text)


def prompt_from_problem(problem: Problem) -> str:
    examples = "\n".join(
        f"{example.input_value} -> {example.output_value}"
        for example in problem.examples
    )
    return (
        "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit "
        "binary numbers. The transformation involves operations like bit shifts, "
        "rotations, XOR, AND, OR, NOT, and possibly majority or choice functions.\n\n"
        "Here are some examples of input -> output:\n"
        f"{examples}\n\n"
        f"Now, determine the output for: {problem.question}"
    )


def infer_rule(trace: str) -> str:
    for line in trace.splitlines():
        if line.startswith("Rule: "):
            return line.removeprefix("Rule: ").strip()
    return "unknown"


def load_bit_problems(
    prompts: dict[str, str], answers: dict[str, str]
) -> list[Problem]:
    problems: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        rows = load_jsonl(path)
        if not rows or rows[0].get("category") != "bit_manipulation":
            continue
        payload = rows[0]
        problem = Problem.from_payload(payload)
        problem.prompt = prompts.get(problem.id) or prompt_from_problem(problem)
        problem.answer = answers.get(problem.id, problem.answer)
        problems.append(problem)
    return problems


def build_bit_candidates(
    *,
    raw_tokenizer: Any,
    chat_tokenizer: Any,
    heldout_prompts: set[str],
    source_branch: str,
    source_commit: str,
) -> tuple[
    list[tuple[BuiltRow, list[dict[str, Any]], dict[str, Any]]],
    list[dict[str, Any]],
    Counter[str],
]:
    prompts, answers = load_train_prompts()
    accepted: list[tuple[BuiltRow, list[dict[str, Any]], dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    reject_counts: Counter[str] = Counter()
    seen_prompts: set[str] = set()
    seen_prompt_answer: dict[str, str] = {}

    for problem in load_bit_problems(prompts, answers):
        rejection = None
        normalized = normalize_prompt(problem.prompt)
        if normalized in heldout_prompts:
            rejection = "overlap"
        elif normalized in seen_prompts:
            rejection = "normalized duplicate"
        elif (
            normalized in seen_prompt_answer
            and seen_prompt_answer[normalized] != problem.answer
        ):
            rejection = "conflict"

        trace = reasoning_bit_manipulation(problem) if rejection is None else None
        if trace is None and rejection is None:
            rejection = "format failure"
        clean_trace = sanitize_trace(trace or "")
        boxes = boxed_answers(clean_trace)
        blind_answer = extract_answer(clean_trace) if clean_trace else ""
        if rejection is None and len(boxes) != 1:
            rejection = "boxed-answer extraction failure"
        if rejection is None and blind_answer != problem.answer:
            rejection = "blind-answer mismatch"
        if rejection is None and "FAIL" in clean_trace:
            rejection = "verification failure"
        if rejection is None and not clean_trace.startswith(
            "We infer the transformation rule"
        ):
            rejection = "old v1 bit trace"

        if rejection is not None:
            reject_counts[rejection] += 1
            rejected.append(
                {
                    "problem_id": problem.id,
                    "category": problem.category,
                    "rejected_reason": rejection,
                    "blind_answer": blind_answer,
                    "answer": problem.answer,
                }
            )
            continue

        prompt_ids = tokenize_prompt(problem.prompt, raw_tokenizer, chat_tokenizer)
        trace_ids = tokenize_completion(clean_trace, raw_tokenizer)
        completion_text = f"{clean_trace}\n</think>\n<|im_end|>"
        completion_ids = tokenize_completion(completion_text, raw_tokenizer)
        tokens = prompt_ids + completion_ids
        mask = [0] * len(prompt_ids) + [1] * len(completion_ids)
        if len(trace_ids) > MAX_SELECTED_TOKENS:
            reject_counts["trace too long"] += 1
            rejected.append(
                {
                    "problem_id": problem.id,
                    "category": problem.category,
                    "rejected_reason": "trace too long",
                    "trace_token_count": len(trace_ids),
                }
            )
            continue
        if len(tokens) > MAX_SELECTED_TOKENS:
            reject_counts["tokenized row too long"] += 1
            rejected.append(
                {
                    "problem_id": problem.id,
                    "category": problem.category,
                    "rejected_reason": "tokenized row too long",
                    "token_count": len(tokens),
                }
            )
            continue

        row = BuiltRow(
            problem_id=f"bitv3_{problem.id}",
            category="bit_manipulation",
            answer=problem.answer,
            masked_token_count=len(prompt_ids),
            unmasked_token_count=len(completion_ids),
            token_count=len(tokens),
            source_kind="bit_v3_compact",
            generator_family="v3_expanded_bit_reasoner",
            inferred_rule=infer_rule(clean_trace),
            reasoner_version="v3-bit-compact",
            source_branch=source_branch,
            source_commit=source_commit,
            blind_answer=blind_answer,
            verification_result="passed",
            trace_token_count=len(trace_ids),
            final_packaged_token_count=len(tokens),
            answer_anchoring_used=False,
            legacy_bit_trace=False,
            heldout_overlap=False,
            normalized_prompt=normalized,
        )
        segments = build_segments(tokens, mask)
        provenance = {
            **row.to_index(),
            "source_problem_id": problem.id,
            "prompt": problem.prompt,
            "trace": clean_trace,
            "boxed_answer_count": len(boxes),
        }
        accepted.append((row, segments, provenance))
        seen_prompts.add(normalized)
        seen_prompt_answer[normalized] = problem.answer

    return accepted, rejected, reject_counts


def replay_rows_from_source(
    source: Path, heldout_prompts: set[str]
) -> tuple[list[dict[str, Any]], Counter[str]]:
    rows = load_jsonl(source / "corpus.jsonl")
    rejected: Counter[str] = Counter()
    selected: list[dict[str, Any]] = []
    seen_normalized: set[str] = set()
    for row in rows:
        category = str(row.get("category"))
        if not row.get("included", True):
            continue
        if category == "bit_manipulation":
            rejected["legacy bit row"] += 1
            continue
        if int(row.get("token_count", 0)) > MAX_SELECTED_TOKENS:
            rejected["tokenized row too long"] += 1
            continue
        prompt = str(row.get("prompt") or row.get("problem_id"))
        normalized = normalize_prompt(prompt)
        if normalized in heldout_prompts:
            rejected["overlap"] += 1
            continue
        if normalized in seen_normalized:
            rejected["normalized duplicate"] += 1
            continue
        seen_normalized.add(normalized)
        selected.append(row)
    return selected, rejected


def choose_replay_rows(
    candidates: list[dict[str, Any]],
    *,
    seed: int,
    bit_supervised_tokens: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_category[str(row["category"])].append(row)
    for rows in by_category.values():
        rng.shuffle(rows)

    if len(by_category.get("gravity", [])) < GRAVITY_FLOOR:
        raise ValueError("gravity replay floor cannot be satisfied")

    selected: list[dict[str, Any]] = by_category["gravity"][:GRAVITY_FLOOR]
    used = {str(row["problem_id"]) for row in selected}

    for category in sorted(by_category):
        if category == "gravity":
            continue
        pool = [
            row for row in by_category[category] if str(row["problem_id"]) not in used
        ]
        if pool:
            selected.append(pool[0])
            used.add(str(pool[0]["problem_id"]))

    all_remaining = [row for row in candidates if str(row["problem_id"]) not in used]
    rng.shuffle(all_remaining)
    target_low = bit_supervised_tokens * 3
    target_high = bit_supervised_tokens * 4
    target_mid = (target_low + target_high) // 2

    while len(selected) < REPLAY_ROWS:
        current = sum(int(row.get("unmasked_token_count", 0)) for row in selected)
        slots = REPLAY_ROWS - len(selected)
        best_index = min(
            range(len(all_remaining)),
            key=lambda i: abs(
                (current + int(all_remaining[i].get("unmasked_token_count", 0)))
                + (slots - 1) * ((target_mid - current) / max(1, slots))
                - target_mid
            ),
        )
        selected.append(all_remaining.pop(best_index))

    replay_supervised = sum(int(row.get("unmasked_token_count", 0)) for row in selected)
    if not (target_low <= replay_supervised <= target_high):
        raise ValueError(
            "Unable to select 800 replay rows that put bit supervised-token share "
            f"in range: bit={bit_supervised_tokens}, replay={replay_supervised}, "
            f"required_replay=[{target_low},{target_high}]"
        )
    rng.shuffle(selected)
    return selected


def copy_replay_segments(
    *,
    source: Path,
    rows: Sequence[dict[str, Any]],
    corpus_dir: Path,
) -> list[BuiltRow]:
    out: list[BuiltRow] = []
    for row in rows:
        problem_id = str(row["problem_id"])
        segment = str(row["segment"])
        src = source / "corpus" / problem_id / segment
        dst_id = f"replay_{problem_id}"
        dst_dir = corpus_dir / dst_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / segment)
        category = str(row["category"])
        out.append(
            BuiltRow(
                problem_id=dst_id,
                category=category,
                answer=str(row.get("answer", "")),
                masked_token_count=int(row.get("masked_token_count", 0)),
                unmasked_token_count=int(row.get("unmasked_token_count", 0)),
                token_count=int(row.get("token_count", 0)),
                segment=segment,
                source_kind="replay",
                generator_family=str(row.get("generator_family", "proven_replay_pool")),
                reasoner_version=str(row.get("reasoner_version", "replay_pool")),
                source_branch="mythos-diverse-data-v1",
                verification_result="retained_replay",
                final_packaged_token_count=int(row.get("token_count", 0)),
                legacy_bit_trace=False,
            )
        )
    return out


def percentile(values: Sequence[int], pct: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def category_report(rows: Sequence[BuiltRow], dropped: Counter[str]) -> dict[str, Any]:
    totals = {
        "row_count": len(rows),
        "total_token_count": sum(row.token_count for row in rows),
        "supervised_token_count": sum(row.unmasked_token_count for row in rows),
    }
    by_category: dict[str, Any] = {}
    categories = sorted({row.category for row in rows} | set(REPLAY_CATEGORIES))
    for category in categories:
        cat_rows = [row for row in rows if row.category == category]
        lengths = [row.token_count for row in cat_rows]
        supervised = sum(row.unmasked_token_count for row in cat_rows)
        by_category[category] = {
            "alias": REPLAY_ALIAS.get(category),
            "row_count": len(cat_rows),
            "total_token_count": sum(lengths),
            "supervised_token_count": supervised,
            "row_share": round(len(cat_rows) / totals["row_count"], 6)
            if totals["row_count"]
            else 0,
            "token_share": round(sum(lengths) / totals["total_token_count"], 6)
            if totals["total_token_count"]
            else 0,
            "supervised_token_share": round(
                supervised / totals["supervised_token_count"], 6
            )
            if totals["supervised_token_count"]
            else 0,
            "max_token_length": max(lengths) if lengths else 0,
            "p50_token_length": percentile(lengths, 50),
            "p90_token_length": percentile(lengths, 90),
            "p95_token_length": percentile(lengths, 95),
            "p99_token_length": percentile(lengths, 99),
            "dropped_over_cap": int(dropped.get(category, 0)),
        }
    return {"totals": totals, "by_category": by_category}


def _distribute_counts(total: int, buckets: int) -> list[int]:
    base, extra = divmod(total, buckets)
    return [base + (1 if index < extra else 0) for index in range(buckets)]


def stratified_replay_chunks(replay_rows: list[BuiltRow]) -> list[list[BuiltRow]]:
    chunks = [[] for _ in range(REPLAY_ROWS // 40)]
    by_category: dict[str, list[BuiltRow]] = defaultdict(list)
    for row in replay_rows:
        by_category[row.category].append(row)

    for category in REPLAY_CATEGORIES:
        rows = by_category.get(category, [])
        counts = _distribute_counts(len(rows), len(chunks))
        offset = 0
        for chunk, count in zip(chunks, counts):
            chunk.extend(rows[offset : offset + count])
            offset += count

    overflow: list[BuiltRow] = []
    for chunk in chunks:
        if len(chunk) > 40:
            overflow.extend(chunk[40:])
            del chunk[40:]
    for chunk in chunks:
        while len(chunk) < 40 and overflow:
            chunk.append(overflow.pop(0))
    if overflow or any(len(chunk) != 40 for chunk in chunks):
        sizes = [len(chunk) for chunk in chunks]
        raise ValueError(
            f"replay chunking failed; sizes={sizes}, overflow={len(overflow)}"
        )
    return chunks


def stratified_order(
    bit_rows: list[BuiltRow], replay_rows: list[BuiltRow]
) -> list[BuiltRow]:
    ordered: list[BuiltRow] = []
    replay_chunks = stratified_replay_chunks(replay_rows)
    for chunk_index, replay_chunk in enumerate(replay_chunks):
        bit_start = chunk_index * 40
        bit_chunk = bit_rows[bit_start : bit_start + 40]
        if len(bit_chunk) != 40:
            raise ValueError(f"bit chunk {chunk_index} has {len(bit_chunk)} rows")
        ordered.extend(bit_chunk)
        ordered.extend(replay_chunk)
    return ordered


def prefix_report(rows: Sequence[BuiltRow]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for step in PREFIX_STEPS:
        prefix_rows = rows[: step * 8]
        cat_counts = Counter(row.category for row in prefix_rows)
        source_counts = Counter(row.source_kind for row in prefix_rows)
        cat_supervised: Counter[str] = Counter()
        for row in prefix_rows:
            cat_supervised[row.category] += row.unmasked_token_count
        total_supervised = sum(cat_supervised.values())
        cat_supervised_shares = {
            category: round(count / total_supervised, 6) if total_supervised else 0.0
            for category, count in cat_supervised.items()
        }
        report[str(step)] = {
            "rows": len(prefix_rows),
            "source_counts": dict(sorted(source_counts.items())),
            "category_counts": dict(sorted(cat_counts.items())),
            "supervised_tokens_by_category": dict(sorted(cat_supervised.items())),
            "supervised_token_share_by_category": dict(
                sorted(cat_supervised_shares.items())
            ),
        }
    return report


def validate_final(rows: Sequence[BuiltRow], report: dict[str, Any]) -> None:
    bit_count = sum(row.source_kind == "bit_v3_compact" for row in rows)
    replay_count = sum(row.source_kind == "replay" for row in rows)
    over_cap = [row.problem_id for row in rows if row.token_count > MAX_SELECTED_TOKENS]
    if len(rows) != BIT_ROWS + REPLAY_ROWS:
        raise ValueError(f"selected rows must be 1600, got {len(rows)}")
    if bit_count != BIT_ROWS:
        raise ValueError(f"bit rows must be 800, got {bit_count}")
    if replay_count != REPLAY_ROWS:
        raise ValueError(f"replay rows must be 800, got {replay_count}")
    if over_cap:
        raise ValueError(f"selected rows over cap: {over_cap[:5]}")
    if sum(
        row.category == "bit_manipulation" and row.source_kind == "replay"
        for row in rows
    ):
        raise ValueError("legacy bit rows leaked into replay")
    if (
        sum(row.category == "gravity" and row.source_kind == "replay" for row in rows)
        < GRAVITY_FLOOR
    ):
        raise ValueError("gravity floor failed")
    bit_supervised_share = report["by_category"]["bit_manipulation"][
        "supervised_token_share"
    ]
    if not 0.20 <= bit_supervised_share <= 0.25:
        raise ValueError(
            f"bit supervised-token share outside target: {bit_supervised_share}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, default=PACKAGE_ROOT)
    parser.add_argument("--replay-source", type=Path, default=REPLAY_SOURCE_DEFAULT)
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    args = parser.parse_args(argv)

    if args.package_root.resolve() != PACKAGE_ROOT.resolve():
        raise ValueError("--package-root must be this trainer package")
    if git_output("branch", "--show-current") != "bit-v3-compact-sft-v1":
        raise RuntimeError("Run this from the isolated bit-v3-compact-sft-v1 worktree")
    source_commit = git_output("rev-parse", "HEAD")
    raw_tokenizer, chat_tokenizer = load_tokenizers()
    heldout = load_heldout_prompts(args.package_root)

    pool_dir = ROOT / "data_candidate_pools" / PRESET
    corpus_dir = args.package_root / "corpus"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True)

    bit_candidates, bit_rejected, bit_reject_counts = build_bit_candidates(
        raw_tokenizer=raw_tokenizer,
        chat_tokenizer=chat_tokenizer,
        heldout_prompts=heldout,
        source_branch=SOURCE_BRANCH,
        source_commit=source_commit,
    )
    rng = random.Random(args.selection_seed)
    rng.shuffle(bit_candidates)
    selected_bit = bit_candidates[:BIT_ROWS]
    bit_rows = [row for row, _, _ in selected_bit]
    for row, segments, _ in selected_bit:
        write_segments(corpus_dir, row, segments)

    replay_candidates, replay_rejected = replay_rows_from_source(
        args.replay_source, heldout
    )
    selected_replay_source = choose_replay_rows(
        replay_candidates,
        seed=args.selection_seed,
        bit_supervised_tokens=sum(row.unmasked_token_count for row in bit_rows),
    )
    replay_rows = copy_replay_segments(
        source=args.replay_source,
        rows=selected_replay_source,
        corpus_dir=corpus_dir,
    )

    bit_rows_sorted = sorted(bit_rows, key=lambda row: row.problem_id)
    replay_rows_sorted = sorted(
        replay_rows, key=lambda row: (row.category, row.problem_id)
    )
    final_rows = stratified_order(bit_rows_sorted, replay_rows_sorted)

    dropped_by_category: Counter[str] = Counter()
    for row in load_jsonl(args.replay_source / "corpus.jsonl"):
        if int(row.get("token_count", 0)) > MAX_SELECTED_TOKENS:
            dropped_by_category[str(row.get("category"))] += 1
    dropped_by_category["bit_manipulation"] += bit_reject_counts.get(
        "tokenized row too long", 0
    )
    accounting = category_report(final_rows, dropped_by_category)
    prefixes = prefix_report(final_rows)
    validate_final(final_rows, accounting)

    write_jsonl(
        args.package_root / "corpus.jsonl", [row.to_index() for row in final_rows]
    )
    write_jsonl(pool_dir / "accepted.jsonl", [prov for _, _, prov in selected_bit])
    write_jsonl(pool_dir / "rejected.jsonl", bit_rejected)
    report = {
        "preset": PRESET,
        "selection_seed": args.selection_seed,
        "source_branch": SOURCE_BRANCH,
        "source_commit": source_commit,
        "replay_source": str(args.replay_source),
        "accepted_bit_candidates": len(bit_candidates),
        "selected_bit_rows": len(bit_rows),
        "selected_replay_rows": len(replay_rows),
        "bit_rejected_counts": dict(sorted(bit_reject_counts.items())),
        "replay_rejected_counts": dict(sorted(replay_rejected.items())),
        "truncated_row_count": 0,
        "selected_rows_over_4096_tokens": 0,
        "accounting": accounting,
        "prefixes": prefixes,
    }
    (args.package_root / "selection_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (pool_dir / "manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
