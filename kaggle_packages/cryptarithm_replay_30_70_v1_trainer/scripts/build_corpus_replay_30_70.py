#!/usr/bin/env python3
"""Build the cryptarithm_replay_30_70_v1 trainer corpus.

The package is intentionally separate from diverse_reasoning_sft_v1. It selects
1600 rows:

- 320 cryptarithm_deduce rows from the verified generated pool
- 160 cryptarithm_guess rows from the verified generated pool
- 1120 replay rows from the existing repository corpus, excluding both
  cryptarithm categories and allocating proportionally across available replay
  categories.

The builder fails on shortfalls, duplicate prompts, cryptarithm leakage into
replay, or over-limit rows. It does not oversample.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent.parent
TARGET_POOL = (
    REPO_ROOT / "data_candidate_pools/diverse_reasoning_v1/accepted_verified.jsonl"
)
REPO_PROBLEMS_INDEX = REPO_ROOT / "problems.jsonl"
REPO_PROBLEMS_DIR = REPO_ROOT / "problems"
REPO_REASONING_DIR = REPO_ROOT / "reasoning"
REPO_CORPUS_INDEX = REPO_ROOT / "corpus.jsonl"
REPO_CORPUS_DIR = REPO_ROOT / "corpus"
TOKENIZER_PATH = REPO_ROOT / "tokenizer.json"
CHAT_TOKENIZER_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"

OUT_SELECTION_DIR = PACKAGE_DIR / "selection_preview"
OUT_SELECTED_ROWS = OUT_SELECTION_DIR / "selected_rows.jsonl"
OUT_SELECTION_MANIFEST = OUT_SELECTION_DIR / "manifest.json"
OUT_INDEX = PACKAGE_DIR / "corpus.jsonl"
OUT_CORPUS_DIR = PACKAGE_DIR / "corpus"
OUT_MANIFEST = PACKAGE_DIR / "manifest.json"

PRESET = "cryptarithm_replay_30_70_v1"
SELECTION_SEED = 20260612
TOKEN_LIMIT = 8192
TARGET_COUNTS = {
    "cryptarithm_deduce": 320,
    "cryptarithm_guess": 160,
}
REPLAY_TOTAL = 1120
REPLAY_CATEGORIES = (
    "bit_manipulation",
    "cipher",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "gravity",
    "numeral",
    "unit_conversion",
)
CRYPT_CATEGORIES = frozenset(TARGET_COUNTS)

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


class BuildError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[build_crypt30_replay70] {message}", flush=True)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt).strip().lower()


def dedup_rows(rows: list[dict]) -> tuple[list[dict], int, int]:
    seen: dict[str, dict] = {}
    duplicates = 0
    conflict_keys: set[str] = set()
    for row in rows:
        key = normalize_prompt(str(row["prompt"]))
        answer = normalize_prompt(str(row["answer"]))
        if key in seen:
            duplicates += 1
            if normalize_prompt(str(seen[key]["answer"])) != answer:
                conflict_keys.add(key)
            continue
        seen[key] = row
    return (
        [row for key, row in seen.items() if key not in conflict_keys],
        duplicates,
        len(conflict_keys),
    )


def largest_remainder_allocation(
    total: int, availability: dict[str, int]
) -> dict[str, int]:
    active = {
        category: count for category, count in sorted(availability.items()) if count > 0
    }
    if sum(active.values()) < total:
        raise BuildError(
            f"replay shortfall: requested {total}, available {sum(active.values())}"
        )
    raw = {
        category: total * count / sum(active.values())
        for category, count in active.items()
    }
    counts = {category: int(math.floor(value)) for category, value in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(
        active,
        key=lambda category: (-(raw[category] - counts[category]), category),
    )
    for category in order[:remaining]:
        counts[category] += 1
    return {category: counts.get(category, 0) for category in REPLAY_CATEGORIES}


def deterministic_sample(rows: list[dict], count: int, rng) -> list[dict]:
    ordered = sorted(rows, key=lambda row: str(row["problem_id"]))
    if count > len(ordered):
        raise BuildError(f"requested {count} rows from population of {len(ordered)}")
    return rng.sample(ordered, count)


def load_target_rows() -> tuple[dict[str, list[dict]], dict[str, dict[str, int]]]:
    by_category: dict[str, list[dict]] = {category: [] for category in CRYPT_CATEGORIES}
    for row in load_jsonl(TARGET_POOL):
        category = row.get("category")
        if category in by_category:
            by_category[category].append(row)
    dedup: dict[str, dict[str, int]] = {}
    for category, rows in by_category.items():
        unique, duplicates, conflicts = dedup_rows(rows)
        by_category[category] = unique
        dedup[category] = {
            "duplicates_removed": duplicates,
            "conflicts_removed": conflicts,
        }
    return by_category, dedup


def load_replay_rows() -> tuple[list[dict], dict[str, dict[str, int]]]:
    token_counts: dict[str, tuple[int, int]] = {}
    for row in load_jsonl(REPO_CORPUS_INDEX):
        token_counts[row["problem_id"]] = (
            int(row.get("masked_token_count", 0)),
            int(row.get("unmasked_token_count", 0)),
        )

    rows: list[dict] = []
    for row in load_jsonl(REPO_PROBLEMS_INDEX):
        category = row.get("category")
        if category in CRYPT_CATEGORIES:
            continue
        if category not in REPLAY_CATEGORIES:
            continue
        if row.get("status") != "rule_found":
            continue
        problem_id = str(row["id"])
        trace_path = REPO_REASONING_DIR / f"{problem_id}.txt"
        problem_path = REPO_PROBLEMS_DIR / f"{problem_id}.jsonl"
        segment_path = REPO_CORPUS_DIR / problem_id / "synthetic.jsonl"
        if not trace_path.exists() or not problem_path.exists():
            continue
        if not segment_path.exists():
            continue
        problem = json.loads(problem_path.read_text(encoding="utf-8").splitlines()[0])
        masked, unmasked = token_counts.get(problem_id, (0, 0))
        rows.append(
            {
                "problem_id": problem_id,
                "category": category,
                "prompt": problem["prompt"],
                "completion": trace_path.read_text(encoding="utf-8"),
                "answer": problem["answer"],
                "prompt_tokens": masked,
                "completion_tokens": unmasked,
                "supervised_tokens": unmasked,
                "source": "existing_replay",
            }
        )
    unique, duplicates, conflicts = dedup_rows(rows)
    return unique, {
        "replay": {
            "duplicates_removed": duplicates,
            "conflicts_removed": conflicts,
        }
    }


def select_rows() -> tuple[list[dict], dict]:
    import random

    target_rows, target_dedup = load_target_rows()
    replay_rows, replay_dedup = load_replay_rows()

    shortfalls = []
    for category, requested in TARGET_COUNTS.items():
        available = len(target_rows[category])
        if requested > available:
            shortfalls.append(
                {
                    "category": category,
                    "requested_rows": requested,
                    "available_unique_rows": available,
                }
            )
    replay_availability = Counter(row["category"] for row in replay_rows)
    if REPLAY_TOTAL > sum(replay_availability.values()):
        shortfalls.append(
            {
                "category": "replay",
                "requested_rows": REPLAY_TOTAL,
                "available_unique_rows": sum(replay_availability.values()),
            }
        )
    if shortfalls:
        raise BuildError("insufficient rows:\n" + json.dumps(shortfalls, indent=2))

    rng = random.Random(SELECTION_SEED)
    selected: list[dict] = []
    for category in ("cryptarithm_deduce", "cryptarithm_guess"):
        for row in deterministic_sample(
            target_rows[category], TARGET_COUNTS[category], rng
        ):
            selected.append(
                {
                    "problem_id": row["problem_id"],
                    "category": category,
                    "mix_bucket": category,
                    "prompt": row["prompt"],
                    "completion": row["completion"],
                    "answer": row["answer"],
                    "prompt_tokens": row.get("prompt_tokens", 0),
                    "completion_tokens": row.get("completion_tokens", 0),
                    "supervised_tokens": row.get("completion_tokens", 0),
                    "source": "diverse_reasoning_v1",
                    "difficulty": row.get("difficulty"),
                    "template_family": row.get("template_family"),
                    "source_commit": row.get("source_commit"),
                }
            )

    allocation = largest_remainder_allocation(REPLAY_TOTAL, dict(replay_availability))
    replay_by_category: dict[str, list[dict]] = {}
    for row in replay_rows:
        replay_by_category.setdefault(row["category"], []).append(row)
    for category in REPLAY_CATEGORIES:
        for row in deterministic_sample(
            replay_by_category[category], allocation[category], rng
        ):
            selected.append({**row, "mix_bucket": "replay"})

    if len(selected) != 1600:
        raise BuildError(f"selected {len(selected)} rows instead of 1600")
    problem_ids = [row["problem_id"] for row in selected]
    if len(problem_ids) != len(set(problem_ids)):
        raise BuildError("duplicate problem_id in selection")
    leaked = [
        row
        for row in selected
        if row["mix_bucket"] == "replay" and row["category"] in CRYPT_CATEGORIES
    ]
    if leaked:
        raise BuildError(f"cryptarithm leakage into replay: {leaked[:3]}")

    selected.sort(
        key=lambda row: (row["mix_bucket"], row["category"], row["problem_id"])
    )
    write_jsonl(OUT_SELECTED_ROWS, selected)

    def bucket_rows(bucket: str) -> list[dict]:
        return [row for row in selected if row["mix_bucket"] == bucket]

    buckets = ("cryptarithm_deduce", "cryptarithm_guess", "replay")
    total_tokens = sum(
        row["prompt_tokens"] + row["completion_tokens"] for row in selected
    )
    total_supervised = sum(row["supervised_tokens"] for row in selected)
    manifest = {
        "preset": PRESET,
        "selection_seed": SELECTION_SEED,
        "total_rows": len(selected),
        "requested_row_counts": {
            "cryptarithm_deduce": 320,
            "cryptarithm_guess": 160,
            "cryptarithm_total": 480,
            "replay": 1120,
        },
        "selected_row_counts": {bucket: len(bucket_rows(bucket)) for bucket in buckets},
        "cryptarithm_total": sum(
            len(bucket_rows(bucket)) for bucket in CRYPT_CATEGORIES
        ),
        "replay_category_breakdown": {
            category: allocation[category] for category in REPLAY_CATEGORIES
        },
        "replay_category_availability": {
            category: replay_availability[category] for category in REPLAY_CATEGORIES
        },
        "selected_token_counts": {
            bucket: sum(
                row["prompt_tokens"] + row["completion_tokens"]
                for row in bucket_rows(bucket)
            )
            for bucket in buckets
        },
        "selected_supervised_token_counts": {
            bucket: sum(row["supervised_tokens"] for row in bucket_rows(bucket))
            for bucket in buckets
        },
        "realized_row_fractions": {
            bucket: round(len(bucket_rows(bucket)) / len(selected), 6)
            for bucket in buckets
        },
        "realized_token_fractions": {
            bucket: round(
                sum(
                    row["prompt_tokens"] + row["completion_tokens"]
                    for row in bucket_rows(bucket)
                )
                / total_tokens,
                6,
            )
            for bucket in buckets
        },
        "realized_supervised_token_fractions": {
            bucket: round(
                sum(row["supervised_tokens"] for row in bucket_rows(bucket))
                / total_supervised,
                6,
            )
            for bucket in buckets
        },
        "unique_row_counts": {
            "cryptarithm_deduce": len(target_rows["cryptarithm_deduce"]),
            "cryptarithm_guess": len(target_rows["cryptarithm_guess"]),
            "replay": len(replay_rows),
        },
        "dedup": {**target_dedup, **replay_dedup},
        "selected_rows_sha256": hashlib.sha256(
            OUT_SELECTED_ROWS.read_bytes()
        ).hexdigest(),
        "source_commit_hashes": {
            "repo": git_commit(REPO_ROOT),
            "target_pool_rows": sorted(
                {
                    row.get("source_commit")
                    for rows in target_rows.values()
                    for row in rows
                    if row.get("source_commit")
                }
            ),
        },
    }
    OUT_SELECTION_MANIFEST.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_SELECTION_DIR / "README.md").write_text(
        "# cryptarithm_replay_30_70_v1 selection\n\n"
        f"- total rows: {manifest['total_rows']}\n"
        f"- selection seed: {manifest['selection_seed']}\n"
        f"- row counts: {json.dumps(manifest['requested_row_counts'])}\n"
        f"- replay breakdown: {json.dumps(manifest['replay_category_breakdown'])}\n",
        encoding="utf-8",
    )
    return selected, manifest


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return None


def build_segments(tokens: list[int], mask: list[int]) -> list[dict]:
    if not tokens:
        return []
    segments: list[dict] = []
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
    segments.append(
        {"type": current_type, "pos": seg_start, "tokens": tokens[seg_start:]}
    )
    return segments


def materialize_new_row(
    tokenizer, chat_tokenizer, prompt: str, completion: str, answer: str
) -> tuple[list[int], list[int]]:
    reasoning_text = completion.rstrip("\n")
    boxed = re.findall(r"\\boxed\{([^}]*)\}", reasoning_text)
    reasoning_answer = boxed[-1] if boxed else answer
    completion_text = (
        f"{reasoning_text}\n</think>\n\\boxed{{{reasoning_answer}}}<|im_end|>"
    )
    completion_ids = tokenizer.encode(completion_text, add_special_tokens=False).ids
    messages = [{"role": "user", "content": prompt + PROMPT_SUFFIX}]
    prompt_ids = chat_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    tokens = prompt_ids + completion_ids
    mask = [0] * len(prompt_ids) + [1] * len(completion_ids)
    return tokens, mask


def materialize_corpus(selected_rows: list[dict], selection_manifest: dict) -> dict:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    repo_index = {row["problem_id"]: row for row in load_jsonl(REPO_CORPUS_INDEX)}
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    chat_tokenizer = AutoTokenizer.from_pretrained(
        CHAT_TOKENIZER_NAME, trust_remote_code=True
    )

    if OUT_CORPUS_DIR.exists():
        shutil.rmtree(OUT_CORPUS_DIR)
    OUT_CORPUS_DIR.mkdir(parents=True)

    copied = 0
    regenerated = 0
    tokenized_new = 0
    index_entries: list[dict] = []

    for row in selected_rows:
        problem_id = row["problem_id"]
        out_dir = OUT_CORPUS_DIR / problem_id
        if row["source"] == "existing_replay":
            committed = repo_index.get(problem_id)
            if committed is None:
                raise BuildError(
                    f"replay row {problem_id} missing from root corpus.jsonl"
                )
            if not committed.get("included", True):
                raise BuildError(
                    f"replay row {problem_id} is not included in root corpus"
                )
            src_segment = REPO_CORPUS_DIR / problem_id / "synthetic.jsonl"
            if src_segment.is_file():
                out_dir.mkdir(parents=True)
                shutil.copyfile(src_segment, out_dir / "synthetic.jsonl")
                copied += 1
            else:
                tokens, mask = materialize_new_row(
                    tokenizer,
                    chat_tokenizer,
                    row["prompt"],
                    row["completion"],
                    str(row["answer"]),
                )
                tokens = tokens[:TOKEN_LIMIT]
                mask = mask[:TOKEN_LIMIT]
                if len(mask) - sum(mask) != int(committed["masked_token_count"]) or sum(
                    mask
                ) != int(committed["unmasked_token_count"]):
                    raise BuildError(
                        f"regenerated token counts do not match root index for {problem_id}"
                    )
                out_dir.mkdir(parents=True)
                write_jsonl(out_dir / "synthetic.jsonl", build_segments(tokens, mask))
                regenerated += 1
            entry = {
                "problem_id": problem_id,
                "segment": "synthetic.jsonl",
                "category": committed["category"],
                "masked_token_count": committed["masked_token_count"],
                "unmasked_token_count": committed["unmasked_token_count"],
                "token_count": committed["token_count"],
                "answer": committed["answer"],
                "included": True,
            }
            if committed.get("rule_family") is not None:
                entry["rule_family"] = committed["rule_family"]
            index_entries.append(entry)
        elif row["source"] == "diverse_reasoning_v1":
            tokens, mask = materialize_new_row(
                tokenizer,
                chat_tokenizer,
                row["prompt"],
                row["completion"],
                str(row["answer"]),
            )
            if len(tokens) > TOKEN_LIMIT:
                raise BuildError(
                    f"new row {problem_id} exceeds {TOKEN_LIMIT} tokens ({len(tokens)})"
                )
            out_dir.mkdir(parents=True)
            write_jsonl(out_dir / "synthetic.jsonl", build_segments(tokens, mask))
            tokenized_new += 1
            index_entries.append(
                {
                    "problem_id": problem_id,
                    "segment": "synthetic.jsonl",
                    "category": row["category"],
                    "masked_token_count": len(mask) - sum(mask),
                    "unmasked_token_count": sum(mask),
                    "token_count": len(tokens),
                    "answer": str(row["answer"]),
                    "included": True,
                }
            )
        else:
            raise BuildError(f"unknown row source {row['source']!r} for {problem_id}")

    index_entries.sort(key=lambda entry: entry["problem_id"])
    write_jsonl(OUT_INDEX, index_entries)
    over_limit = []
    max_len = 0
    for entry in index_entries:
        segments = load_jsonl(OUT_CORPUS_DIR / entry["problem_id"] / "synthetic.jsonl")
        unmasked = sum(
            len(seg["tokens"]) for seg in segments if seg["type"] == "unmasked"
        )
        masked = sum(
            len(seg["tokens"]) for seg in segments if seg["type"] != "unmasked"
        )
        if (
            masked != int(entry["masked_token_count"])
            or unmasked != int(entry["unmasked_token_count"])
            or masked + unmasked != int(entry["token_count"])
        ):
            raise BuildError(f"segment/index mismatch for {entry['problem_id']}")
        max_len = max(max_len, int(entry["token_count"]))
        if int(entry["token_count"]) > TOKEN_LIMIT:
            over_limit.append(entry["problem_id"])
    if over_limit:
        raise BuildError(f"rows exceed token limit: {over_limit[:5]}")

    bucket_by_pid = {row["problem_id"]: row["mix_bucket"] for row in selected_rows}
    buckets = ("cryptarithm_deduce", "cryptarithm_guess", "replay")
    stats = {
        bucket: {"rows": 0, "tokens": 0, "supervised_tokens": 0, "max_token_count": 0}
        for bucket in buckets
    }
    category_counts = Counter()
    category_tokens = Counter()
    category_supervised = Counter()
    for entry in index_entries:
        bucket = bucket_by_pid[entry["problem_id"]]
        token_count = int(entry["token_count"])
        supervised = int(entry["unmasked_token_count"])
        stats[bucket]["rows"] += 1
        stats[bucket]["tokens"] += token_count
        stats[bucket]["supervised_tokens"] += supervised
        stats[bucket]["max_token_count"] = max(
            stats[bucket]["max_token_count"], token_count
        )
        category_counts[entry["category"]] += 1
        category_tokens[entry["category"]] += token_count
        category_supervised[entry["category"]] += supervised

    total_tokens = sum(value["tokens"] for value in stats.values())
    total_supervised = sum(value["supervised_tokens"] for value in stats.values())
    manifest = {
        "trainer": PRESET,
        "selection_seed": SELECTION_SEED,
        "total_rows": len(index_entries),
        "row_counts": {
            "cryptarithm_total": stats["cryptarithm_deduce"]["rows"]
            + stats["cryptarithm_guess"]["rows"],
            **{bucket: stats[bucket]["rows"] for bucket in buckets},
        },
        "row_fractions": {
            bucket: round(stats[bucket]["rows"] / len(index_entries), 6)
            for bucket in buckets
        },
        "token_counts": {bucket: stats[bucket]["tokens"] for bucket in buckets},
        "token_fractions": {
            bucket: round(stats[bucket]["tokens"] / total_tokens, 6)
            for bucket in buckets
        },
        "supervised_token_counts": {
            bucket: stats[bucket]["supervised_tokens"] for bucket in buckets
        },
        "supervised_token_fractions": {
            bucket: round(stats[bucket]["supervised_tokens"] / total_supervised, 6)
            for bucket in buckets
        },
        "per_category_row_counts": dict(sorted(category_counts.items())),
        "per_category_token_counts": dict(sorted(category_tokens.items())),
        "per_category_supervised_token_counts": dict(
            sorted(category_supervised.items())
        ),
        "max_sequence_length": max_len,
        "max_sequence_length_by_bucket": {
            bucket: stats[bucket]["max_token_count"] for bucket in buckets
        },
        "rows_exceeding_token_limit": len(over_limit),
        "token_limit": TOKEN_LIMIT,
        "replay_category_breakdown": selection_manifest["replay_category_breakdown"],
        "replay_category_availability": selection_manifest[
            "replay_category_availability"
        ],
        "materialization": {
            "copied_committed_segments": copied,
            "regenerated_from_reasoning": regenerated,
            "tokenized_new_rows": tokenized_new,
            "recipe": (
                "prompt: chat template + boxed suffix; completion: reasoning + "
                "'\\n</think>\\n\\\\boxed{answer}<|im_end|>' via tokenizer.json"
            ),
        },
        "source": {
            "target_pool": str(TARGET_POOL.relative_to(REPO_ROOT)),
            "existing_replay_pool": ".",
            "selection_preview": str(OUT_SELECTED_ROWS.relative_to(REPO_ROOT)),
            "selected_rows_sha256": hashlib.sha256(
                OUT_SELECTED_ROWS.read_bytes()
            ).hexdigest(),
            "selection_manifest_sha256": hashlib.sha256(
                OUT_SELECTION_MANIFEST.read_bytes()
            ).hexdigest(),
            "source_commit_hashes": selection_manifest["source_commit_hashes"],
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    selected_rows, selection_manifest = select_rows()
    manifest = materialize_corpus(selected_rows, selection_manifest)
    log(f"wrote {OUT_INDEX}")
    log(f"wrote {OUT_MANIFEST}")
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "row_counts",
                    "per_category_row_counts",
                    "token_counts",
                    "supervised_token_counts",
                    "max_sequence_length",
                    "replay_category_breakdown",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
