#!/usr/bin/env python3
"""Materialize the diverse_reasoning_sft_v1 trainer corpus (data prep, local only).

Packages the 1600 verified rows selected by the deterministic safe-mix preview
(data_candidate_pools/diverse_reasoning_v1/safe_mix_preview) into the corpus
format consumed by the known-good Kaggle trainer:

    corpus.jsonl
    corpus/<problem_id>/synthetic.jsonl

Row sources:
- existing_replay rows with committed corpus segments are copied byte-for-byte.
- existing_replay rows without committed segments are re-materialized from
  problems/<pid>.jsonl + reasoning/<pid>.txt with the exact corpus.py recipe;
  the regenerated masked/unmasked token counts must match the committed
  corpus.jsonl index entry or the build fails.
- diverse_reasoning_v1 rows (drv1_*) are tokenized with the same corpus.py
  recipe (chat-template prompt + tokenizer.json completion).

The build fails loudly on duplicates, conflicting prompt->answer pairs,
wrong bucket counts, target-category leakage into replay, or any row that
would exceed the 8192-token corpus limit. Nothing is oversampled, trimmed,
or invented.

Usage (from repository root):
    uv run --frozen python \
        kaggle_packages/diverse_reasoning_sft_v1_trainer/scripts/build_corpus_from_safe_mix.py
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent.parent
PREVIEW_DIR = REPO_ROOT / "data_candidate_pools/diverse_reasoning_v1/safe_mix_preview"
SELECTED_ROWS = PREVIEW_DIR / "selected_rows.jsonl"
PREVIEW_MANIFEST = PREVIEW_DIR / "manifest.json"
REPO_CORPUS_INDEX = REPO_ROOT / "corpus.jsonl"
REPO_CORPUS_DIR = REPO_ROOT / "corpus"
TOKENIZER_PATH = REPO_ROOT / "tokenizer.json"
CHAT_TOKENIZER_NAME = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"

OUT_INDEX = PACKAGE_DIR / "corpus.jsonl"
OUT_CORPUS_DIR = PACKAGE_DIR / "corpus"
OUT_MANIFEST = PACKAGE_DIR / "manifest.json"

TARGET_CATEGORIES = ("bit_manipulation", "cryptarithm_guess", "cryptarithm_deduce")
REPLAY_CATEGORIES = (
    "cipher",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "gravity",
    "numeral",
    "unit_conversion",
)
EXPECTED_BUCKET_COUNTS = {
    "bit_manipulation": 160,
    "cryptarithm_guess": 320,
    "cryptarithm_deduce": 320,
    "replay_other": 800,
}
TOKEN_LIMIT = 8192
SELECTION_SEED = 20260611

# Must match corpus.py / metric_reference.py / query.py
PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)


class BuildError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[build_corpus] {message}", flush=True)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt).strip().lower()


def build_segments(tokens: list[int], mask: list[int]) -> list[dict]:
    """Identical to corpus.py build_segments."""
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


def main() -> int:
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    rows = load_jsonl(SELECTED_ROWS)
    if len(rows) != 1600:
        raise BuildError(f"expected 1600 selected rows, found {len(rows)}")

    # --- selection-level invariants -------------------------------------
    bucket_counts = Counter(r["mix_bucket"] for r in rows)
    if dict(bucket_counts) != EXPECTED_BUCKET_COUNTS:
        raise BuildError(f"bucket counts {dict(bucket_counts)} != expected")
    pids = [r["problem_id"] for r in rows]
    if len(pids) != len(set(pids)):
        raise BuildError("duplicate problem_ids in selection")
    replay_rows = [r for r in rows if r["mix_bucket"] == "replay_other"]
    leaked = [r for r in replay_rows if r["category"] not in REPLAY_CATEGORIES]
    if leaked:
        raise BuildError(f"target-category leakage into replay_other: {leaked[:3]}")
    prompt_answers: dict[str, str] = {}
    for r in rows:
        key = normalize_prompt(r["prompt"])
        answer = str(r["answer"]).strip().lower()
        if key in prompt_answers and prompt_answers[key] != answer:
            raise BuildError(f"conflicting prompt->answer pair for {r['problem_id']}")
        prompt_answers[key] = answer
    if len(prompt_answers) != len(rows):
        raise BuildError("duplicate normalized prompts in selection")
    log("selection invariants OK (counts, dedup, no leakage, no conflicts)")

    repo_index = {d["problem_id"]: d for d in load_jsonl(REPO_CORPUS_INDEX)}

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    chat_tokenizer = AutoTokenizer.from_pretrained(
        CHAT_TOKENIZER_NAME, trust_remote_code=True
    )

    def materialize(
        prompt: str, completion: str, answer: str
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

    if OUT_CORPUS_DIR.exists():
        shutil.rmtree(OUT_CORPUS_DIR)
    OUT_CORPUS_DIR.mkdir(parents=True)

    index_entries: list[dict] = []
    copied = regenerated = tokenized_new = 0

    for row in rows:
        pid = row["problem_id"]
        out_dir = OUT_CORPUS_DIR / pid
        if row["source"] == "existing_replay":
            committed = repo_index.get(pid)
            if committed is None:
                raise BuildError(f"replay row {pid} missing from repo corpus.jsonl")
            if not committed.get("included", True):
                raise BuildError(f"replay row {pid} is not included in repo corpus")
            src_segment = REPO_CORPUS_DIR / pid / "synthetic.jsonl"
            if src_segment.is_file():
                out_dir.mkdir(parents=True)
                shutil.copyfile(src_segment, out_dir / "synthetic.jsonl")
                copied += 1
            else:
                problem = json.loads(
                    (REPO_ROOT / "problems" / f"{pid}.jsonl")
                    .read_text()
                    .splitlines()[0]
                )
                reasoning = (REPO_ROOT / "reasoning" / f"{pid}.txt").read_text()
                tokens, mask = materialize(
                    problem["prompt"], reasoning, str(problem["answer"])
                )
                tokens = tokens[:TOKEN_LIMIT]
                mask = mask[:TOKEN_LIMIT]
                unmasked = sum(mask)
                masked = len(mask) - unmasked
                if (
                    masked != committed["masked_token_count"]
                    or unmasked != committed["unmasked_token_count"]
                ):
                    raise BuildError(
                        f"regenerated counts for {pid} "
                        f"({masked}/{unmasked}) do not match committed index "
                        f"({committed['masked_token_count']}/"
                        f"{committed['unmasked_token_count']})"
                    )
                out_dir.mkdir(parents=True)
                with open(out_dir / "synthetic.jsonl", "w") as f:
                    for seg in build_segments(tokens, mask):
                        json.dump(seg, f)
                        f.write("\n")
                regenerated += 1
            index_entries.append(
                {
                    "problem_id": pid,
                    "segment": "synthetic.jsonl",
                    "category": committed["category"],
                    "masked_token_count": committed["masked_token_count"],
                    "unmasked_token_count": committed["unmasked_token_count"],
                    "token_count": committed["token_count"],
                    "answer": committed["answer"],
                    "included": True,
                }
            )
        elif row["source"] == "diverse_reasoning_v1":
            tokens, mask = materialize(
                row["prompt"], row["completion"], str(row["answer"])
            )
            if len(tokens) > TOKEN_LIMIT:
                raise BuildError(
                    f"new row {pid} exceeds {TOKEN_LIMIT} tokens ({len(tokens)}); "
                    "refusing to silently truncate supervised tokens"
                )
            unmasked = sum(mask)
            masked = len(mask) - unmasked
            out_dir.mkdir(parents=True)
            with open(out_dir / "synthetic.jsonl", "w") as f:
                for seg in build_segments(tokens, mask):
                    json.dump(seg, f)
                    f.write("\n")
            tokenized_new += 1
            index_entries.append(
                {
                    "problem_id": pid,
                    "segment": "synthetic.jsonl",
                    "category": row["category"],
                    "masked_token_count": masked,
                    "unmasked_token_count": unmasked,
                    "token_count": len(tokens),
                    "answer": str(row["answer"]),
                    "included": True,
                }
            )
        else:
            raise BuildError(f"unknown row source {row['source']!r} for {pid}")

    index_entries.sort(key=lambda e: e["problem_id"])
    with open(OUT_INDEX, "w") as f:
        for entry in index_entries:
            json.dump(entry, f)
            f.write("\n")
    log(
        f"materialized {len(index_entries)} rows "
        f"(copied={copied}, regenerated={regenerated}, tokenized_new={tokenized_new})"
    )

    # --- verify materialized segments against the index ------------------
    max_len = 0
    over_limit = []
    for entry in index_entries:
        segs = load_jsonl(OUT_CORPUS_DIR / entry["problem_id"] / "synthetic.jsonl")
        unmasked = sum(len(s["tokens"]) for s in segs if s["type"] == "unmasked")
        masked = sum(len(s["tokens"]) for s in segs if s["type"] != "unmasked")
        if (
            masked != entry["masked_token_count"]
            or unmasked != entry["unmasked_token_count"]
            or masked + unmasked != entry["token_count"]
        ):
            raise BuildError(f"segment/index mismatch for {entry['problem_id']}")
        max_len = max(max_len, entry["token_count"])
        if entry["token_count"] > TOKEN_LIMIT:
            over_limit.append(entry["problem_id"])
    if over_limit:
        raise BuildError(f"rows exceed token limit: {over_limit[:5]}")
    log(f"segment/index verification OK; max sequence length {max_len}")

    # --- manifest with token reporting -----------------------------------
    bucket_by_pid = {r["problem_id"]: r["mix_bucket"] for r in rows}
    buckets = list(TARGET_CATEGORIES) + ["replay_other"]
    stats = {
        b: {"rows": 0, "tokens": 0, "supervised_tokens": 0, "max_token_count": 0}
        for b in buckets
    }
    for entry in index_entries:
        b = bucket_by_pid[entry["problem_id"]]
        stats[b]["rows"] += 1
        stats[b]["tokens"] += entry["token_count"]
        stats[b]["supervised_tokens"] += entry["unmasked_token_count"]
        stats[b]["max_token_count"] = max(
            stats[b]["max_token_count"], entry["token_count"]
        )
    total_tokens = sum(s["tokens"] for s in stats.values())
    total_supervised = sum(s["supervised_tokens"] for s in stats.values())
    preview_manifest = json.loads(PREVIEW_MANIFEST.read_text())
    manifest = {
        "trainer": "diverse_reasoning_sft_v1",
        "selection_seed": SELECTION_SEED,
        "total_rows": len(index_entries),
        "row_counts": {b: stats[b]["rows"] for b in buckets},
        "row_fractions": {
            b: round(stats[b]["rows"] / len(index_entries), 6) for b in buckets
        },
        "token_counts": {b: stats[b]["tokens"] for b in buckets},
        "token_fractions": {
            b: round(stats[b]["tokens"] / total_tokens, 6) for b in buckets
        },
        "supervised_token_counts": {b: stats[b]["supervised_tokens"] for b in buckets},
        "supervised_token_fractions": {
            b: round(stats[b]["supervised_tokens"] / total_supervised, 6)
            for b in buckets
        },
        "max_sequence_length": max_len,
        "max_sequence_length_by_bucket": {
            b: stats[b]["max_token_count"] for b in buckets
        },
        "rows_exceeding_token_limit": len(over_limit),
        "token_limit": TOKEN_LIMIT,
        "replay_category_breakdown": dict(
            sorted(Counter(r["category"] for r in replay_rows).items())
        ),
        "materialization": {
            "copied_committed_segments": copied,
            "regenerated_from_reasoning": regenerated,
            "tokenized_new_rows": tokenized_new,
            "recipe": (
                "prompt: chat template + boxed suffix (corpus.py tokenize_prompt); "
                "completion: reasoning + '\\n</think>\\n\\\\boxed{answer}<|im_end|>' "
                "via tokenizer.json"
            ),
        },
        "source": {
            "safe_mix_preview": str(SELECTED_ROWS.relative_to(REPO_ROOT)),
            "selected_rows_sha256": hashlib.sha256(
                SELECTED_ROWS.read_bytes()
            ).hexdigest(),
            "preview_manifest_sha256": preview_manifest.get("dataset_manifest_sha256"),
            "preview_token_fractions": preview_manifest.get("realized_token_fractions"),
            "source_commit_hashes": preview_manifest.get("source_commit_hashes"),
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"wrote {OUT_MANIFEST}")
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "row_counts",
                    "row_fractions",
                    "token_counts",
                    "token_fractions",
                    "supervised_token_counts",
                    "supervised_token_fractions",
                    "max_sequence_length",
                    "rows_exceeding_token_limit",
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
