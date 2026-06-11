"""Build a deterministic safe-mix preview dataset (data-only).

Selects a row-level mixture of newly verified target-category rows and
existing replay rows:

    bit_manipulation:      0.10
    cryptarithm_guess:     0.20
    cryptarithm_deduce:    0.20
    replay_other:          0.50

``replay_other`` covers the remaining benchmark categories (cipher,
equation_numeric_deduce, equation_numeric_guess, gravity, numeral,
unit_conversion), allocated proportionally to availability with
deterministic largest-remainder rounding.

This script never touches the Kaggle trainer package, never oversamples, and
fails loudly when a category lacks enough unique verified rows.

Usage:
    uv run --frozen python scripts/build_verified_safe_mix.py \
        --target-pool data_candidate_pools/diverse_reasoning_v1/accepted_verified.jsonl \
        --existing-replay-pool . \
        --output-dir data_candidate_pools/diverse_reasoning_v1/safe_mix_preview \
        --total-train-rows 1600 \
        --bit-manipulation-fraction 0.10 \
        --cryptarithm-guess-fraction 0.20 \
        --cryptarithm-deduce-fraction 0.20 \
        --replay-other-fraction 0.50 \
        --selection-seed 20260611

``--existing-replay-pool`` accepts either a repository root (directory with
``problems.jsonl``, ``problems/``, ``reasoning/``, ``corpus.jsonl``) or a
prepared ``.jsonl`` file whose rows carry ``problem_id``, ``category``,
``prompt``, ``completion``, ``answer``, ``prompt_tokens`` and
``completion_tokens``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

TARGET_CATEGORIES = ("bit_manipulation", "cryptarithm_guess", "cryptarithm_deduce")
BENCHMARK_CATEGORIES = (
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
REPLAY_CATEGORIES = tuple(c for c in BENCHMARK_CATEGORIES if c not in TARGET_CATEGORIES)


class MixError(RuntimeError):
    pass


def validate_fractions(fractions: dict[str, float]) -> None:
    for name, value in fractions.items():
        if not 0.0 <= value <= 1.0:
            raise MixError(f"fraction {name}={value} outside [0, 1]")
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise MixError(f"fractions must sum to 1.0, got {total}")


def largest_remainder(total_rows: int, fractions: dict[str, float]) -> dict[str, int]:
    """Deterministic largest-remainder rounding; counts always sum to total."""
    exact = {k: total_rows * v for k, v in fractions.items()}
    counts = {k: int(exact[k]) for k in fractions}
    leftover = total_rows - sum(counts.values())
    # ties broken by (remainder desc, name asc) for determinism
    order = sorted(exact, key=lambda k: (-(exact[k] - counts[k]), k))
    for k in order[:leftover]:
        counts[k] += 1
    return counts


def allocate_replay(total: int, availability: dict[str, int]) -> dict[str, int]:
    """Proportional, deterministic allocation across replay categories.

    Preserves broad retention coverage: every category with availability
    receives a share proportional to its unique-row count (largest-remainder).
    Spill-over from capped categories is re-allocated deterministically.
    """
    cats = {c: n for c, n in sorted(availability.items()) if n > 0}
    if not cats:
        raise MixError("no replay rows available")
    if sum(cats.values()) < total:
        raise MixError(
            f"replay_other shortfall: requested {total}, available {sum(cats.values())}"
        )
    remaining_total = total
    result = {c: 0 for c in cats}
    active = dict(cats)
    while remaining_total > 0:
        pool = sum(active.values())
        fracs = {c: n / pool for c, n in active.items()}
        alloc = largest_remainder(remaining_total, fracs)
        spill = 0
        next_active = {}
        for c, n in active.items():
            take = min(alloc[c], n)
            result[c] += take
            spill += alloc[c] - take
            if n - take > 0:
                next_active[c] = n - take
        active = next_active
        remaining_total = spill
        if spill and not active:
            raise MixError("replay allocation failed to converge")
    return result


def dedup_rows(rows: list[dict]) -> tuple[list[dict], int, int]:
    """Dedup by normalized prompt; drop conflicting prompt->answer pairs."""
    import re

    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()

    seen: dict[str, dict] = {}
    duplicates = 0
    conflict_keys: set[str] = set()
    for row in rows:
        key = norm(row["prompt"])
        if key in seen:
            duplicates += 1
            if norm(str(seen[key]["answer"])) != norm(str(row["answer"])):
                conflict_keys.add(key)
            continue
        seen[key] = row
    conflicts = len(conflict_keys)
    out = [r for k, r in seen.items() if k not in conflict_keys]
    return out, duplicates, conflicts


def load_target_pool(path: Path) -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = {c: [] for c in TARGET_CATEGORIES}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cat = row.get("category")
            if cat in pools:
                pools[cat].append(row)
    return pools


def load_replay_pool(source: Path) -> list[dict]:
    if source.is_file():
        rows = []
        with open(source) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("category") in TARGET_CATEGORIES:
                    continue  # replay must exclude target categories
                if row.get("category") not in REPLAY_CATEGORIES:
                    continue
                for field in (
                    "problem_id",
                    "prompt",
                    "completion",
                    "answer",
                    "prompt_tokens",
                    "completion_tokens",
                ):
                    if field not in row:
                        raise MixError(
                            f"replay jsonl row missing required field {field!r}"
                        )
                rows.append(row)
        return rows
    # repository-root mode
    problems_index = source / "problems.jsonl"
    corpus_index = source / "corpus.jsonl"
    if not problems_index.exists():
        raise MixError(f"replay source {source} has no problems.jsonl")
    token_counts: dict[str, tuple[int, int]] = {}
    if corpus_index.exists():
        with open(corpus_index) as f:
            for line in f:
                d = json.loads(line)
                token_counts[d["problem_id"]] = (
                    d.get("masked_token_count", 0),
                    d.get("unmasked_token_count", 0),
                )
    rows = []
    with open(problems_index) as f:
        for line in f:
            d = json.loads(line)
            if d.get("category") not in REPLAY_CATEGORIES:
                continue
            if d.get("status") != "rule_found":
                continue
            pid = d["id"]
            trace_path = source / "reasoning" / f"{pid}.txt"
            problem_path = source / "problems" / f"{pid}.jsonl"
            if not trace_path.exists() or not problem_path.exists():
                continue
            problem = json.loads(problem_path.read_text().splitlines()[0])
            masked, unmasked = token_counts.get(pid, (0, 0))
            rows.append(
                {
                    "problem_id": pid,
                    "category": d["category"],
                    "prompt": problem["prompt"],
                    "completion": trace_path.read_text(),
                    "answer": problem["answer"],
                    "prompt_tokens": masked,
                    "completion_tokens": unmasked,
                }
            )
    return rows


def deterministic_sample(
    rows: list[dict], count: int, rng: random.Random
) -> list[dict]:
    ordered = sorted(rows, key=lambda r: str(r["problem_id"]))
    if count > len(ordered):
        raise MixError("sample larger than population")
    return rng.sample(ordered, count)


def build_mix(
    target_pool: dict[str, list[dict]],
    replay_rows: list[dict],
    total_rows: int,
    fractions: dict[str, float],
    seed: int,
) -> tuple[list[dict], dict]:
    validate_fractions(fractions)
    requested = largest_remainder(total_rows, fractions)

    dedup_stats = {}
    pools: dict[str, list[dict]] = {}
    for cat in TARGET_CATEGORIES:
        rows, dups, conflicts = dedup_rows(target_pool.get(cat, []))
        pools[cat] = rows
        dedup_stats[cat] = {"duplicates_removed": dups, "conflicts_removed": conflicts}
    replay_unique, replay_dups, replay_conflicts = dedup_rows(replay_rows)
    dedup_stats["replay_other"] = {
        "duplicates_removed": replay_dups,
        "conflicts_removed": replay_conflicts,
    }

    shortfalls = []
    for cat in TARGET_CATEGORIES:
        if requested[cat] > len(pools[cat]):
            shortfalls.append(
                {
                    "category": cat,
                    "requested_rows": requested[cat],
                    "available_unique_verified_rows": len(pools[cat]),
                    "shortfall": requested[cat] - len(pools[cat]),
                }
            )
    replay_avail = Counter(r["category"] for r in replay_unique)
    if requested["replay_other"] > sum(replay_avail.values()):
        shortfalls.append(
            {
                "category": "replay_other",
                "requested_rows": requested["replay_other"],
                "available_unique_verified_rows": sum(replay_avail.values()),
                "shortfall": requested["replay_other"] - sum(replay_avail.values()),
            }
        )
    if shortfalls:
        raise MixError(
            "insufficient unique verified rows:\n" + json.dumps(shortfalls, indent=2)
        )

    rng = random.Random(seed)
    selected: list[dict] = []
    for cat in TARGET_CATEGORIES:
        for row in deterministic_sample(pools[cat], requested[cat], rng):
            selected.append(
                {
                    "problem_id": row["problem_id"],
                    "category": cat,
                    "mix_bucket": cat,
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

    replay_allocation = allocate_replay(requested["replay_other"], dict(replay_avail))
    replay_by_cat: dict[str, list[dict]] = {}
    for row in replay_unique:
        replay_by_cat.setdefault(row["category"], []).append(row)
    for cat in sorted(replay_allocation):
        for row in deterministic_sample(
            replay_by_cat[cat], replay_allocation[cat], rng
        ):
            selected.append(
                {
                    "problem_id": row["problem_id"],
                    "category": cat,
                    "mix_bucket": "replay_other",
                    "prompt": row["prompt"],
                    "completion": row["completion"],
                    "answer": row["answer"],
                    "prompt_tokens": row.get("prompt_tokens", 0),
                    "completion_tokens": row.get("completion_tokens", 0),
                    "supervised_tokens": row.get("completion_tokens", 0),
                    "source": "existing_replay",
                }
            )

    # ----- manifest -----
    def bucket_rows(bucket: str) -> list[dict]:
        return [r for r in selected if r["mix_bucket"] == bucket]

    total_tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in selected)
    total_supervised = sum(r["supervised_tokens"] for r in selected)
    buckets = list(TARGET_CATEGORIES) + ["replay_other"]
    manifest = {
        "selection_seed": seed,
        "total_rows": len(selected),
        "requested_row_fractions": fractions,
        "requested_row_counts": requested,
        "selected_row_counts": {b: len(bucket_rows(b)) for b in buckets},
        "realized_row_fractions": {
            b: round(len(bucket_rows(b)) / len(selected), 6) for b in buckets
        },
        "selected_token_counts": {
            b: sum(r["prompt_tokens"] + r["completion_tokens"] for r in bucket_rows(b))
            for b in buckets
        },
        "realized_token_fractions": {
            b: round(
                sum(r["prompt_tokens"] + r["completion_tokens"] for r in bucket_rows(b))
                / total_tokens,
                6,
            )
            for b in buckets
        }
        if total_tokens
        else {},
        "selected_supervised_token_counts": {
            b: sum(r["supervised_tokens"] for r in bucket_rows(b)) for b in buckets
        },
        "realized_supervised_token_fractions": {
            b: round(
                sum(r["supervised_tokens"] for r in bucket_rows(b)) / total_supervised,
                6,
            )
            for b in buckets
        }
        if total_supervised
        else {},
        "replay_category_breakdown": {
            c: replay_allocation[c] for c in sorted(replay_allocation)
        },
        "replay_category_availability": {
            c: replay_avail[c] for c in sorted(replay_avail)
        },
        "unique_row_counts": {
            **{c: len(pools[c]) for c in TARGET_CATEGORIES},
            "replay_other": len(replay_unique),
        },
        "dedup": dedup_stats,
        "token_counting": (
            "prompt_tokens/completion_tokens carried from source pools "
            "(tokenizer.json counts for new rows; corpus.jsonl masked/unmasked "
            "counts for replay rows); supervised tokens = completion tokens"
        ),
    }
    return selected, manifest


def _git_commit(path: Path) -> str | None:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-pool", type=Path, required=True)
    ap.add_argument("--existing-replay-pool", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--total-train-rows", type=int, default=1600)
    ap.add_argument("--bit-manipulation-fraction", type=float, default=0.10)
    ap.add_argument("--cryptarithm-guess-fraction", type=float, default=0.20)
    ap.add_argument("--cryptarithm-deduce-fraction", type=float, default=0.20)
    ap.add_argument("--replay-other-fraction", type=float, default=0.50)
    ap.add_argument("--selection-seed", type=int, default=20260611)
    args = ap.parse_args(argv)

    fractions = {
        "bit_manipulation": args.bit_manipulation_fraction,
        "cryptarithm_guess": args.cryptarithm_guess_fraction,
        "cryptarithm_deduce": args.cryptarithm_deduce_fraction,
        "replay_other": args.replay_other_fraction,
    }
    try:
        target_pool = load_target_pool(args.target_pool)
        replay_rows = load_replay_pool(args.existing_replay_pool)
        selected, manifest = build_mix(
            target_pool,
            replay_rows,
            args.total_train_rows,
            fractions,
            args.selection_seed,
        )
    except MixError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "selected_rows.jsonl"
    with open(rows_path, "w") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest["dataset_manifest_sha256"] = hashlib.sha256(
        rows_path.read_bytes()
    ).hexdigest()
    manifest["source_commit_hashes"] = {
        "safe_mix_repo": _git_commit(Path.cwd()),
        "target_pool_rows": sorted(
            {
                r.get("source_commit")
                for rows in target_pool.values()
                for r in rows
                if r.get("source_commit")
            }
        ),
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    readme = out_dir / "README.md"
    readme.write_text(
        "# safe_mix_preview\n\n"
        "Deterministic data-only preview mix (NOT wired into any trainer).\n\n"
        f"- total rows: {manifest['total_rows']}\n"
        f"- selection seed: {manifest['selection_seed']}\n"
        f"- row counts: {json.dumps(manifest['selected_row_counts'])}\n"
        f"- realized row fractions: {json.dumps(manifest['realized_row_fractions'])}\n"
        f"- realized token fractions: {json.dumps(manifest.get('realized_token_fractions', {}))}\n"
        f"- realized supervised-token fractions: {json.dumps(manifest.get('realized_supervised_token_fractions', {}))}\n"
        f"- replay breakdown: {json.dumps(manifest['replay_category_breakdown'])}\n\n"
        "Built by scripts/build_verified_safe_mix.py; see manifest.json for "
        "full reporting including token-level composition.\n"
    )
    print(json.dumps(manifest["selected_row_counts"], indent=2))
    print(f"wrote {rows_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
