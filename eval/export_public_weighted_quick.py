#!/usr/bin/env python3
"""Export a deterministic quick benchmark weighted by public category counts."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from export_public_diagnostic import CATEGORY_TO_FAMILY, load_first_json_line


DEFAULT_SEED = 20260602
DEFAULT_TARGET_TOTAL = 200


def allocate_weighted_counts(
    available_counts: dict[str, int], target_total: int
) -> dict[str, int]:
    """Allocate rows by largest remainder while respecting available counts."""
    if target_total <= 0:
        raise ValueError("--target-total must be positive")

    positive_counts = {
        category: count for category, count in available_counts.items() if count > 0
    }
    if not positive_counts:
        raise ValueError("No source rows are available")

    available_total = sum(positive_counts.values())
    if target_total >= available_total:
        return dict(sorted(positive_counts.items()))

    categories = sorted(positive_counts)
    minimum = 1 if target_total >= len(categories) else 0
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []

    for category in categories:
        exact = positive_counts[category] * target_total / available_total
        allocated = max(minimum, math.floor(exact))
        allocated = min(allocated, positive_counts[category])
        allocations[category] = allocated
        remainders.append((exact - math.floor(exact), category))

    while sum(allocations.values()) > target_total:
        changed = False
        reducible = sorted(
            [
                (remainder, category)
                for remainder, category in remainders
                if allocations[category] > minimum
            ]
        )
        for _remainder, category in reducible:
            if sum(allocations.values()) <= target_total:
                break
            allocations[category] -= 1
            changed = True
        if not changed:
            break

    while sum(allocations.values()) < target_total:
        changed = False
        candidates = sorted(
            [
                (remainder, category)
                for remainder, category in remainders
                if allocations[category] < positive_counts[category]
            ],
            reverse=True,
        )
        for _remainder, category in candidates:
            if sum(allocations.values()) >= target_total:
                break
            allocations[category] += 1
            changed = True
        if not changed:
            break

    return dict(sorted(allocations.items()))


def load_public_problem_rows(repo_root: Path) -> dict[str, list[dict[str, Any]]]:
    problems_dir = repo_root / "problems"
    if not problems_dir.exists():
        raise FileNotFoundError(
            f"Could not find {problems_dir}. Run this script from your nemotron repo "
            "or pass --repo-root /path/to/nemotron."
        )

    grouped: dict[str, list[dict[str, Any]]] = {k: [] for k in CATEGORY_TO_FAMILY}
    skipped = Counter()
    for path in sorted(problems_dir.glob("*.jsonl")):
        payload = load_first_json_line(path)
        category = str(payload.get("category", ""))
        if category not in CATEGORY_TO_FAMILY:
            skipped[category or "<missing category>"] += 1
            continue

        required = ["id", "category", "prompt", "answer"]
        missing = [key for key in required if key not in payload]
        if missing:
            raise KeyError(f"{path} is missing required fields: {missing}")

        grouped[category].append(
            {
                "id": str(payload["id"]),
                "category": category,
                "family": CATEGORY_TO_FAMILY[category],
                "prompt": str(payload["prompt"]),
                "answer": str(payload["answer"]),
                "question": str(payload.get("question", "")),
                "examples": payload.get("examples", []),
                "source": "public_repo_problem",
                "benchmark": "public_weighted_quick",
            }
        )

    if skipped:
        print(f"Skipped categories: {dict(sorted(skipped.items()))}")
    return grouped


def export_weighted_quick(
    *,
    repo_root: Path,
    output: Path,
    target_total: int = DEFAULT_TARGET_TOTAL,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    grouped = load_public_problem_rows(repo_root)
    available_counts = {category: len(rows) for category, rows in grouped.items()}
    allocations = allocate_weighted_counts(available_counts, target_total)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    print("Public problem counts and selected weighted quick rows:")
    for category in sorted(grouped):
        rows = grouped[category]
        rng.shuffle(rows)
        take = allocations.get(category, 0)
        selected.extend(rows[:take])
        print(f"  {category:<26} available={len(rows):>5} selected={take:>4}")

    rng.shuffle(selected)

    output = output if output.is_absolute() else repo_root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "kind": "public_weighted_quick_not_true_holdout",
        "seed": seed,
        "target_total": target_total,
        "rows_written": len(selected),
        "output": str(output),
        "source_categories": dict(sorted(available_counts.items())),
        "selected_categories": dict(
            sorted(Counter(row["category"] for row in selected).items())
        ),
        "selected_families": dict(
            sorted(Counter(row["family"] for row in selected).items())
        ),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote {len(selected)} rows to {output}")
    print(f"Wrote manifest to {manifest_path}")
    print("Reminder: this is a leaky PUBLIC quick set, not a held-out benchmark.")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--target-total", type=int, default=DEFAULT_TARGET_TOTAL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/data/public_weighted_quick.jsonl"),
    )
    args = parser.parse_args()

    export_weighted_quick(
        repo_root=args.repo_root,
        output=args.output,
        target_total=args.target_total,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
