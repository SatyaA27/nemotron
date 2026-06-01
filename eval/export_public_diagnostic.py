#!/usr/bin/env python3
"""
Export a deterministic diagnostic subset from the public repository problems.

IMPORTANT:
- This is intentionally named a PUBLIC DIAGNOSTIC set.
- It is useful for validating the evaluation pipeline and comparing behavior.
- It is NOT a true held-out benchmark because public adapters may have trained on
  reasoning traces derived from these public problems.

Usage from the repository root:
    python3 eval/export_public_diagnostic.py
    python3 eval/export_public_diagnostic.py --per-category 50 --seed 20260601
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

CATEGORY_TO_FAMILY = {
    "bit_manipulation": "bit_manipulation",
    "cipher": "cipher",
    "equation_numeric_deduce": "equation_numeric",
    "equation_numeric_guess": "equation_numeric",
    "cryptarithm_deduce": "cryptarithm",
    "cryptarithm_guess": "cryptarithm",
    "gravity": "gravity",
    "numeral": "numeral",
    "unit_conversion": "unit_conversion",
}


def load_first_json_line(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        line = f.readline().strip()
    if not line:
        raise ValueError(f"Empty JSONL file: {path}")
    return json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--per-category", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/data/public_diagnostic.jsonl"),
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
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

        row = {
            "id": str(payload["id"]),
            "category": category,
            "family": CATEGORY_TO_FAMILY[category],
            "prompt": str(payload["prompt"]),
            "answer": str(payload["answer"]),
            "question": str(payload.get("question", "")),
            "examples": payload.get("examples", []),
            "source": "public_repo_problem",
        }
        grouped[category].append(row)

    rng = random.Random(args.seed)
    selected: list[dict[str, Any]] = []
    print("Public problem counts and selected diagnostic rows:")
    for category in sorted(grouped):
        rows = grouped[category]
        rng.shuffle(rows)
        take = min(args.per_category, len(rows))
        selected.extend(rows[:take])
        print(f"  {category:<26} available={len(rows):>5} selected={take:>4}")

    # Stable shuffle across categories after stratified sampling.
    rng.shuffle(selected)

    output = args.output
    if not output.is_absolute():
        output = repo_root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "kind": "public_diagnostic_not_true_holdout",
        "seed": args.seed,
        "per_category_requested": args.per_category,
        "rows_written": len(selected),
        "output": str(output),
        "categories": dict(sorted(Counter(r["category"] for r in selected).items())),
        "families": dict(sorted(Counter(r["family"] for r in selected).items())),
        "skipped_categories": dict(sorted(skipped.items())),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\nWrote {len(selected)} rows to {output}")
    print(f"Wrote manifest to {manifest_path}")
    print("\nReminder: this is a leaky PUBLIC DIAGNOSTIC set, not the final held-out benchmark.")


if __name__ == "__main__":
    main()
