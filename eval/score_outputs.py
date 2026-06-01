#!/usr/bin/env python3
"""
Score model-output JSONL against a benchmark JSONL and print category breakdowns.

The extraction/comparison behavior mirrors the public repo's reasoning.py:
- extract the last non-empty \\boxed{...} answer
- compare binary strings strictly
- compare numeric answers with rel_tol=1e-2 and abs_tol=1e-5
- otherwise compare strings case-insensitively

Prediction JSONL format:
    {"id": "...", "output": "model response containing \\boxed{...}"}

Accepted output field names:
    output, raw_text, text, response, generated_text
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

OUTPUT_KEYS = ("output", "raw_text", "text", "response", "generated_text")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def extract_answer(reasoning_text: str) -> str:
    """Extract the final closed \\boxed{...} answer while supporting nested braces.

    The final-box special case keeps literal brace characters in cryptarithm
    answers. For example, ``\\boxed{-}}}`` represents the answer ``-}}``.
    """
    marker = r"\boxed{"
    matches: list[str] = []
    start = 0

    while True:
        marker_index = reasoning_text.find(marker, start)
        if marker_index == -1:
            break

        content_start = marker_index + len(marker)
        next_marker = reasoning_text.find(marker, content_start)

        # A final answer is normally the last thing emitted. Reading its outer
        # delimiter from the right preserves literal braces used as symbols by
        # cryptarithm tasks while also handling nested dictionaries or mappings.
        if next_marker == -1:
            final_text = reasoning_text[content_start:].rstrip()
            if final_text.endswith("}"):
                matches.append(final_text[:-1].strip())
                break

        limit = next_marker if next_marker != -1 else len(reasoning_text)
        depth = 1
        index = content_start

        while index < limit and depth > 0:
            char = reasoning_text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            index += 1

        if depth == 0:
            matches.append(reasoning_text[content_start : index - 1].strip())

        start = content_start

    non_empty = [match for match in matches if match]
    return non_empty[-1] if non_empty else ""


def compare_answer(stored_answer: str, predicted: str) -> bool:
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()

    # Binary strings require strict string equality: leading zeros matter.
    if re.fullmatch(r"[01]+", stored_answer):
        return predicted.lower() == stored_answer.lower()

    try:
        stored_num = float(stored_answer)
        predicted_num = float(predicted)
        return math.isclose(stored_num, predicted_num, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored_answer.lower()


def get_output(row: dict[str, Any]) -> str:
    for key in OUTPUT_KEYS:
        if key in row:
            return str(row[key])
    if "extracted_answer" in row:
        # Useful for externally produced predictions that already extracted the answer.
        return rf"\boxed{{{row['extracted_answer']}}}"
    return ""


def summarize(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)

    summary: list[dict[str, Any]] = []
    for name in sorted(groups):
        group = groups[name]
        total = len(group)
        parsed = sum(bool(r["predicted_answer"]) for r in group)
        correct = sum(bool(r["correct"]) for r in group)
        summary.append(
            {
                key: name,
                "correct": correct,
                "total": total,
                "accuracy": correct / total if total else 0.0,
                "parsed": parsed,
                "parsed_rate": parsed / total if total else 0.0,
            }
        )
    return summary


def print_table(title: str, summary: list[dict[str, Any]], key: str) -> None:
    print(f"\n{title}")
    print("-" * 74)
    print(f"{key:<28} {'correct':>9} {'total':>8} {'accuracy':>11} {'parsed':>9}")
    print("-" * 74)
    for row in summary:
        print(
            f"{row[key]:<28} "
            f"{row['correct']:>9} "
            f"{row['total']:>8} "
            f"{row['accuracy'] * 100:>10.1f}% "
            f"{row['parsed_rate'] * 100:>8.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--name", default="eval_run")
    parser.add_argument("--output-dir", type=Path, default=Path("eval/results"))
    args = parser.parse_args()

    benchmark = load_jsonl(args.benchmark)
    predictions = load_jsonl(args.predictions)

    pred_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for row in predictions:
        pid = str(row["id"])
        if pid in pred_by_id:
            duplicate_ids.append(pid)
        pred_by_id[pid] = row

    if duplicate_ids:
        raise ValueError(
            f"Duplicate prediction ids detected, examples: {duplicate_ids[:10]}"
        )

    scored: list[dict[str, Any]] = []
    missing_predictions: list[str] = []
    for problem in benchmark:
        pid = str(problem["id"])
        pred_row = pred_by_id.get(pid)
        if pred_row is None:
            missing_predictions.append(pid)
            output = ""
        else:
            output = get_output(pred_row)

        predicted_answer = extract_answer(output)
        expected_answer = str(problem["answer"])
        scored.append(
            {
                "id": pid,
                "category": str(problem["category"]),
                "family": str(problem.get("family", problem["category"])),
                "expected_answer": expected_answer,
                "predicted_answer": predicted_answer,
                "correct": compare_answer(expected_answer, predicted_answer),
                "output": output,
            }
        )

    category_summary = summarize(scored, "category")
    family_summary = summarize(scored, "family")
    total = len(scored)
    correct = sum(bool(r["correct"]) for r in scored)
    parsed = sum(bool(r["predicted_answer"]) for r in scored)

    print_table("Accuracy by exact category", category_summary, "category")
    print_table("Accuracy by merged family", family_summary, "family")
    print("\nOverall")
    print("-" * 74)
    print(
        f"correct={correct}/{total} accuracy={(correct / total * 100 if total else 0):.1f}%"
    )
    print(
        f"parsed={parsed}/{total} parsed_rate={(parsed / total * 100 if total else 0):.1f}%"
    )
    print(f"missing_predictions={len(missing_predictions)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / f"{args.name}_summary.json"
    rows_path = args.output_dir / f"{args.name}_rows.csv"

    summary_payload = {
        "name": args.name,
        "benchmark": str(args.benchmark),
        "predictions": str(args.predictions),
        "overall": {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total else 0.0,
            "parsed": parsed,
            "parsed_rate": parsed / total if total else 0.0,
            "missing_predictions": len(missing_predictions),
        },
        "by_category": category_summary,
        "by_family": family_summary,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    with rows_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "id",
            "category",
            "family",
            "expected_answer",
            "predicted_answer",
            "correct",
            "output",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored)

    print(f"\nWrote {summary_path}")
    print(f"Wrote {rows_path}")


if __name__ == "__main__":
    main()
