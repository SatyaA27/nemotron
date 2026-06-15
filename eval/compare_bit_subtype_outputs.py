#!/usr/bin/env python3
"""Compare two bit subtype evaluator CSV outputs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable


KEY_COLUMNS = ("row_index",)
GROUP_COLUMNS = ("canonical_combined_rule_bucket", "canonical_raw_rule_family")


def _truthy(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _load_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {path}")

    missing = [c for c in (*KEY_COLUMNS, *GROUP_COLUMNS, "correct") if c not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    out: dict[str, dict[str, str]] = {}
    for row in rows:
        key = "|".join(str(row[c]) for c in KEY_COLUMNS)
        if key in out:
            raise ValueError(f"Duplicate row key in {path}: {key}")
        out[key] = row
    return out


def _bucket_template() -> dict[str, int]:
    return {
        "baseline_correct_candidate_wrong": 0,
        "baseline_wrong_candidate_correct": 0,
        "both_correct": 0,
        "both_wrong": 0,
        "net_delta": 0,
    }


def _classify(base_correct: bool, cand_correct: bool) -> str:
    if base_correct and not cand_correct:
        return "baseline_correct_candidate_wrong"
    if not base_correct and cand_correct:
        return "baseline_wrong_candidate_correct"
    if base_correct and cand_correct:
        return "both_correct"
    return "both_wrong"


def _print_summary(title: str, grouped: dict[str, dict[str, int]]) -> None:
    print(f"\n{title}")
    print(
        f"{'Subtype':<28} {'BaseOK->CandWrong':>18} {'BaseWrong->CandOK':>18} "
        f"{'BothOK':>8} {'BothWrong':>10} {'NetDelta':>9}"
    )
    print("-" * 96)
    for name in sorted(grouped):
        row = grouped[name]
        print(
            f"{name:<28} "
            f"{row['baseline_correct_candidate_wrong']:>18} "
            f"{row['baseline_wrong_candidate_correct']:>18} "
            f"{row['both_correct']:>8} "
            f"{row['both_wrong']:>10} "
            f"{row['net_delta']:>9}"
        )


def _print_flips(label: str, rows: Iterable[tuple[dict[str, str], dict[str, str]]]) -> None:
    print(f"\n{label}")
    print("-" * 96)
    any_rows = False
    for base, cand in rows:
        any_rows = True
        print(
            "row_index={row_index} combined={combined} raw={raw} "
            "ground_truth={truth} baseline_extracted={base_ext} candidate_extracted={cand_ext}"
            .format(
                row_index=base.get("row_index", ""),
                combined=base.get("canonical_combined_rule_bucket", ""),
                raw=base.get("canonical_raw_rule_family", ""),
                truth=base.get("ground_truth", ""),
                base_ext=base.get("extracted", ""),
                cand_ext=cand.get("extracted", ""),
            )
        )
        prompt = base.get("prompt", "").replace("\n", "\\n")
        print(f"prompt={prompt}")
        print()
    if not any_rows:
        print("(none)")


def compare(baseline_csv: Path, candidate_csv: Path) -> None:
    baseline = _load_csv(baseline_csv)
    candidate = _load_csv(candidate_csv)

    missing_in_candidate = sorted(set(baseline) - set(candidate))
    extra_in_candidate = sorted(set(candidate) - set(baseline))
    if missing_in_candidate or extra_in_candidate:
        raise ValueError(
            "CSV row sets differ: "
            f"missing_in_candidate={missing_in_candidate[:10]} "
            f"extra_in_candidate={extra_in_candidate[:10]}"
        )

    overall = _bucket_template()
    by_combined: dict[str, dict[str, int]] = defaultdict(_bucket_template)
    by_raw: dict[str, dict[str, int]] = defaultdict(_bucket_template)
    base_to_cand_wrong: list[tuple[dict[str, str], dict[str, str]]] = []
    base_wrong_to_cand_ok: list[tuple[dict[str, str], dict[str, str]]] = []

    for key in sorted(baseline, key=lambda k: int(k) if k.isdigit() else k):
        base = baseline[key]
        cand = candidate[key]
        base_ok = _truthy(base["correct"])
        cand_ok = _truthy(cand["correct"])
        cls = _classify(base_ok, cand_ok)

        overall[cls] += 1
        if cls == "baseline_wrong_candidate_correct":
            overall["net_delta"] += 1
            base_wrong_to_cand_ok.append((base, cand))
        elif cls == "baseline_correct_candidate_wrong":
            overall["net_delta"] -= 1
            base_to_cand_wrong.append((base, cand))

        for group_name, column in (
            ("combined", "canonical_combined_rule_bucket"),
            ("raw", "canonical_raw_rule_family"),
        ):
            group = by_combined if group_name == "combined" else by_raw
            bucket = group[str(base.get(column, ""))]
            bucket[cls] += 1
            if cls == "baseline_wrong_candidate_correct":
                bucket["net_delta"] += 1
            elif cls == "baseline_correct_candidate_wrong":
                bucket["net_delta"] -= 1

    _print_summary("Overall", {"ALL": overall})
    _print_summary("By canonical combined subtype bucket", by_combined)
    _print_summary("By canonical raw subtype", by_raw)
    _print_flips("baseline correct -> candidate wrong", base_to_cand_wrong)
    _print_flips("baseline wrong -> candidate correct", base_wrong_to_cand_ok)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
