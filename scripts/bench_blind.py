"""Blind (no answer anchoring) benchmark for cryptarithm_deduce, cryptarithm_guess, bit_manipulation.

Strictly measures:
  - blind correctness: solve WITHOUT looking at the expected answer, then
    compare the resulting final answer with the official verifier.
  - per-category / per-family breakdowns.
  - status counts (solved, ambiguous, unsolved, timeout, verifier_failed).

It runs three separate evaluations and writes a single JSON report to
artifacts/blind_benchmark.json.

Usage:
  python3 scripts/bench_blind.py
  python3 scripts/bench_blind.py --limit 100   # for quick smoke testing
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.bit_manipulation import reasoning_bit_manipulation
from reasoners.cryptarithm import reasoning_cryptarithm, set_cryptarithm_reasoner_backend
from reasoners.cryptarithm_v2 import official_verify, solve_v2
from reasoners.store_types import Problem
from reasoning import extract_answer


CATEGORIES = ("cryptarithm_deduce", "cryptarithm_guess", "bit_manipulation")


def _load_problems(category: str) -> list[Problem]:
    out: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("category") == category:
            out.append(Problem.from_payload(payload))
    return out


def _bench_cryptarithm(category: str, limit: int | None) -> dict:
    problems = _load_problems(category)
    if limit:
        problems = problems[:limit]
    total = len(problems)
    # Problems whose answer contains '}' cannot be scored by the official
    # extract_answer (it stops at the first '}'). We count them but
    # exclude from blind_correct and report separately.
    scorable_problems = [p for p in problems if "}" not in p.answer]
    unscoreable = [p for p in problems if "}" in p.answer]
    total = len(problems)
    n_scorable = len(scorable_problems)
    n_unscoreable = len(unscoreable)
    status_counter: Counter[str] = Counter()
    op_assign_counter: Counter[str] = Counter()
    family_counter: Counter[str] = Counter()
    failures: list[dict] = []
    correct_ids: list[str] = []

    t0 = time.perf_counter()
    for idx, problem in enumerate(problems, start=1):
        # BLIND: no expected_answer
        result = solve_v2(problem)
        text = reasoning_cryptarithm(problem)
        submission = extract_answer(text) if text else ""
        is_scorable = "}" not in problem.answer
        ok = (
            is_scorable
            and result.status == "solved"
            and submission
            and official_verify(problem.answer, submission)
        )
        status_counter[result.status] += 1
        if "}" in problem.answer:
            status_counter["unscoreable_brace"] += 1

        if result.operator_assignment:
            for sym, op in result.operator_assignment.items():
                op_assign_counter[op] += 1
        if ok:
            correct_ids.append(problem.id)
            if result.operator_assignment:
                fam = next(iter(result.operator_assignment.values()))
                family_counter[fam] += 1
        elif result.status == "solved" and not ok:
            if "}" not in problem.answer:
                status_counter["verifier_failed_with_answer"] += 1
        else:
            if failures and len(failures) < 50:
                failures.append(
                    {
                        "id": problem.id,
                        "status": result.status,
                        "rejection": dict(result.rejection_summary),
                    }
                )
        if idx % 100 == 0:
            print(
                f"  [{idx}/{total}] solved={status_counter.get('solved',0)} "
                f"amb={status_counter.get('ambiguous',0)} "
                f"uns={status_counter.get('unsolved',0)} "
                f"t/o={status_counter.get('timeout',0)}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    solved = status_counter.get("solved", 0)
    correct = len(correct_ids)
    return {
        "category": category,
        "total": total,
        "scorable_total": n_scorable,
        "unscoreable_total": n_unscoreable,
        "elapsed_s": round(elapsed, 2),
        "status_counts": dict(status_counter),
        "v2_solved_count": solved,
        "blind_correct_count": correct,
        "blind_accuracy": round(correct / n_scorable * 100, 2) if n_scorable else 0.0,
        "family_distribution": dict(family_counter),
        "first_failures": failures,
    }


def _bench_bit_manipulation(limit: int | None) -> dict:
    problems = _load_problems("bit_manipulation")
    if limit:
        problems = problems[:limit]
    total = len(problems)
    status_counter: Counter[str] = Counter()
    correct_ids: list[str] = []

    t0 = time.perf_counter()
    for idx, problem in enumerate(problems, start=1):
        text = reasoning_bit_manipulation(problem)
        submission = extract_answer(text) if text else ""
        if not text:
            status_counter["no_text"] += 1
        elif official_verify(problem.answer, submission):
            status_counter["correct"] += 1
            correct_ids.append(problem.id)
        else:
            status_counter["wrong"] += 1
        if idx % 200 == 0:
            print(
                f"  [{idx}/{total}] "
                f"correct={status_counter.get('correct',0)} "
                f"wrong={status_counter.get('wrong',0)} "
                f"no_text={status_counter.get('no_text',0)}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    correct = status_counter.get("correct", 0)
    return {
        "category": "bit_manipulation",
        "total": total,
        "elapsed_s": round(elapsed, 2),
        "status_counts": dict(status_counter),
        "blind_correct_count": correct,
        "blind_accuracy": round(correct / total * 100, 2) if total else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit each category to first N problems (smoke test).",
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        default=list(CATEGORIES),
        help="Subset of categories to benchmark.",
    )
    parser.add_argument(
        "--cryptarithm-backend",
        choices=("v1", "v2", "v2-with-v1-fallback"),
        default="v2",
        help="Cryptarithm backend for the v1-fallback path only.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/blind_benchmark.json",
    )
    args = parser.parse_args()

    set_cryptarithm_reasoner_backend(args.cryptarithm_backend)

    out: dict = {
        "config": {
            "cryptarithm_backend": args.cryptarithm_backend,
            "limit": args.limit,
            "categories": args.categories,
        },
        "results": {},
    }

    for cat in args.categories:
        print(f"\n=== {cat} ===")
        if cat in ("cryptarithm_deduce", "cryptarithm_guess"):
            out["results"][cat] = _bench_cryptarithm(cat, args.limit)
        elif cat == "bit_manipulation":
            out["results"][cat] = _bench_bit_manipulation(args.limit)
        else:
            print(f"  Skipping unknown category {cat}")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {out_path}")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
