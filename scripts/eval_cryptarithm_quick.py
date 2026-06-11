"""Quick parallel evaluation of the cryptarithm reasoner (v2 + v1 fallback).

Mirrors reasoning.py's rule_found criterion: generate trace, extract \\boxed,
compare with official tolerance.

Usage:
    uv run python3 scripts/eval_cryptarithm_quick.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoners.cryptarithm import _extract_answer, reasoning_cryptarithm
from reasoners.cryptarithm_v2 import official_verify, solve_v2
from reasoners.store_types import Problem

ROOT = Path(__file__).resolve().parent.parent


def run_one(pid: str) -> tuple[str, str, bool, str]:
    problem = Problem.load_from_json(pid)
    result = solve_v2(problem, expected_answer=problem.answer)
    text = reasoning_cryptarithm(problem)
    ok = text is not None and official_verify(problem.answer, _extract_answer(text))
    return pid, problem.category, ok, result.status


def main() -> None:
    with open(ROOT / "problems.jsonl") as f:
        pids = [
            json.loads(line)["id"]
            for line in f
            if line.strip() and "cryptarithm" in line
        ]
    with Pool(22) as pool:
        rows = pool.map(run_one, pids)
    by_cat: dict[str, Counter] = {}
    status_by_cat: dict[str, Counter] = {}
    for pid, cat, ok, status in rows:
        by_cat.setdefault(cat, Counter())["ok" if ok else "fail"] += 1
        status_by_cat.setdefault(cat, Counter())[status] += 1
    for cat in sorted(by_cat):
        c = by_cat[cat]
        total = c["ok"] + c["fail"]
        print(f"{cat}: {c['ok']}/{total} = {c['ok'] / total * 100:.1f}%")
        print(f"  v2 statuses: {dict(status_by_cat[cat])}")


if __name__ == "__main__":
    main()
