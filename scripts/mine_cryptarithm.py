"""Mine unsolved cryptarithm problems to discover missing operations.

Phase 1: classify failures — per-fact feasibility under the current op library.
Phase 2: for facts no current op explains, test an extended formula library and
rank candidate formulas by coverage.

Usage:
    uv run python3 scripts/mine_cryptarithm.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoners.cryptarithm_v2 import (
    Fact,
    OP_NAMES,
    PREPROCESS_BRANCHES,
    build_fact_candidates,
    solve_v2,
)
from reasoners.store_types import Problem

OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def classify_problem(pid: str) -> dict:
    problem = Problem.load_from_json(pid)
    result = solve_v2(problem, expected_answer=problem.answer, timeout_s=4.0)
    seen = set()
    for ex in problem.examples:
        seen |= set(ex.input_value[:2] + ex.input_value[3:])
        seen |= set(ex.output_value.lstrip("-"))
    unseen_answer = not set(problem.answer.lstrip("-")) <= seen

    facts = [
        Fact.from_example(str(ex.input_value), str(ex.output_value), idx)
        for idx, ex in enumerate(problem.examples)
    ]
    # Per-fact feasible ops under current library, union over branches
    fact_ops: list[list[str]] = []
    for fact in facts:
        ops: set[str] = set()
        for branch in PREPROCESS_BRANCHES:
            ops |= {c.op_name for c in build_fact_candidates(fact, branch)}
        fact_ops.append(sorted(ops))
    return {
        "id": pid,
        "category": problem.category,
        "status": result.status,
        "unseen_answer": unseen_answer,
        "n_zero_facts": sum(1 for ops in fact_ops if not ops),
        "fact_ops": fact_ops,
        "rejections": dict(result.rejection_summary),
    }


def main() -> None:
    with open(Path(__file__).resolve().parent.parent / "problems.jsonl") as f:
        pids = [
            json.loads(line)["id"]
            for line in f
            if line.strip() and "cryptarithm" in line
        ]
    pids = [p for p in pids]
    with Pool(20) as pool:
        rows = pool.map(classify_problem, pids)

    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "cryptarithm_mining_phase1.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    by = Counter()
    for row in rows:
        key = (
            row["category"],
            row["status"],
            "unseen" if row["unseen_answer"] else "seen",
            f"zero_facts={min(row['n_zero_facts'], 1)}",
        )
        by[key] += 1
    for key, count in sorted(by.items()):
        print(*key, count)


if __name__ == "__main__":
    main()
