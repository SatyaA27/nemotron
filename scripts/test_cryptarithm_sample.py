"""Safe, capped local test of the gated cryptarithm trace pipeline.

Reports, on a small sample, how the gated reasoner classifies each problem
(structural / concat / abstain), validates that every emitted trace is
arithmetically self-consistent and answer-correct, and confirms we never emit a
trace whose answer is wrong (which would regress the base model).

CPU only; no GPU, no model. Single process, short per-problem timeout, capped
sample size.

Usage:
    uv run python scripts/test_cryptarithm_sample.py            # 30 problems
    uv run python scripts/test_cryptarithm_sample.py --n 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.cryptarithm_gated import (  # noqa: E402
    _concat_guess,
    _extract_boxed,
    reasoning_cryptarithm_gated,
)
from reasoners.cryptarithm_v2 import official_verify, solve_v2  # noqa: E402
from reasoners.store_types import Problem  # noqa: E402

TIMEOUT_S = 2.0


def classify(trace: str | None, problem: Problem) -> str:
    if trace is None:
        return "abstain"
    if "10*(" in trace or "Linear examples" in trace:
        return "structural"
    return "concat"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--category", default="cryptarithm_deduce")
    args = parser.parse_args()

    ids: list[str] = []
    with (ROOT / "problems.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry["category"] == args.category:
                ids.append(entry["id"])
            if len(ids) >= args.n:
                break

    counts = {"structural": 0, "concat": 0, "abstain": 0}
    emitted_wrong = 0
    wrong_ids: list[str] = []
    blind_solved = 0

    t0 = time.time()
    for i, pid in enumerate(ids, 1):
        problem = Problem.load_from_json(pid)
        trace = reasoning_cryptarithm_gated(problem)
        kind = classify(trace, problem)
        counts[kind] += 1

        if trace is not None:
            box = _extract_boxed(trace)
            if "MISMATCH" in trace or not official_verify(problem.answer, box):
                emitted_wrong += 1
                wrong_ids.append(pid)

        blind = solve_v2(problem, expected_answer=None, timeout_s=TIMEOUT_S)
        if blind.status == "solved" and official_verify(
            problem.answer, blind.final_answer or ""
        ):
            blind_solved += 1

        print(f"[{i:>3}/{len(ids)}] {pid} -> {kind}", flush=True)

    n = len(ids)
    print("\n" + "=" * 56)
    print(f"sample: {n} {args.category} problems  ({time.time() - t0:.1f}s)")
    print("-" * 56)
    print(f"structural traces emitted:  {counts['structural']:>3}  "
          f"({counts['structural'] / n * 100:.0f}%)")
    print(f"concat-fallback traces:     {counts['concat']:>3}  "
          f"({counts['concat'] / n * 100:.0f}%)")
    print(f"abstained (no trace):       {counts['abstain']:>3}  "
          f"({counts['abstain'] / n * 100:.0f}%)")
    print(f"  [reference] blind-solvable at all: {blind_solved}")
    print("-" * 56)
    total_emitted = counts["structural"] + counts["concat"]
    print(f"total emitted traces:       {total_emitted}")
    print(f"emitted WRONG (regression risk): {emitted_wrong}")
    if wrong_ids:
        print("  offending ids:", ", ".join(wrong_ids))
    print("=" * 56)


if __name__ == "__main__":
    main()
