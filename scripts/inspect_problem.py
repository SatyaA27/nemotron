"""Inspect one specific problem to understand the search explosion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.cryptarithm_v2 import (
    _length_sign_possible,
    build_fact_candidates,
    solve_v2,
)
from reasoners.store_types import Problem
from reasoning import extract_answer
from reasoners.cryptarithm import reasoning_cryptarithm


def main() -> int:
    pid = sys.argv[1] if len(sys.argv) > 1 else "017a871e"
    p: Problem | None = None
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("id") == pid:
            p = Problem.from_payload(payload)
            break
    if p is None:
        print(f"Problem {pid} not found")
        return 1

    print(f"=== {p.id} ===")
    print(f"prompt: {p.prompt}")
    print(f"answer: {p.answer!r}")
    print()
    print("examples:")
    for ex in p.examples:
        out = ex.output_value
        lengths = _length_sign_possible.__defaults__  # type: ignore
        ops_for_output = [
            op
            for op in [
                "add",
                "add+1",
                "add-1",
                "sub",
                "rsub",
                "abs_sub",
                "neg_abs",
                "maxmod",
                "amodb",
                "bmoda",
                "gcd",
                "lcm",
                "mul",
                "mul+1",
                "mul-1",
                "concat",
                "rconcat",
            ]
            if _length_sign_possible(op, out, "none")
        ]
        print(f"  {ex.input_value} -> {out!r}  length-feasible-ops={ops_for_output}")

    # Per-fact candidates
    from reasoners.cryptarithm_v2 import Fact

    print()
    print("per-fact candidate counts:")
    for idx, ex in enumerate(p.examples):
        try:
            fact = Fact(str(ex.input_value), str(ex.input_value)[2], str(ex.input_value)[3:], str(ex.output_value), idx)
        except Exception as e:
            print(f"  fact {idx} parse error: {e}")
            continue
        cands = build_fact_candidates(fact, "none")
        op_counts: dict[str, int] = {}
        for c in cands:
            op_counts[c.op_name] = op_counts.get(c.op_name, 0) + 1
        print(f"  fact {idx} ({ex.input_value} -> {ex.output_value!r}): {len(cands)} candidates {op_counts}")

    # Solve
    print()
    print("solve_v2 result:")
    result = solve_v2(p)
    print(f"  status={result.status}")
    print(f"  rejection={dict(result.rejection_summary)}")
    print(f"  candidate_counts_sample={dict(list(result.candidate_counts.items())[:5])}")
    if result.status == "solved":
        print(f"  final_answer={result.final_answer}")
        print(f"  ops={result.operator_assignment}")
    text = reasoning_cryptarithm(p)
    print(f"  reasoning_cryptarithm -> submission={extract_answer(text) if text else 'None'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
