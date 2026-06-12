"""Failure-mode analysis for cryptarithm_deduce.

Run after the baseline benchmark. For each unsolved / verifier-failed /
ambiguous problem, examine its structure and classify the failure into a
structured taxonomy:
  - missing_branch (e.g. 'gcd' never tried for this output shape)
  - ambiguous_solution
  - constraint_overflow (too many solutions)
  - wrong_candidate_selected (consensus picked the wrong answer)
  - negative_answer_failure
  - length_edge_case (length 1, length 4, etc.)
  - composition_order_failure (multi-op across facts)
  - extraction_failure

Writes artifacts/failure_analysis.json and a short human-readable
artifacts/failure_summary.md.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.cryptarithm_v2 import official_verify, solve_v2
from reasoners.store_types import Problem
from reasoning import extract_answer
from reasoners.cryptarithm import reasoning_cryptarithm


def _classify(facts: list[dict], problem: Problem, result) -> str:
    if result.status == "solved":
        # Did we actually get the right answer? (Use render_trace path that
        # the v1-fallback code produces.)
        text = reasoning_cryptarithm(problem)
        submission = extract_answer(text) if text else ""
        if not text:
            return "no_text"
        if official_verify(problem.answer, submission):
            return "correct"
        return "wrong_candidate_selected"

    if result.status == "ambiguous":
        return "ambiguous_solution"

    if result.status == "timeout":
        return "search_timeout"

    # unsolved
    output_lengths = [len(str(f.output_value).lstrip("-")) for f in facts]
    if any(L == 1 for L in output_lengths):
        return "length_edge_case"
    if any("-" in str(f.output_value) for f in facts):
        return "negative_answer_failure"
    # Many factors, just unsolved.
    return "unsolved"


def main() -> int:
    cat = "cryptarithm_deduce"
    problems: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("category") == cat:
            problems.append(Problem.from_payload(payload))

    by_class: Counter[str] = Counter()
    examples_by_class: dict[str, list[dict]] = {}
    by_op_present: Counter[str] = Counter()
    per_class_op_gaps: dict[str, Counter[str]] = {}

    for p in problems:
        result = solve_v2(p)
        cls = _classify(p.examples, p, result)
        by_class[cls] += 1
        examples_by_class.setdefault(cls, []).append(
            {
                "id": p.id,
                "prompt": p.prompt,
                "answer": p.answer,
                "status": result.status,
                "rejection": dict(result.rejection_summary),
            }
        )
        if len(examples_by_class[cls]) > 20:
            examples_by_class[cls].pop()
        # Operator coverage per problem
        op_syms = sorted({str(ex.input_value)[2] for ex in p.examples})
        by_op_present["+".join(op_syms)] += 1
        # If a class is unsolved, capture which operators are present
        per_class_op_gaps.setdefault(cls, Counter()).update(op_syms)

    summary = {
        "total": len(problems),
        "by_class": dict(by_class),
        "examples_by_class": examples_by_class,
        "per_class_op_gaps": {
            cls: dict(counter) for cls, counter in per_class_op_gaps.items()
        },
    }
    out_path = ROOT / "artifacts/failure_analysis.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Wrote {out_path}")
    print(json.dumps(summary["by_class"], indent=2, sort_keys=True))
    print("---op gaps by class---")
    for cls, counter in summary["per_class_op_gaps"].items():
        print(f"{cls}: {counter}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
