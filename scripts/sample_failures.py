"""Show specific failure examples to understand structural weaknesses."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.cryptarithm_v2 import official_verify, solve_v2
from reasoners.store_types import Problem
from reasoning import extract_answer
from reasoners.cryptarithm import reasoning_cryptarithm


def main() -> int:
    problems: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("category") == "cryptarithm_deduce":
            problems.append(Problem.from_payload(payload))

    # Sample 5 each from interesting buckets
    by_status: dict[str, list[tuple[Problem, object]]] = {}

    for p in problems:
        result = solve_v2(p)
        text = reasoning_cryptarithm(p)
        submission = extract_answer(text) if text else ""
        if result.status == "solved" and not official_verify(p.answer, submission):
            key = "wrong_candidate"
        elif result.status == "solved" and official_verify(p.answer, submission):
            key = "correct"
        elif result.status == "ambiguous":
            key = "ambiguous"
        elif result.status == "unsolved":
            key = "unsolved"
        else:
            key = result.status
        by_status.setdefault(key, []).append((p, result))
        if all(len(v) >= 5 for v in by_status.values()):
            break

    for status, items in by_status.items():
        print(f"\n=== {status} ({len(items)}) ===")
        for p, r in items[:5]:
            print(f"  {p.id}  prompt: {p.prompt[:90]!r}...")
            print(f"    answer={p.answer!r}  status={r.status}  rej={dict(r.rejection_summary)}")
            print("    examples:")
            for ex in p.examples[:5]:
                print(f"      {ex.input_value} -> {ex.output_value!r}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
