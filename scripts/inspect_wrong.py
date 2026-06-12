"""Show wrong_candidate_selected cases from v2 baseline."""
import sys
from pathlib import Path
import json

sys.path.insert(0, '.')

from reasoners.cryptarithm_v2 import solve_v2
from reasoners.cryptarithm_v2 import official_verify
from reasoners.store_types import Problem


def main() -> int:
    problems = []
    for path in sorted(Path('problems').glob('*.jsonl')):
        payload = json.loads(path.read_text().splitlines()[0])
        if payload['category'] == 'cryptarithm_deduce':
            problems.append(Problem.from_payload(payload))

    # Find v2 wrong-but-committed cases
    wrong_cases = []
    for p in problems:
        r = solve_v2(p)
        if r.status == 'solved' and r.final_answer and not official_verify(p.answer, r.final_answer):
            wrong_cases.append((p, r))

    print(f'v2 wrong-but-committed: {len(wrong_cases)}')
    for p, r in wrong_cases[:20]:
        print(f"  {p.id}: ans={r.final_answer!r} expected={p.answer!r} ops={r.operator_assignment}")
    print()
    return 0


if __name__ == '__main__':
    sys.exit(main())
