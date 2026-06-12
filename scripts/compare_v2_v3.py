"""Compare v2 vs v3 result per problem, on a subset."""
import sys
from pathlib import Path
import json
from collections import Counter

sys.path.insert(0, '.')

from reasoners.cryptarithm_v2 import solve_v2
from reasoners.cryptarithm_v3 import solve_v3
from reasoners.cryptarithm_v2 import official_verify
from reasoners.store_types import Problem


def main() -> int:
    cat = sys.argv[1] if len(sys.argv) > 1 else 'cryptarithm_deduce'
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    problems = []
    for path in sorted(Path('problems').glob('*.jsonl')):
        payload = json.loads(path.read_text().splitlines()[0])
        if payload['category'] == cat:
            problems.append(Problem.from_payload(payload))
            if len(problems) >= limit:
                break

    diffs: list[dict] = []
    for p in problems:
        r2 = solve_v2(p)
        r3 = solve_v3(p)
        v2_ok = r2.status == 'solved' and r2.final_answer and official_verify(p.answer, r2.final_answer)
        v3_ok = r3.status == 'solved' and r3.final_answer and official_verify(p.answer, r3.final_answer)
        if v2_ok != v3_ok:
            diffs.append({
                'id': p.id,
                'v2_status': r2.status,
                'v2_ans': r2.final_answer,
                'v2_ok': v2_ok,
                'v3_status': r3.status,
                'v3_ans': r3.final_answer,
                'v3_ok': v3_ok,
                'expected': p.answer,
                'v3_rej': dict(r3.rejection_summary),
            })

    print(f'v2 ok: {sum(1 for p in problems if (lambda r: r.status == "solved" and r.final_answer and official_verify(p.answer, r.final_answer))(solve_v2(p)))}')
    print(f'v3 ok: {sum(1 for p in problems if (lambda r: r.status == "solved" and r.final_answer and official_verify(p.answer, r.final_answer))(solve_v3(p)))}')
    print(f'diffs: {len(diffs)}')
    by_outcome = Counter()
    for d in diffs:
        if d['v3_ok'] and not d['v2_ok']:
            by_outcome['v3_gained'] += 1
        elif d['v2_ok'] and not d['v3_ok']:
            by_outcome['v2_gained'] += 1
        else:
            by_outcome[f"{d['v2_status']}_{d['v3_status']}"] += 1
    print(f'outcome breakdown: {dict(by_outcome)}')
    for d in diffs[:20]:
        print(f"  {d['id']}: v2={d['v2_status']}/{d['v2_ans']!r} v3={d['v3_status']}/{d['v3_ans']!r} expected={d['expected']!r}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
