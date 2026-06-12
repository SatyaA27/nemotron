"""Dump all solutions found by v3 for a given problem, for debugging."""
import sys
from pathlib import Path
import json

sys.path.insert(0, '.')

from reasoners.cryptarithm_v2 import (
    PREPROCESS_BRANCHES, Fact, _query_answers, _merge_candidate, Query,
    MUL_FAMILY
)
from reasoners.store_types import Problem
from collections import Counter


def main() -> int:
    pid = sys.argv[1] if len(sys.argv) > 1 else '017a871e'
    p = None
    for path in sorted(Path('problems').glob('*.jsonl')):
        payload = json.loads(path.read_text().splitlines()[0])
        if payload['id'] == pid:
            p = Problem.from_payload(payload)
            break
    if p is None:
        print(f'Problem {pid} not found')
        return 1

    facts = [Fact.from_example(str(e.input_value), str(e.output_value), i) for i, e in enumerate(p.examples)]
    query = Query.parse(str(p.question))

    # Run v3-style backtrack
    from reasoners.cryptarithm_v3 import _v3_build_fact_candidates
    all_answers = []
    for branch in PREPROCESS_BRANCHES:
        per_fact = {f.index: list(_v3_build_fact_candidates(f, branch)) for f in facts}
        if any(not rows for rows in per_fact.values()):
            print(f'branch {branch}: zero candidates')
            continue
        order = sorted(
            per_fact.keys(),
            key=lambda i: (0 if any(c.op_name in MUL_FAMILY for c in per_fact[i]) else 1, len(per_fact[i])),
        )
        per_fact_list = [per_fact[i] for i in order]

        def backtrack(remaining, mapping, used, ops):
            if not remaining:
                ans = _query_answers(query, mapping, ops, branch)
                for a, qop in ans:
                    all_answers.append((branch, a, qop, dict(ops), dict(mapping)))
                return
            best = None
            best_compat = None
            for idx, fidx in enumerate(remaining):
                compat = [c for c in per_fact_list[fidx] if _merge_candidate(mapping, used, ops, c) is not None]
                if best_compat is None or len(compat) < len(best_compat):
                    best = idx
                    best_compat = compat
                if not best_compat:
                    break
            if best is None or not best_compat:
                return
            fidx = list(remaining)[best]
            for cand in best_compat:
                merged = _merge_candidate(mapping, used, ops, cand)
                if merged is None: continue
                new_remaining = list(remaining)
                new_remaining.pop(best)
                backtrack(tuple(new_remaining), merged[0], merged[1], merged[2])

        backtrack(tuple(order), {}, set(), {})

    counter = Counter(a[1] for a in all_answers)
    print(f'total solutions: {len(all_answers)}')
    print(f'unique answers: {dict(counter)}')
    for branch, ans, qop, ops, mapping in all_answers[:10]:
        print(f'  branch={branch} ans={ans!r} qop={qop} ops={ops}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
