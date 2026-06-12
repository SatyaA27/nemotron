"""Find v3 wrong-but-committed cases (exclude unscoreable)."""
import sys
sys.path.insert(0, '.')
from reasoners.cryptarithm_v3 import solve_v3, reasoning_cryptarithm_v3
from reasoners.cryptarithm_v2 import official_verify
from reasoners.store_types import Problem
from reasoning import extract_answer
from pathlib import Path
import json

problems = []
for path in sorted(Path('problems').glob('*.jsonl')):
    payload = json.loads(path.read_text().splitlines()[0])
    if payload['category'] == 'cryptarithm_deduce':
        problems.append(Problem.from_payload(payload))

wrong = 0
for p in problems:
    if '}' in p.answer:
        continue
    r = solve_v3(p)
    t = reasoning_cryptarithm_v3(p)
    s = extract_answer(t) if t else ''
    if r.status == 'solved' and s and not official_verify(p.answer, s):
        wrong += 1
        if wrong <= 10:
            print(f'  {p.id}: v3={r.status} ans={r.final_answer!r} sub={s!r} expected={p.answer!r}')
            print(f'    rejection: {dict(r.rejection_summary)}')
print(f'v3 wrong-but-committed (scorable): {wrong}')
