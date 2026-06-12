"""Find v3 cases where solve_v3 status differs from reasoning_cryptarithm_v3."""
import sys
sys.path.insert(0, '.')
from reasoners.cryptarithm_v3 import solve_v3, reasoning_cryptarithm_v3
from reasoners.cryptarithm_v2 import official_verify, solve_v2
from reasoners.store_types import Problem
from reasoning import extract_answer
from pathlib import Path
import json

problems = []
for path in sorted(Path('problems').glob('*.jsonl')):
    payload = json.loads(path.read_text().splitlines()[0])
    if payload['category'] == 'cryptarithm_deduce':
        problems.append(Problem.from_payload(payload))
        if len(problems) >= 100: break

# Find cases where v2 solves correctly but v3 solves (with text) but answer is wrong
for p in problems:
    r2 = solve_v2(p)
    r3 = solve_v3(p)
    t = reasoning_cryptarithm_v3(p)
    s = extract_answer(t) if t else ''
    v2_ok = r2.status == 'solved' and r2.final_answer and official_verify(p.answer, r2.final_answer)
    v3_ok = r3.status == 'solved' and s and official_verify(p.answer, s)
    if v2_ok and not v3_ok:
        print(f'  {p.id}: v2=OK/{r2.final_answer!r} v3=solved/but verify fails ans={r3.final_answer!r} sub={s!r} expected={p.answer!r}')
