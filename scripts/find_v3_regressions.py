"""Find v3 regressions: cases where v2 solves but v3 doesn't."""
import sys
sys.path.insert(0, '.')
from reasoners.cryptarithm_v2 import solve_v2, official_verify
from reasoners.cryptarithm_v3 import solve_v3, reasoning_cryptarithm_v3
from reasoners.cryptarithm import reasoning_cryptarithm
from reasoners.store_types import Problem
from reasoning import extract_answer
from pathlib import Path
import json

problems = []
for path in sorted(Path('problems').glob('*.jsonl')):
    payload = json.loads(path.read_text().splitlines()[0])
    if payload['category'] == 'cryptarithm_deduce':
        problems.append(Problem.from_payload(payload))

regressions = []
for p in problems:
    if '}' in p.answer:
        continue
    r2 = solve_v2(p)
    t2 = reasoning_cryptarithm(p)
    s2 = extract_answer(t2) if t2 else ''
    v2_correct = r2.status == 'solved' and s2 and official_verify(p.answer, s2)
    r3 = solve_v3(p)
    t3 = reasoning_cryptarithm_v3(p)
    s3 = extract_answer(t3) if t3 else ''
    v3_correct = r3.status == 'solved' and s3 and official_verify(p.answer, s3)
    if v2_correct and not v3_correct:
        regressions.append({
            'id': p.id,
            'v2_status': r2.status,
            'v2_ans': r2.final_answer,
            'v3_status': r3.status,
            'v3_ans': r3.final_answer,
            'expected': p.answer,
        })
        if len(regressions) <= 5:
            print(f'  {p.id}: v2={r2.status}/{r2.final_answer!r} v3={r3.status}/{r3.final_answer!r} expected={p.answer!r}')
            print(f'    v3 rejection: {dict(r3.rejection_summary)}')

print(f'v3 regressions: {len(regressions)}')
