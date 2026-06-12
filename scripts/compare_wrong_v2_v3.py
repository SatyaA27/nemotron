"""Compare v2 vs v3 wrong-but-committed counts (scorable)."""
import sys
sys.path.insert(0, '.')
from reasoners.cryptarithm_v2 import solve_v2
from reasoners.cryptarithm_v3 import solve_v3
from reasoners.cryptarithm import reasoning_cryptarithm
from reasoners.cryptarithm_v3 import reasoning_cryptarithm_v3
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

v2_wrong = 0
v3_wrong = 0
v2_ok = 0
v3_ok = 0
v2_only_ok = 0
v3_only_ok = 0
for p in problems:
    if '}' in p.answer:
        continue
    # v2 path
    r2 = solve_v2(p)
    t2 = reasoning_cryptarithm(p)
    s2 = extract_answer(t2) if t2 else ''
    v2_correct = r2.status == 'solved' and s2 and official_verify(p.answer, s2)
    # v3 path
    r3 = solve_v3(p)
    t3 = reasoning_cryptarithm_v3(p)
    s3 = extract_answer(t3) if t3 else ''
    v3_correct = r3.status == 'solved' and s3 and official_verify(p.answer, s3)
    if v2_correct: v2_ok += 1
    else: v2_wrong += 1
    if v3_correct: v3_ok += 1
    else: v3_wrong += 1
    if v2_correct and not v3_correct: v2_only_ok += 1
    if v3_correct and not v2_correct: v3_only_ok += 1

print(f'v2 ok={v2_ok} wrong-but-committed={v2_wrong}')
print(f'v3 ok={v3_ok} wrong-but-committed={v3_wrong}')
print(f'v2 only ok: {v2_only_ok}')
print(f'v3 only ok: {v3_only_ok}')
