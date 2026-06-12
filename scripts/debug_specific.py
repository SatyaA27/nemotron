"""Debug a specific v3 case."""
import sys
sys.path.insert(0, '.')
from reasoners.cryptarithm_v3 import reasoning_cryptarithm_v3, solve_v3
from reasoners.cryptarithm_v2 import official_verify
from reasoners.store_types import Problem
from reasoning import extract_answer
from pathlib import Path
import json

problems = []
for path in sorted(Path('problems').glob('*.jsonl')):
    payload = json.loads(path.read_text().splitlines()[0])
    if payload['id'] == '0e2d6796':
        problems.append(Problem.from_payload(payload))
        break
p = problems[0]
r = solve_v3(p)
print(f'p.answer: {p.answer!r}')
print(f'v3 status: {r.status}, ans: {r.final_answer!r}')
t = reasoning_cryptarithm_v3(p)
print(f'text exists: {t is not None}')
s = extract_answer(t) if t else ''
print(f'submission: {s!r}')
print(f'verify: {official_verify(p.answer, s) if s else False}')
print('last 200 chars of text:')
print(t[-200:] if t else 'None')
