"""Inspect bit_manipulation reasoner trace for 04d8c3e6 — see full output."""
import sys
sys.path.insert(0, '.')
from reasoners.bit_manipulation import reasoning_bit_manipulation
from reasoners.store_types import Problem
from pathlib import Path
import json
p = None
for path in sorted(Path('problems').glob('*.jsonl')):
    payload = json.loads(path.read_text().splitlines()[0])
    if payload['id'] == '04d8c3e6':
        p = Problem.from_payload(payload)
        break
t = reasoning_bit_manipulation(p)
print('len:', len(t) if t else 'None')
print('last 1000 chars:')
print(t[-1000:] if t else 'None')
print('---')
print('first 200 chars:')
print(t[:200] if t else 'None')
