"""Show the last part of v3 text for 0454705a."""
import sys
sys.path.insert(0, '.')
from reasoners.cryptarithm_v3 import reasoning_cryptarithm_v3
from reasoners.store_types import Problem
from pathlib import Path
import json

problems = []
for path in sorted(Path('problems').glob('*.jsonl')):
    payload = json.loads(path.read_text().splitlines()[0])
    if payload['id'] == '0454705a':
        problems.append(Problem.from_payload(payload))
        break
p = problems[0]
t = reasoning_cryptarithm_v3(p)
print(t[-300:] if t else 'None')
