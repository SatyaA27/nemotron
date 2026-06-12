"""Inspect cryptarithm_guess problems for solvability."""
import sys
from pathlib import Path
import json

sys.path.insert(0, '.')

from reasoners.store_types import Problem


def main() -> int:
    problems = []
    for path in sorted(Path('problems').glob('*.jsonl')):
        payload = json.loads(path.read_text().splitlines()[0])
        if payload['category'] == 'cryptarithm_guess':
            problems.append(Problem.from_payload(payload))

    # Check 30 first
    sample = problems[:30]
    print(f'cryptarithm_guess total: {len(problems)}')
    print('First 5 examples:')
    for p in sample[:5]:
        print(f"  {p.id}: question={p.question!r} answer={p.answer!r}")
        for ex in p.examples[:3]:
            print(f"    {ex.input_value} -> {ex.output_value!r}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
