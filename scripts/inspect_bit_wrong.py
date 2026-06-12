"""Inspect bit_manipulation wrong cases to find common patterns."""
import sys
from pathlib import Path
import json

sys.path.insert(0, '.')

from reasoners.bit_manipulation import reasoning_bit_manipulation
from reasoners.cryptarithm_v2 import official_verify
from reasoners.store_types import Problem
from reasoning import extract_answer


def main() -> int:
    problems = []
    for path in sorted(Path('problems').glob('*.jsonl')):
        payload = json.loads(path.read_text().splitlines()[0])
        if payload['category'] == 'bit_manipulation':
            problems.append(Problem.from_payload(payload))

    no_text = 0
    wrong = 0
    correct = 0
    cases = {'no_text': [], 'wrong': []}
    for p in problems:
        t = reasoning_bit_manipulation(p)
        s = extract_answer(t) if t else ''
        if not t:
            no_text += 1
            cases['no_text'].append(p)
        elif official_verify(p.answer, s):
            correct += 1
        else:
            wrong += 1
            if len(cases['wrong']) < 30:
                cases['wrong'].append((p, t, s))

    print(f'bit_manipulation: total={len(problems)} correct={correct} wrong={wrong} no_text={no_text}')
    print()
    print('=== WRONG cases (first 15) ===')
    for p, t, s in cases['wrong'][:15]:
        print(f"  {p.id}: predicted={s!r} expected={p.answer!r}")
        # Check if the question matches the answer's first few bits
        q = p.question
        if len(q) == 8:
            print(f"    question: {q}")
            for ex in p.examples[:3]:
                print(f"    ex: {ex.input_value} -> {ex.output_value}")
    print()
    print('=== NO TEXT cases (first 5) ===')
    for p in cases['no_text'][:5]:
        print(f"  {p.id}: question={p.question!r}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
