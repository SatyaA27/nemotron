#!/usr/bin/env python3
"""
Create smoke-test prediction JSONL files for validating score_outputs.py.

Usage:
    python3 eval/make_smoke_predictions.py \
      --benchmark eval/data/public_diagnostic.jsonl \
      --output eval/results/oracle_predictions.jsonl \
      --mode oracle
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("oracle", "empty", "one_wrong"), default="oracle")
    args = parser.parse_args()

    problems = load_jsonl(args.benchmark)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as f:
        for i, problem in enumerate(problems):
            answer = str(problem["answer"])
            if args.mode == "oracle":
                output = rf"Reasoning smoke test. \boxed{{{answer}}}"
            elif args.mode == "empty":
                output = "No boxed answer."
            else:
                output = (
                    r"Intentional incorrect smoke test. \boxed{definitely_wrong}"
                    if i == 0
                    else rf"Reasoning smoke test. \boxed{{{answer}}}"
                )
            f.write(json.dumps({"id": str(problem["id"]), "output": output}) + "\n")

    print(f"Wrote {len(problems)} {args.mode} predictions to {args.output}")


if __name__ == "__main__":
    main()
