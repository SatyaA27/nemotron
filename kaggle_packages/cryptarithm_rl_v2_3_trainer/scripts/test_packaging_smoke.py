#!/usr/bin/env python3
from __future__ import annotations

import py_compile
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REQUIRED = [
    "scripts/bootstrap_kaggle_env.sh",
    "scripts/preflight_kaggle.py",
    "scripts/apply_kaggle_compat_patches.py",
    "scripts/run_rollout_step.py",
    "scripts/run_training_step.py",
    "scripts/run_rl_loop.py",
    "scripts/build_submission.py",
    "scripts/test_packaging_smoke.py",
    "scripts/test_rollout_smoke.py",
    "scripts/test_training_smoke.py",
    "scripts/subprocess_import_preflight.py",
    "scripts/validate_offline_requirements.py",
    "requirements-kaggle-offline.txt",
    "README_KAGGLE.md",
    "corpus.jsonl",
    "problems.jsonl",
    "train.csv",
    "manifest.json",
]


def main() -> int:
    missing = [rel for rel in REQUIRED if not (ROOT / rel).exists()]
    if missing:
        raise FileNotFoundError("Missing required package files: " + ", ".join(missing))
    for script in sorted((ROOT / "scripts").glob("*.py")):
        py_compile.compile(str(script), doraise=True)
    corpus_rows = sum(1 for line in (ROOT / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    problem_rows = sum(1 for line in (ROOT / "problems.jsonl").read_text(encoding="utf-8").splitlines() if line.strip())
    if corpus_rows == 0 or problem_rows == 0:
        raise RuntimeError("corpus.jsonl and problems.jsonl must be nonempty")
    from scripts.rl_common import load_corpus

    entries = load_corpus(ROOT / "corpus.jsonl", ROOT / "problems.jsonl")
    if not entries or not all(e.problem_text for e in entries):
        raise RuntimeError("Prompt loader returned empty problem text")
    print(
        f"OK packaging smoke: {corpus_rows} corpus rows, "
        f"{problem_rows} prompt rows, {len(entries)} loaded entries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
