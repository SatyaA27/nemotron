#!/usr/bin/env python3
from __future__ import annotations

import py_compile
import re
import sys
import tempfile
from argparse import Namespace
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
    "scripts/train_rl.py",
    "scripts/build_submission.py",
    "scripts/test_packaging_smoke.py",
    "scripts/test_rollout_smoke.py",
    "scripts/test_sft_freeze.py",
    "scripts/test_training_smoke.py",
    "scripts/subprocess_import_preflight.py",
    "scripts/validate_offline_requirements.py",
    "requirements-kaggle-offline.txt",
    "README_KAGGLE.md",
    "KAGGLE_CELLS.md",
    "README.md",
    "corpus.jsonl",
    "problems.jsonl",
    "train.csv",
    "manifest.json",
]


def validate_readme_references() -> None:
    docs = [
        ROOT / "README.md",
        ROOT / "README_KAGGLE.md",
        ROOT / "KAGGLE_CELLS.md",
        ROOT / "scripts" / "README.md",
    ]
    checked: set[str] = set()
    for doc in docs:
        if not doc.exists():
            continue
        text = doc.read_text(encoding="utf-8")
        for match in re.finditer(r"`([^`]+)`|\"([^\"]+)\"", text):
            raw = match.group(1) or match.group(2) or ""
            for token in raw.split():
                token = token.strip("'\".,:;()")
                if not token:
                    continue
                if token.startswith("$") or token.startswith("/") or "://" in token:
                    continue
                top_level_files = {
                    "corpus.jsonl",
                    "problems.jsonl",
                    "train.csv",
                    "manifest.json",
                    "requirements-kaggle-offline.txt",
                    "README.md",
                    "README_KAGGLE.md",
                    "KAGGLE_CELLS.md",
                }
                if token.startswith("scripts/") or token in top_level_files:
                    candidate = ROOT / token
                    checked.add(token)
                    if not candidate.exists():
                        raise FileNotFoundError(
                            f"{doc.name} references missing package path: {token}"
                        )
    if not checked:
        raise RuntimeError("No README package-path references were validated")


def main() -> int:
    missing = [rel for rel in REQUIRED if not (ROOT / rel).exists()]
    if missing:
        raise FileNotFoundError("Missing required package files: " + ", ".join(missing))
    validate_readme_references()
    for script in sorted((ROOT / "scripts").glob("*.py")):
        py_compile.compile(str(script), doraise=True)
    corpus_rows = sum(
        1
        for line in (ROOT / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    prompt_rows = (
        sum(
            1
            for line in (ROOT / "train.csv").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        - 1
    )
    if corpus_rows == 0 or prompt_rows == 0:
        raise RuntimeError("corpus.jsonl and train.csv must be nonempty")
    from scripts.rl_common import load_corpus

    entries = load_corpus(ROOT / "corpus.jsonl", ROOT / "train.csv")
    if not entries or not all(e.problem_text for e in entries):
        raise RuntimeError("Prompt loader returned empty problem text")
    from scripts.run_rl_loop import cleanup_after_step

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        initial = run_dir / "adapters" / "initial" / "adapter"
        step0_adapter = run_dir / "steps" / "step_000" / "train" / "adapter"
        step1_adapter = run_dir / "steps" / "step_001" / "train" / "adapter"
        rollout_dir = run_dir / "steps" / "step_001" / "rollout"
        for path in (initial, step0_adapter, step1_adapter, rollout_dir):
            path.mkdir(parents=True, exist_ok=True)
        (rollout_dir / "rollouts.jsonl").write_text("{}\n", encoding="utf-8")
        state = {
            "current_adapter_dir": str(step1_adapter),
            "steps_detail": [
                {"step": 0, "adapter_dir": str(step0_adapter)},
                {"step": 1, "adapter_dir": str(step1_adapter)},
            ],
        }
        cleanup_after_step(
            Namespace(run_dir=run_dir, keep_rollouts=False, keep_last_adapters=1),
            state,
            1,
            rollout_dir,
        )
        assert not initial.exists()
        assert not step0_adapter.exists()
        assert step1_adapter.exists()
        assert not (rollout_dir / "rollouts.jsonl").exists()
    print(
        f"OK packaging smoke: {corpus_rows} corpus rows, "
        f"{prompt_rows} prompt rows, {len(entries)} loaded entries"
    )
    # Run the SFT freeze + token-alignment + packaging tests in-process so
    # `python scripts/test_packaging_smoke.py` exercises every invariant
    # the SFT patch is enforcing.
    import test_sft_freeze

    test_sft_freeze.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
