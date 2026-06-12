#!/usr/bin/env python3
"""Build the deterministic held-out canary set (data prep, local only).

Selects 32 solver-verified public benchmark problems (4 per category) from
problems.jsonl / problems/<pid>.jsonl that are provably disjoint from the
1600 packaged training rows, and writes them to:

    canary/heldout_canary_v1.jsonl

Exclusion checks against the packaged training corpus:
- problem identity (problem_id present in the packaged corpus.jsonl),
- exact prompt match against safe_mix_preview/selected_rows.jsonl,
- whitespace/case-normalized prompt match against the same.

Row quality gates:
- problems.jsonl status must be "rule_found" (repo solver verified the rule),
- the solver submission must verify against the stored answer using the
  package's vendored compare_answer (identical to reasoning.py),
- the answer must not contain '{' or '}' (unscoreable by the official
  last-\\boxed{...} metric extraction),
- no duplicate or conflicting prompt->answer pairs within the canary.

Usage (from repository root):
    uv run --frozen python \
        kaggle_packages/diverse_reasoning_sft_v1_trainer/scripts/build_canary_heldout_v1.py
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PACKAGE_DIR.parent.parent
PROBLEMS_INDEX = REPO_ROOT / "problems.jsonl"
PROBLEMS_DIR = REPO_ROOT / "problems"
REPO_CORPUS_INDEX = REPO_ROOT / "corpus.jsonl"
SELECTED_ROWS = (
    REPO_ROOT
    / "data_candidate_pools/diverse_reasoning_v1/safe_mix_preview/selected_rows.jsonl"
)
PACKAGE_CORPUS_INDEX = PACKAGE_DIR / "corpus.jsonl"
OUT_CANARY = PACKAGE_DIR / "canary" / "heldout_canary_v1.jsonl"

SELECTION_SEED = 20260611
CANARY_PER_CATEGORY = 4
CANARY_CATEGORIES = (
    "bit_manipulation",
    "cryptarithm_guess",
    "cryptarithm_deduce",
    "cipher",
    "gravity",
    "unit_conversion",
    "numeral",
    "equation_numeric_deduce",
)


class BuildError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[build_canary] {message}", flush=True)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt).strip().lower()


def load_trainer_module():
    spec = importlib.util.spec_from_file_location(
        "kaggle_train_lora_canary_build",
        PACKAGE_DIR / "scripts" / "kaggle_train_lora.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    trainer = load_trainer_module()
    compare_answer = trainer.compare_answer

    selected_rows = load_jsonl(SELECTED_ROWS)
    if len(selected_rows) != 1600:
        raise BuildError(f"expected 1600 selected rows, found {len(selected_rows)}")
    package_index = load_jsonl(PACKAGE_CORPUS_INDEX)
    if len(package_index) != 1600:
        raise BuildError(
            f"expected 1600 packaged corpus rows, found {len(package_index)}"
        )
    training_pids = {row["problem_id"] for row in package_index}
    training_pids |= {row["problem_id"] for row in selected_rows}
    training_prompts = {row["prompt"] for row in selected_rows}
    training_prompts_normalized = {
        normalize_prompt(row["prompt"]) for row in selected_rows
    }
    repo_corpus_pids = {row["problem_id"] for row in load_jsonl(REPO_CORPUS_INDEX)}

    index_rows = load_jsonl(PROBLEMS_INDEX)
    candidates_by_category: dict[str, list[dict]] = {
        category: [] for category in CANARY_CATEGORIES
    }
    for row in index_rows:
        category = row["category"]
        if category in candidates_by_category and row.get("status") == "rule_found":
            candidates_by_category[category].append(row)

    rng = random.Random(SELECTION_SEED)
    canary_rows: list[dict] = []
    canary_prompts: set[str] = set()
    canary_prompts_normalized: dict[str, str] = {}

    for category in CANARY_CATEGORIES:
        candidates = sorted(candidates_by_category[category], key=lambda r: r["id"])
        rng.shuffle(candidates)
        picked = 0
        for index_row in candidates:
            if picked == CANARY_PER_CATEGORY:
                break
            pid = index_row["id"]
            if pid in training_pids:
                continue
            problem_path = PROBLEMS_DIR / f"{pid}.jsonl"
            if not problem_path.is_file():
                continue
            problem = json.loads(problem_path.read_text().splitlines()[0])
            prompt = str(problem["prompt"])
            answer = str(problem["answer"]).strip()
            normalized = normalize_prompt(prompt)
            if not prompt or not answer:
                continue
            # Unscoreable by the official last-\boxed{[^}]*} extraction.
            if "{" in answer or "}" in answer:
                continue
            if prompt in training_prompts:
                continue
            if normalized in training_prompts_normalized:
                continue
            if prompt in canary_prompts or normalized in canary_prompts_normalized:
                continue
            submission = str(index_row.get("submission", "")).strip()
            if not submission or not compare_answer(answer, submission):
                continue
            canary_prompts.add(prompt)
            canary_prompts_normalized[normalized] = answer.lower()
            canary_rows.append(
                {
                    "id": f"canary_{category}_{picked + 1:02d}",
                    "category": category,
                    "prompt": prompt,
                    "answer": answer,
                    "provenance": {
                        "problem_id": pid,
                        "source_file": f"problems/{pid}.jsonl",
                        "problems_index_status": "rule_found",
                        "solver_submission_verified": True,
                        "in_repo_corpus": pid in repo_corpus_pids,
                        "selection_seed": SELECTION_SEED,
                        "builder": "scripts/build_canary_heldout_v1.py",
                    },
                }
            )
            picked += 1
        if picked != CANARY_PER_CATEGORY:
            raise BuildError(
                f"only found {picked}/{CANARY_PER_CATEGORY} eligible canary "
                f"rows for {category}"
            )

    if len(canary_rows) != CANARY_PER_CATEGORY * len(CANARY_CATEGORIES):
        raise BuildError(f"expected 32 canary rows, built {len(canary_rows)}")
    seen: dict[str, str] = {}
    for row in canary_rows:
        key = normalize_prompt(row["prompt"])
        answer = str(row["answer"]).strip().lower()
        if seen.get(key, answer) != answer:
            raise BuildError(f"conflicting prompt->answer pair for {row['id']}")
        seen[key] = answer
    if len(seen) != len(canary_rows):
        raise BuildError("duplicate normalized prompts in canary selection")

    OUT_CANARY.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CANARY, "w") as f:
        for row in canary_rows:
            json.dump(row, f)
            f.write("\n")
    log(f"wrote {len(canary_rows)} canary rows to {OUT_CANARY}")
    for category in CANARY_CATEGORIES:
        pids = [
            row["provenance"]["problem_id"]
            for row in canary_rows
            if row["category"] == category
        ]
        log(f"  {category}: {pids}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
