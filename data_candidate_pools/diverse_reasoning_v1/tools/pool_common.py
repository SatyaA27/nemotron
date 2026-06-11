"""Shared helpers for the diverse_reasoning_v1 candidate pool.

Data-only tooling. Never imports trainer / RL / Kaggle packaging code.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

POOL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = POOL_DIR.parent.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TARGET_CATEGORIES = ("bit_manipulation", "cryptarithm_guess", "cryptarithm_deduce")

# Exact official prompt templates (verified to reconstruct 823/823 cryptarithm
# and 1602/1602 bit_manipulation official prompts byte-for-byte).
CRYPTARITHM_PROMPT_HEAD = (
    "In Alice's Wonderland, a secret set of transformation rules is applied "
    "to equations. Below are a few examples:\n"
)
BIT_PROMPT_HEAD = (
    "In Alice's Wonderland, a secret bit manipulation rule transforms 8-bit "
    "binary numbers. The transformation involves operations like bit shifts, "
    "rotations, XOR, AND, OR, NOT, and possibly majority or choice functions."
    "\n\n"
)

# Symbol alphabets observed in the official problems.
DIGIT_SYMBOL_ALPHABET = list("!\"#$%&'()*+/:<>?@[\\]^`{|}")  # 25 symbols, no '-'
OP_SYMBOL_ALPHABET = list("!\"#$%&'()*+-/:<>?@[\\]^`{|}")  # includes '-'


def cryptarithm_prompt(examples: list[tuple[str, str]], question: str) -> str:
    lines = "\n".join(f"{i} = {o}" for i, o in examples)
    return (
        CRYPTARITHM_PROMPT_HEAD + lines + f"\nNow, determine the result for: {question}"
    )


def bit_prompt(examples: list[tuple[str, str]], question: str) -> str:
    lines = "\n".join(f"{i} -> {o}" for i, o in examples)
    return (
        BIT_PROMPT_HEAD
        + "Here are some examples of input -> output:\n"
        + lines
        + f"\n\nNow, determine the output for: {question}"
    )


def normalize_prompt(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt).strip().lower()


def normalize_answer(answer: str) -> str:
    return answer.strip().lower()


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(normalize_prompt(prompt).encode()).hexdigest()[:16]


def problem_identity(
    category: str, examples: list[tuple[str, str]], question: str
) -> str:
    """Stable symbol-renaming-invariant problem identity.

    Symbols are canonicalized in first-appearance order so that two problems
    that differ only by a symbol relabeling collide.
    """
    labels: dict[str, str] = {}

    def canon(text: str) -> str:
        out = []
        for ch in text:
            if ch in "01-":  # literal sign / binary digits stay as-is
                out.append(ch)
                continue
            if ch not in labels:
                labels[ch] = chr(ord("A") + len(labels))
            out.append(labels[ch])
        return "".join(out)

    parts = [category]
    for i, o in examples:
        parts.append(canon(i) + "=" + canon(o))
    parts.append("?" + canon(question))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def make_problem_id(category: str, prompt: str) -> str:
    return (
        "drv1_" + hashlib.sha256((category + "\x00" + prompt).encode()).hexdigest()[:12]
    )


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def git_head_commit() -> str:
    import subprocess

    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def load_existing_corpus_keys() -> dict[str, set[str]]:
    """Normalized-prompt hashes and problem identities of the existing corpus."""
    prompt_hashes: set[str] = set()
    identities: set[str] = set()
    problems_dir = REPO_ROOT / "problems"
    for line in open(REPO_ROOT / "problems.jsonl"):
        d = json.loads(line)
        p = json.loads(open(problems_dir / f"{d['id']}.jsonl").readline())
        prompt_hashes.add(prompt_hash(p["prompt"]))
        examples = [(e["input_value"], e["output_value"]) for e in p["examples"]]
        identities.add(problem_identity(p["category"], examples, str(p["question"])))
    return {"prompt_hashes": prompt_hashes, "identities": identities}
