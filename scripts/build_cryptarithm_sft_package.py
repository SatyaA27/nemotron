"""Build a verified cryptarithm SFT trainer package.

The generated cryptarithm rows are solved by the external v2 symbolic reasoner
and independently checked against the hidden arithmetic rule before they are
tokenized into the same corpus format consumed by
``scripts/kaggle_train_lora.py``.

Usage:
    uv run python scripts/build_cryptarithm_sft_package.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer  # type: ignore[import-untyped]
from transformers import AutoTokenizer  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus import PROMPT_SUFFIX, build_segments  # noqa: E402
from reasoners.cryptarithm import (  # noqa: E402
    _extract_answer,
    reasoning_cryptarithm_v1,
)
from reasoners.cryptarithm_v2 import (  # noqa: E402
    Operator,
    apply_preprocess,
    eval_operator,
    official_verify,
    render_trace,
    solve_v2,
)
from reasoners.store_types import Example, Problem  # noqa: E402

DEFAULT_PACKAGE = ROOT / "kaggle_packages" / "cryptarithm_specialist_v1_trainer"
DEFAULT_ZIP = ROOT / "kaggle_packages" / "cryptarithm_specialist_v1_trainer.zip"
TOKEN_LIMIT = 8192
CRYPT_CATEGORIES = ("cryptarithm_deduce", "cryptarithm_guess")
GENERATION_OPS: tuple[Operator, ...] = ("mul", "mul+1", "mul-1")
REPLAY_CATEGORIES = (
    "bit_manipulation",
    "cipher",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "gravity",
    "numeral",
    "unit_conversion",
)
REPLAY_QUOTAS = {
    "bit_manipulation": 118,
    "cipher": 116,
    "equation_numeric_deduce": 44,
    "equation_numeric_guess": 10,
    "gravity": 118,
    "numeral": 116,
    "unit_conversion": 118,
}
SYMBOL_ALPHABET = list("!\"#$%&'()[]{}<>?@^_`~:;|/\\")
OP_SYMBOLS = list("+-*=")


@dataclass(frozen=True)
class AcceptedExample:
    problem: Problem
    reasoning_text: str
    source: str
    operator: str
    preprocess: str
    candidate_index: int | None = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_train_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {str(row["id"]): row for row in csv.DictReader(f)}


def _prompt_for(problem: Problem) -> str:
    lines = [
        "In Alice's Wonderland, a secret set of transformation rules is applied to equations. Below are a few examples:"
    ]
    for example in problem.examples:
        lines.append(f"{example.input_value} = {example.output_value}")
    lines.append(f"Now, determine the result for: {problem.question}")
    return "\n".join(lines)


def _encode_result(
    value: int | str, digit_to_symbol: dict[int, str], branch: str
) -> str:
    encoded = apply_preprocess(value, branch)  # type: ignore[arg-type]
    sign = "-" if encoded.startswith("-") else ""
    digits = encoded[1:] if sign else encoded
    return sign + "".join(digit_to_symbol[int(ch)] for ch in digits)


def _make_input(a: int, b: int, op_symbol: str, digit_to_symbol: dict[int, str]) -> str:
    a_text = f"{a:02d}"
    b_text = f"{b:02d}"
    return (
        digit_to_symbol[int(a_text[0])]
        + digit_to_symbol[int(a_text[1])]
        + op_symbol
        + digit_to_symbol[int(b_text[0])]
        + digit_to_symbol[int(b_text[1])]
    )


def _sample_valid_operands(rng: random.Random, op_name: Operator) -> tuple[int, int]:
    for _ in range(200):
        a = rng.randrange(0, 100)
        b = rng.randrange(0, 100)
        raw = eval_operator(op_name, a, b)
        if raw is None:
            continue
        if op_name in GENERATION_OPS and not (1000 <= int(raw) <= 9999):
            continue
        return a, b
    raise RuntimeError(f"could not sample operands for {op_name}")


def _build_candidate(
    *,
    rng: random.Random,
    idx: int,
    category: str,
    op_name: Operator,
    branch: str,
    n_examples: int,
) -> Problem:
    digit_symbols = rng.sample(SYMBOL_ALPHABET, 10)
    digit_to_symbol = dict(enumerate(digit_symbols))
    op_symbol = OP_SYMBOLS[idx % len(OP_SYMBOLS)]
    examples: list[Example] = []
    used_inputs: set[str] = set()
    for _ in range(n_examples):
        for _attempt in range(200):
            a, b = _sample_valid_operands(rng, op_name)
            input_value = _make_input(a, b, op_symbol, digit_to_symbol)
            if input_value not in used_inputs:
                break
        used_inputs.add(input_value)
        raw = eval_operator(op_name, a, b)
        if raw is None:
            raise RuntimeError("unexpected invalid sampled operands")
        examples.append(
            Example(input_value, _encode_result(raw, digit_to_symbol, branch))
        )

    for _ in range(200):
        qa, qb = _sample_valid_operands(rng, op_name)
        question = _make_input(qa, qb, op_symbol, digit_to_symbol)
        if question not in used_inputs:
            break
    qraw = eval_operator(op_name, qa, qb)
    if qraw is None:
        raise RuntimeError("unexpected invalid query operands")
    answer = _encode_result(qraw, digit_to_symbol, branch)
    pid_src = json.dumps(
        {
            "category": category,
            "examples": [example.to_payload() for example in examples],
            "question": question,
            "answer": answer,
            "op": op_name,
            "branch": branch,
        },
        sort_keys=True,
    )
    pid = "cryptv2_" + hashlib.sha256(pid_src.encode()).hexdigest()[:16]
    return Problem(
        id=pid,
        category=category,  # type: ignore[arg-type]
        examples=examples,
        question=question,
        answer=answer,
        prompt="",
    )


def _independently_verify_generated(problem: Problem, result_answer: str) -> bool:
    return official_verify(problem.answer, result_answer)


def _accepted_generated(
    *,
    candidate_count: int,
    target_accepts: int,
    seed: int,
    timeout_s: float,
) -> tuple[list[AcceptedExample], dict[str, Any]]:
    rng = random.Random(seed)
    accepted: list[AcceptedExample] = []
    duplicate_prompts = 0
    conflicting_prompts = 0
    seen_prompt_answers: dict[str, str] = {}
    status_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    op_counts: Counter[str] = Counter()
    branch_counts: Counter[str] = Counter()

    for idx in range(candidate_count):
        if len(accepted) >= target_accepts:
            break
        category = CRYPT_CATEGORIES[idx % len(CRYPT_CATEGORIES)]
        op_name = GENERATION_OPS[idx % len(GENERATION_OPS)]
        branch = "swap" if idx % 11 == 0 else "none"
        n_examples = 3 + (idx % 3)
        problem = _build_candidate(
            rng=rng,
            idx=idx,
            category=category,
            op_name=op_name,
            branch=branch,
            n_examples=n_examples,
        )
        problem.prompt = _prompt_for(problem)
        prior = seen_prompt_answers.get(problem.prompt)
        if prior is not None:
            if prior == problem.answer:
                duplicate_prompts += 1
            else:
                conflicting_prompts += 1
            continue
        seen_prompt_answers[problem.prompt] = problem.answer

        result = solve_v2(problem, expected_answer=problem.answer, timeout_s=timeout_s)
        status_counts[result.status] += 1
        if result.status != "solved" or result.final_answer is None:
            continue
        if not _independently_verify_generated(problem, result.final_answer):
            status_counts["independent_verifier_failed"] += 1
            continue
        trace = render_trace(result, style="compact")
        accepted.append(
            AcceptedExample(
                problem=problem,
                reasoning_text=trace,
                source="generated",
                operator=str(op_name),
                preprocess=branch,
                candidate_index=idx,
            )
        )
        category_counts[category] += 1
        op_counts[str(op_name)] += 1
        branch_counts[branch] += 1

    generated_count = min(candidate_count, idx + 1 if candidate_count else 0)
    stats = {
        "generated_candidates": generated_count,
        "accepted": len(accepted),
        "acceptance_rate": len(accepted) / generated_count if generated_count else 0.0,
        "status_counts": dict(sorted(status_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "operator_counts": dict(sorted(op_counts.items())),
        "preprocess_counts": dict(sorted(branch_counts.items())),
        "duplicate_prompts_removed": duplicate_prompts,
        "conflicting_prompts_removed": conflicting_prompts,
        "unique_generated_problems": len({row.problem.id for row in accepted}),
    }
    return accepted, stats


def _accepted_public(
    timeout_s: float, public_limit: int | None
) -> tuple[list[AcceptedExample], dict[str, Any]]:
    accepted: list[AcceptedExample] = []
    status_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    scanned = 0
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        payload = json.loads(path.read_text().splitlines()[0])
        if payload["category"] not in CRYPT_CATEGORIES:
            continue
        if public_limit is not None and scanned >= public_limit:
            break
        scanned += 1
        problem = Problem.from_payload(payload)
        problem.prompt = _prompt_for(problem)
        result = solve_v2(problem, expected_answer=problem.answer, timeout_s=timeout_s)
        status_counts[f"v2:{result.status}"] += 1
        if result.status == "solved" and result.final_answer is not None:
            accepted.append(
                AcceptedExample(
                    problem=problem,
                    reasoning_text=render_trace(result, style="compact"),
                    source="public_v2",
                    operator="mixed",
                    preprocess=str(result.preprocess_branch),
                )
            )
            category_counts[problem.category] += 1
            continue
        v1_text = reasoning_cryptarithm_v1(problem)
        if v1_text is None:
            continue
        v1_answer = _extract_answer(v1_text)
        if official_verify(problem.answer, v1_answer):
            status_counts["v1_fallback:solved"] += 1
            accepted.append(
                AcceptedExample(
                    problem=problem,
                    reasoning_text=v1_text,
                    source="public_v1_fallback",
                    operator="mixed",
                    preprocess="legacy",
                )
            )
            category_counts[problem.category] += 1
    stats = {
        "scanned": scanned,
        "accepted": len(accepted),
        "category_counts": dict(sorted(category_counts.items())),
        "status_counts": dict(sorted(status_counts.items())),
    }
    return accepted, stats


def _tokenize_row(
    *,
    problem: Problem,
    reasoning_text: str,
    tokenizer: Tokenizer,
    chat_tokenizer: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    messages = [{"role": "user", "content": problem.prompt + PROMPT_SUFFIX}]
    prompt_ids = chat_tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    completion_text = (
        f"{reasoning_text.rstrip()}\n</think>\n\\boxed{{{problem.answer}}}<|im_end|>"
    )
    completion_ids = tokenizer.encode(completion_text, add_special_tokens=False).ids
    tokens = list(prompt_ids) + list(completion_ids)
    mask = [0] * len(prompt_ids) + [1] * len(completion_ids)
    if len(tokens) > TOKEN_LIMIT:
        tokens = tokens[:TOKEN_LIMIT]
        mask = mask[:TOKEN_LIMIT]
    segments = build_segments(tokens, mask)
    return segments, {
        "problem_id": problem.id,
        "segment": "synthetic.jsonl",
        "category": problem.category,
        "masked_token_count": len(mask) - sum(mask),
        "unmasked_token_count": sum(mask),
        "token_count": len(tokens),
        "answer": problem.answer,
        "included": True,
    }


def _copy_replay_rows(
    *,
    package_root: Path,
    rows: list[dict[str, Any]],
    train_rows: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    selected: list[dict[str, Any]] = []
    selected_train: dict[str, dict[str, str]] = {}
    for category, quota in REPLAY_QUOTAS.items():
        category_rows = [
            row
            for row in rows
            if row.get("included", True) and row.get("category") == category
        ][:quota]
        if len(category_rows) != quota:
            raise ValueError(
                f"not enough replay rows for {category}: {len(category_rows)} < {quota}"
            )
        for row in category_rows:
            pid = str(row["problem_id"])
            selected.append(row)
            selected_train[pid] = train_rows[pid]
    return selected, selected_train


def _write_package_data(
    *,
    package_root: Path,
    accepted: list[AcceptedExample],
    replay_rows: list[dict[str, Any]],
    replay_train: dict[str, dict[str, str]],
    stats: dict[str, Any],
) -> None:
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    chat_tokenizer = AutoTokenizer.from_pretrained(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", trust_remote_code=True
    )
    old_corpus = package_root / "corpus"
    tmp_corpus = package_root / "corpus.tmp"
    if tmp_corpus.exists():
        shutil.rmtree(tmp_corpus)
    tmp_corpus.mkdir(parents=True)

    corpus_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, str]] = []
    problems_rows: list[dict[str, str]] = []

    for item in accepted:
        segments, row = _tokenize_row(
            problem=item.problem,
            reasoning_text=item.reasoning_text,
            tokenizer=tokenizer,
            chat_tokenizer=chat_tokenizer,
        )
        problem_dir = tmp_corpus / item.problem.id
        problem_dir.mkdir(parents=True)
        with (problem_dir / "synthetic.jsonl").open("w") as f:
            for segment in segments:
                f.write(json.dumps(segment) + "\n")
        corpus_rows.append(row)
        train_rows.append(
            {
                "id": item.problem.id,
                "prompt": item.problem.prompt,
                "answer": item.problem.answer,
            }
        )
        problems_rows.append(
            {
                "id": item.problem.id,
                "category": item.problem.category,
                "status": "rule_found",
                "submission": item.problem.answer,
            }
        )

    for row in replay_rows:
        pid = str(row["problem_id"])
        src = old_corpus / pid / str(row["segment"])
        dst_dir = tmp_corpus / pid
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / str(row["segment"]))
        corpus_rows.append(row)
        train_rows.append(replay_train[pid])
        problems_rows.append(
            {
                "id": pid,
                "category": str(row["category"]),
                "status": "rule_found",
                "submission": str(row.get("answer", "")),
            }
        )

    ids = [str(row["problem_id"]) for row in corpus_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate problem_id in rebuilt corpus")

    tmp_index = package_root / "corpus.jsonl.tmp"
    with tmp_index.open("w") as f:
        for row in corpus_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    tmp_train = package_root / "train.csv.tmp"
    with tmp_train.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "prompt", "answer"])
        writer.writeheader()
        writer.writerows(train_rows)
    tmp_problems = package_root / "problems.jsonl.tmp"
    with tmp_problems.open("w") as f:
        for row in problems_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    if old_corpus.exists():
        shutil.rmtree(old_corpus)
    tmp_corpus.rename(old_corpus)
    tmp_index.replace(package_root / "corpus.jsonl")
    tmp_train.replace(package_root / "train.csv")
    tmp_problems.replace(package_root / "problems.jsonl")

    with (package_root / "manifest.json").open("w") as f:
        f.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")


def _zip_package(package_root: Path, output_zip: Path) -> str:
    if output_zip.exists():
        output_zip.unlink()
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(package_root.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(package_root.parent).as_posix())
    return _sha256(output_zip)


def build(args: argparse.Namespace) -> dict[str, Any]:
    package_root = args.package_root
    old_rows = _jsonl_rows(package_root / "corpus.jsonl")
    old_train = _load_train_csv(package_root / "train.csv")
    replay_rows, replay_train = _copy_replay_rows(
        package_root=package_root, rows=old_rows, train_rows=old_train
    )

    generated, generated_stats = _accepted_generated(
        candidate_count=args.candidate_count,
        target_accepts=args.target_accepts,
        seed=args.seed,
        timeout_s=args.timeout_s,
    )
    public, public_stats = _accepted_public(
        timeout_s=args.timeout_s, public_limit=args.public_limit
    )
    accepted = generated + public

    target_counts = Counter(item.problem.category for item in accepted)
    replay_counts = Counter(str(row["category"]) for row in replay_rows)
    duplicate_ids_removed = 0
    conflicts_removed = generated_stats["conflicting_prompts_removed"]
    seen: set[str] = set()
    deduped: list[AcceptedExample] = []
    for item in accepted:
        if item.problem.id in seen:
            duplicate_ids_removed += 1
            continue
        seen.add(item.problem.id)
        deduped.append(item)
    accepted = deduped

    stats: dict[str, Any] = {
        "name": package_root.name,
        "preset": "cryptarithm_specialist_v1",
        "source": "verified cryptarithm v2 SFT rebuild",
        "selection_seed": args.seed,
        "generated_pool": generated_stats,
        "public_pool": public_stats,
        "cryptarithm_sft_rows": len(accepted),
        "target_rows": len(accepted),
        "target_categories": list(CRYPT_CATEGORIES),
        "target_breakdown": dict(sorted(target_counts.items())),
        "replay_rows": len(replay_rows),
        "replay_breakdown": dict(sorted(replay_counts.items())),
        "replay_quotas": REPLAY_QUOTAS,
        "total_rows": len(accepted) + len(replay_rows),
        "unique_problems": len({item.problem.id for item in accepted})
        + len({str(row["problem_id"]) for row in replay_rows}),
        "duplicate_or_conflicting_examples_removed": {
            "duplicate_prompt_same_answer": generated_stats[
                "duplicate_prompts_removed"
            ],
            "conflicting_prompt_answers": conflicts_removed,
            "duplicate_problem_ids": duplicate_ids_removed,
        },
        "replay_length_policy": "fit_only",
        "replay_quota_mode": "available_proportional_non_crypt",
        "notes": [
            "Generated target rows are accepted only when solve_v2 returns a unique verified answer.",
            "Replay rows are copied from the previous package for non-cryptarithm categories.",
        ],
    }
    _write_package_data(
        package_root=package_root,
        accepted=accepted,
        replay_rows=replay_rows,
        replay_train=replay_train,
        stats=stats,
    )
    zip_sha = _zip_package(package_root, args.output_zip)
    stats["zip_artifact"] = {
        "path": str(args.output_zip),
        "sha256": zip_sha,
        "bytes": args.output_zip.stat().st_size,
    }
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--output-zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--candidate-count", type=int, default=2500)
    parser.add_argument("--target-accepts", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--timeout-s", type=float, default=1.0)
    parser.add_argument("--public-limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    stats = build(parse_args())
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
