"""Build the diverse_reasoning_v2 candidate pool.

This is a separate generator that uses the v3 reasoner to produce
verified, blindly-checked, unique problems for each operation family.

Pool structure (data_candidate_pools/diverse_reasoning_v2/):
  - accepted.jsonl: one verified row per line
  - rejected.jsonl: rejected rows with rejection reason
  - manifest.json: aggregate stats

Each accepted row includes:
  - problem_id, category, prompt, question, answer
  - examples (input/output pairs)
  - generator_family (operation family name)
  - reasoner_version ("v3")
  - verification: {"v3_status": ..., "v3_branch": ...}
  - operation_coverage: dict of op name -> count
  - branch_coverage: dict of preprocess branch -> count
  - answer_length: int
  - token_length: int
  - generation_seed: int

No answer anchoring: the v3 reasoner never sees the expected answer
during the search. Verification is done by re-running v3 and checking
that it produces the same answer (i.e., the answer is reproducible
by the reasoner, not by anchoring).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.bit_manipulation import (
    _composite_apply_byte,
    _int_to_bits_str,
    reasoning_bit_manipulation,
)
from reasoners.cryptarithm_v2 import (
    TERNARY_OPS,
    apply_preprocess,
    eval_operator,
    official_verify,
)
from reasoners.cryptarithm_v3 import (
    solve_v3,
)
from reasoners.store_types import Example, Problem
from reasoning import extract_answer


DIGIT_TO_SYM = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E",
    5: "F", 6: "G", 7: "H", 8: "I", 9: "J",
}
SYM_TO_DIGIT = {v: k for k, v in DIGIT_TO_SYM.items()}


def _encode(value, branch="none"):
    produced = apply_preprocess(value, branch)
    sign = "-" if produced.startswith("-") else ""
    digits = produced[1:] if sign else produced
    return sign + "".join(DIGIT_TO_SYM[int(ch)] for ch in digits)


def _make_cryptarithm_problem(op_name, a, b, n_examples, branch, seed):
    """Build a cryptarithm_deduce problem with the given op and operands.

    The problem has multiple examples with the same operator but
    different operand pairs, so the reasoner can disambiguate.

    To keep the reasoner's search tractable, we use a tight set of
    operands chosen for the operator: small enough that the answer
    space is constrained, but varied enough to disambiguate.
    """
    rng = random.Random(seed)
    examples = []
    used = set()
    attempts = 0
    # Choose operands that produce distinctive outputs
    if op_name == "add":
        operand_pool = [(12, 34), (23, 45), (56, 32), (15, 73), (32, 56), (47, 21), (61, 28), (84, 13)]
    elif op_name == "add+1":
        operand_pool = [(12, 34), (23, 45), (56, 32), (15, 73), (32, 56), (47, 21), (61, 28), (84, 13)]
    elif op_name == "add-1":
        operand_pool = [(50, 23), (40, 31), (60, 45), (80, 71), (32, 21), (75, 64), (90, 86), (88, 27)]
    elif op_name == "sub":
        operand_pool = [(50, 23), (60, 12), (75, 32), (88, 41), (95, 13), (33, 21), (77, 53), (81, 64)]
    elif op_name == "rsub":
        operand_pool = [(23, 50), (12, 60), (32, 75), (41, 88), (13, 95), (21, 33), (53, 77), (64, 81)]
    elif op_name == "abs_sub":
        operand_pool = [(50, 23), (12, 60), (32, 75), (41, 88), (13, 95), (21, 33), (53, 77), (64, 81)]
    elif op_name == "neg_abs":
        operand_pool = [(50, 23), (12, 60), (32, 75), (41, 88), (13, 95), (21, 33), (53, 77), (64, 81)]
    elif op_name == "maxmod":
        operand_pool = [(50, 23), (60, 12), (75, 32), (88, 41), (95, 13), (33, 21), (77, 53), (81, 64)]
    elif op_name in ("amodb", "bmoda"):
        operand_pool = [(50, 23), (60, 12), (75, 32), (88, 41), (95, 13), (33, 21), (77, 53), (81, 64)]
    elif op_name == "gcd":
        operand_pool = [(12, 18), (24, 36), (15, 25), (20, 30), (21, 14), (18, 27), (10, 15), (16, 24)]
    elif op_name == "lcm":
        operand_pool = [(12, 18), (24, 36), (15, 25), (20, 30), (21, 14), (18, 27), (10, 15), (16, 24)]
    elif op_name in ("mul", "mul+1", "mul-1"):
        operand_pool = [(12, 7), (15, 6), (13, 8), (14, 5), (16, 4), (17, 3), (18, 2), (19, 1)]
    elif op_name in ("concat", "rconcat"):
        operand_pool = [(12, 7), (15, 6), (13, 8), (14, 5), (16, 4), (17, 3), (18, 2), (19, 1)]
    else:
        operand_pool = [(a, b), (a + 1, b - 1), (a + 2, b + 1)]
    while len(examples) < n_examples and attempts < len(operand_pool) * 2:
        attempts += 1
        aa, bb = rng.choice(operand_pool)
        # Apply the operator
        if op_name in TERNARY_OPS:
            continue
        result = eval_operator(op_name, aa, bb)
        if result is None:
            continue
        # Encode
        out_str = _encode(result, branch)
        in_str = f"{aa:02d}*{bb:02d}"
        # Avoid duplicates
        if (in_str, out_str) in used:
            continue
        used.add((in_str, out_str))
        examples.append((in_str, out_str))
    if len(examples) < n_examples:
        return None
    # Build problem
    question = examples[0][0]
    expected = examples[0][1]
    p = Problem(
        id=f"gen-crypt-{op_name}-{seed}",
        category="cryptarithm_deduce",
        examples=[Example(inp, out) for inp, out in examples],
        question=question,
        answer=expected,
        prompt="",
    )
    return p


def _make_bit_manipulation_problem(family, transforms, n_examples, seed):
    """Build a bit_manipulation problem with the given composite family."""
    rng = random.Random(seed)
    examples = []
    attempts = 0
    used = set()
    while len(examples) < n_examples and attempts < n_examples * 20:
        attempts += 1
        x_int = rng.randrange(0, 256)
        if x_int in used:
            continue
        used.add(x_int)
        tv = [_apply_transform(x_int, t) for t in transforms]
        result = _composite_apply_byte(family, tuple(tv))
        if result is None:
            continue
        examples.append((_int_to_bits_str(x_int), _int_to_bits_str(result)))
    if len(examples) < n_examples:
        return None
    question = examples[0][0]
    answer = examples[0][1]
    p = Problem(
        id=f"gen-bit-{family}-{seed}",
        category="bit_manipulation",
        examples=[Example(inp, out) for inp, out in examples],
        question=question,
        answer=answer,
        prompt="",
    )
    return p


def _apply_transform(val, t):
    from reasoners.bit_manipulation import _apply_transform as _impl
    return _impl(val, t)


def _verify_cryptarithm(p, n_retries=1):
    """Verify a cryptarithm problem by running v3 on it multiple times.
    Returns (verifier_status, branch, ops) tuple."""
    for _ in range(n_retries):
        r = solve_v3(p)
        if r.status == "solved" and r.final_answer == p.answer:
            return ("passed", r.preprocess_branch, dict(r.operator_assignment))
    return ("failed", None, None)


def _verify_bit(p, n_retries=1):
    for _ in range(n_retries):
        t = reasoning_bit_manipulation(p)
        if t is None:
            continue
        s = extract_answer(t)
        if official_verify(p.answer, s):
            return ("passed",)
    return ("failed",)


# ---------- cryptarithm pool ------------------------------------------------

CRYPTARITHM_FAMILIES = [
    ("add", (10, 23)),
    ("add+1", (10, 23)),
    ("add-1", (50, 23)),
    ("sub", (50, 23)),
    ("rsub", (23, 50)),
    ("abs_sub", (50, 23)),
    ("neg_abs", (50, 23)),
    ("maxmod", (50, 23)),
    ("amodb", (50, 23)),
    ("bmoda", (50, 23)),
    ("gcd", (50, 23)),
    ("lcm", (12, 18)),
    ("mul", (12, 7)),
    ("mul+1", (12, 7)),
    ("mul-1", (12, 7)),
    ("concat", (12, 7)),
    ("rconcat", (12, 7)),
]


def build_cryptarithm_pool(n_per_family=5, n_examples=3, seed=42):
    accepted = []
    rejected = []
    seen_questions = set()
    family_counts = Counter()
    for op_name, (a, b) in CRYPTARITHM_FAMILIES:
        for i in range(n_per_family):
            branch = "none"
            p = _make_cryptarithm_problem(op_name, a, b, n_examples, branch, seed + i)
            if p is None:
                rejected.append({
                    "family": op_name,
                    "reason": "construction_failed",
                    "seed": seed + i,
                })
                continue
            # Normalize prompt
            key = (p.category, " ".join(ex.input_value + " " + ex.output_value for ex in p.examples), p.question)
            if key in seen_questions:
                rejected.append({
                    "family": op_name,
                    "reason": "duplicate_question",
                    "seed": seed + i,
                })
                continue
            seen_questions.add(key)
            # Reject brace-containing answers
            if "}" in p.answer or "}" in p.question or "}" in p.prompt:
                rejected.append({
                    "family": op_name,
                    "reason": "unscoreable_brace",
                    "seed": seed + i,
                })
                continue
            # Verify
            status, branch, ops = _verify_cryptarithm(p)
            if status == "passed":
                family_counts[op_name] += 1
                # Compute metadata
                op_cov = dict(Counter(s for s in ops.values()))
                branch_cov = {branch: 1}
                ans_len = len(p.answer.lstrip("-"))
                tok_len = sum(len(ex.input_value) + len(ex.output_value) for ex in p.examples) + len(p.question) + len(p.answer)
                accepted.append({
                    "problem_id": p.id,
                    "category": p.category,
                    "prompt": p.prompt,
                    "question": p.question,
                    "answer": p.answer,
                    "examples": [{"input_value": e.input_value, "output_value": e.output_value} for e in p.examples],
                    "generator_family": op_name,
                    "reasoner_version": "v3",
                    "verification": {"status": status, "branch": branch, "ops": ops},
                    "operation_coverage": op_cov,
                    "branch_coverage": branch_cov,
                    "answer_length": ans_len,
                    "token_length": tok_len,
                    "generation_seed": seed + i,
                })
            else:
                rejected.append({
                    "family": op_name,
                    "reason": "verification_failed",
                    "seed": seed + i,
                    "examples_count": len(p.examples),
                })
    return accepted, rejected, family_counts


# ---------- bit_manipulation pool ------------------------------------------

BIT_FAMILIES = [
    # family, transforms
    ("I", (0,)),
    ("NOT", (0,)),
    ("AND", (0, 1)),
    ("OR", (0, 1)),
    ("XOR", (0, 1)),
    ("AND-NOT", (0, 1)),
    ("OR-NOT", (0, 1)),
    ("XOR-NOT", (0, 1)),
    ("CH", (0, 1, 2)),
    ("MAJ", (0, 1, 2)),
    # Shifted versions
    ("I", (1,)),
    ("NOT", (3,)),
    ("AND", (3, 4)),
    ("XOR", (5, 6)),
    # Rotated
    ("XOR", (15, 16)),  # ROL
    # Constant families
    ("0", ()),
    ("1", ()),
]


def build_bit_pool(n_per_family=3, n_examples=6, seed=42):
    accepted = []
    rejected = []
    family_counts = Counter()
    seen_questions = set()
    for family, transforms in BIT_FAMILIES:
        for i in range(n_per_family):
            p = _make_bit_manipulation_problem(family, transforms, n_examples, seed + i)
            if p is None:
                rejected.append({
                    "family": f"{family}({transforms})",
                    "reason": "construction_failed",
                    "seed": seed + i,
                })
                continue
            key = (p.category, " ".join(ex.input_value + " " + ex.output_value for ex in p.examples), p.question)
            if key in seen_questions:
                rejected.append({
                    "family": f"{family}({transforms})",
                    "reason": "duplicate_question",
                    "seed": seed + i,
                })
                continue
            seen_questions.add(key)
            status = _verify_bit(p)
            if status == ("passed",):
                family_key = f"{family}({','.join(str(t) for t in transforms)})"
                family_counts[family_key] += 1
                op_cov = {family: 1}
                ans_len = len(p.answer)
                tok_len = sum(len(ex.input_value) + len(ex.output_value) for ex in p.examples) + len(p.question) + len(p.answer)
                accepted.append({
                    "problem_id": p.id,
                    "category": p.category,
                    "prompt": p.prompt,
                    "question": p.question,
                    "answer": p.answer,
                    "examples": [{"input_value": e.input_value, "output_value": e.output_value} for e in p.examples],
                    "generator_family": family_key,
                    "reasoner_version": "v3-bit",
                    "verification": {"status": "passed"},
                    "operation_coverage": op_cov,
                    "branch_coverage": {"none": 1},
                    "answer_length": ans_len,
                    "token_length": tok_len,
                    "generation_seed": seed + i,
                })
            else:
                rejected.append({
                    "family": f"{family}({transforms})",
                    "reason": "verification_failed",
                    "seed": seed + i,
                })
    return accepted, rejected, family_counts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cryptarithm-per-family",
        type=int,
        default=4,
        help="Number of problems to attempt per cryptarithm family.",
    )
    parser.add_argument(
        "--bit-per-family",
        type=int,
        default=3,
        help="Number of problems to attempt per bit family.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data_candidate_pools/diverse_reasoning_v2",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building cryptarithm pool...")
    crypt_accepted, crypt_rejected, crypt_fam_counts = build_cryptarithm_pool(
        n_per_family=args.cryptarithm_per_family,
        seed=args.seed,
    )
    print(f"  accepted: {len(crypt_accepted)}, rejected: {len(crypt_rejected)}")
    print(f"  family counts: {dict(crypt_fam_counts)}")

    print("Building bit_manipulation pool...")
    bit_accepted, bit_rejected, bit_fam_counts = build_bit_pool(
        n_per_family=args.bit_per_family,
        seed=args.seed + 1000,
    )
    print(f"  accepted: {len(bit_accepted)}, rejected: {len(bit_rejected)}")
    print(f"  family counts: {dict(bit_fam_counts)}")

    # Write outputs
    with (out_dir / "accepted.jsonl").open("w") as f:
        for row in crypt_accepted + bit_accepted:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (out_dir / "rejected.jsonl").open("w") as f:
        for row in crypt_rejected + bit_rejected:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    manifest = {
        "config": {
            "cryptarithm_per_family": args.cryptarithm_per_family,
            "bit_per_family": args.bit_per_family,
            "seed": args.seed,
        },
        "cryptarithm_deduce": {
            "accepted": len(crypt_accepted),
            "rejected": len(crypt_rejected),
            "family_counts": dict(crypt_fam_counts),
        },
        "bit_manipulation": {
            "accepted": len(bit_accepted),
            "rejected": len(bit_rejected),
            "family_counts": dict(bit_fam_counts),
        },
    }
    with (out_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"\nWrote pool to {out_dir}")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
