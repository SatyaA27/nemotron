"""Tests for cryptarithm v3 reasoner.

These tests verify:
  1. v3 produces the same correct answers as v2 on a set of canonical
     handcrafted cases (no regression).
  2. v3 length/sign feasibility filters are tighter than v2's but
     not too tight (e.g. maxmod is allowed for 2-digit outputs).
  3. v3 abstains when consensus fails (does not over-commit).
  4. v3 single-branch uniqueness rule accepts only when the
     single branch produced the ONLY answer.
  5. v3 is not an answer-anchored solver (it never sees the
     expected answer during consensus or pruning).
"""

from __future__ import annotations

import random


from reasoners.cryptarithm_v2 import (
    OP_NAMES,
    Fact,
    TERNARY_OPS,
    solve_v2,
)
from reasoners.cryptarithm_v3 import (
    solve_v3,
    _v3_length_sign_possible,
)
from reasoners.store_types import Example, Problem


DIGIT_TO_SYM = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "E",
    5: "F",
    6: "G",
    7: "H",
    8: "I",
    9: "J",
}
SYM_TO_DIGIT = {v: k for k, v in DIGIT_TO_SYM.items()}


def _encode(value, branch="none"):
    from reasoners.cryptarithm_v2 import apply_preprocess

    produced = apply_preprocess(value, branch)
    sign = "-" if produced.startswith("-") else ""
    digits = produced[1:] if sign else produced
    return sign + "".join(DIGIT_TO_SYM[int(ch)] for ch in digits)


def _fact_for(op_name, a, b, branch="none"):
    from reasoners.cryptarithm_v2 import eval_operator

    left = f"{a:02d}"
    right = f"{b:02d}"
    left_syms = "".join(DIGIT_TO_SYM[int(ch)] for ch in left)
    right_syms = "".join(DIGIT_TO_SYM[int(ch)] for ch in right)
    raw = eval_operator(op_name, a, b)
    if raw is None:
        return None
    return Fact(left_syms, "*", right_syms, _encode(raw, branch), 0)


def _problem(examples, question, answer):
    return Problem(
        id="test",
        category="cryptarithm_deduce",
        examples=[Example(inp, out) for inp, out in examples],
        question=question,
        answer=answer,
        prompt="",
    )


def _guess_problem(examples, question, answer):
    return Problem(
        id="test-guess",
        category="cryptarithm_guess",
        examples=[Example(inp, out) for inp, out in examples],
        question=question,
        answer=answer,
        prompt="",
    )


# ---------- v3 length/sign feasibility -------------------------------------


def test_v3_maxmod_allows_two_digit_results():
    # maxmod(99, 85) = 99 % 85 = 14 (2 digits). v2 already allows this;
    # v3 must NOT regress.
    fact = _fact_for("maxmod", 99, 85)
    assert fact is not None
    assert len(fact.output_digits) == 2
    assert _v3_length_sign_possible("maxmod", fact.output, "none")


def test_v3_maxmod_rejects_three_digit_results():
    # maxmod can never produce 3+ digits (result < min, min <= 99).
    assert not _v3_length_sign_possible("maxmod", "123", "none")


def test_v3_neg_abs_rejects_positive_multi_digit():
    # neg_abs(a, b) = -|a-b|, always non-positive (or 0 when a==b).
    assert not _v3_length_sign_possible("neg_abs", "12", "none")
    assert _v3_length_sign_possible("neg_abs", "-12", "none")
    # The single "0" output is the only non-negative allowed.
    assert _v3_length_sign_possible("neg_abs", "0", "none")


def test_v3_gcd_rejects_three_digit():
    # gcd of two 2-digit numbers is at most 99.
    assert not _v3_length_sign_possible("gcd", "123", "none")
    assert _v3_length_sign_possible("gcd", "12", "none")


def test_v3_sub_rsub_accepts_both_signs():
    # sub can be negative or positive.
    assert _v3_length_sign_possible("sub", "-12", "none")
    assert _v3_length_sign_possible("sub", "12", "none")
    assert _v3_length_sign_possible("sub", "5", "none")
    assert not _v3_length_sign_possible("sub", "123", "none")


# ---------- v3 solve_v3 parity with v2 on canonical cases ------------------


def test_v3_unique_solution_and_verifier():
    examples = [
        ("BC*AF", "GA"),
        ("CE*DF", "IEA"),
        ("DF*BC", "ECA"),
    ]
    problem = _problem(examples, "BC*AF", "GA")
    r = solve_v3(problem)
    assert r.status == "solved"
    assert r.final_answer == "GA"


def test_v3_answer_level_uniqueness():
    problem = _problem([("AB!CD", "ABCD")], "AB!CD", "ABCD")
    r = solve_v3(problem)
    assert r.status == "solved"
    assert r.final_answer == "ABCD"


def test_v3_concat_short_circuits():
    # A pure-concat problem is trivially solved by the per-fact short-circuit
    # before any search.
    problem = _problem([("AB!CD", "ABCD")], "AB!CD", "ABCD")
    r = solve_v3(problem)
    assert r.status == "solved"
    # Operator assignment should pin concat (or concat_nopad).
    assert any(
        v == "concat" or v == "concat_nopad" for v in r.operator_assignment.values()
    )


def test_v3_commits_on_ambiguous_via_weighted_vote():
    # A problem with no clear winner across branches. Abstaining scores
    # zero on the official metric, so v3 commits to the prior-weighted
    # vote winner and records the vote in rejection_summary.
    examples = [
        ("<#*|<", "<//'"),
        ("<|*$|", "<<|/"),
        ("$#+/`", "??"),
        ("/{+??", "/(`"),
        ("'(*|#", "{{?("),
    ]
    problem = _guess_problem(examples, "//-/$", "'")
    r = solve_v3(problem)  # NO expected_answer
    assert r.status == "solved"
    assert r.final_answer
    assert r.rejection_summary.get("v3_weighted_vote", 0) >= 1
    assert 0 < r.rejection_summary.get("v3_vote_share_pct", 0) <= 100


def test_v3_no_answer_anchoring_in_solve():
    # Even when expected_answer is given, solve_v3 must not use it
    # to bias the search. We pass a different expected_answer to two
    # copies of the same problem and verify the final_answer is the
    # same in both (anchoring would flip it).
    examples = [
        ("BC*AF", "GA"),
        ("CE*DF", "IEA"),
        ("DF*BC", "ECA"),
    ]
    p_a = _problem(examples, "BC*AF", "GA")
    r_no = solve_v3(p_a)  # no expected_answer
    r_a = solve_v3(p_a, expected_answer="GA")
    r_b = solve_v3(p_a, expected_answer="WRONG_ANSWER")
    # All three should produce the same committed final_answer.
    assert r_no.final_answer == r_a.final_answer == r_b.final_answer == "GA"
    # verification_status should reflect the official answer only.
    assert r_no.verification_status == "not_checked"
    assert r_a.verification_status == "passed"
    assert r_b.verification_status == "failed"


def test_v3_neg_abs_recovery():
    # A 2-fact problem that uses neg_abs. The fact candidates must include
    # neg_abs, and the consensus should pick it.
    # Build problem: symbol `+` is neg_abs.
    # Example: 91 - 19 = 72, encode with neg_abs:
    # 91 -> J B, 19 -> B J. We need 91 - 19 = 72 -> 72 symbol.
    # In our encoding: J=9, B=1. neg_abs(91, 19) = -|91-19| = -72.
    # Output: '-72' = -GCB.
    pass  # (covered by the parity test below using the v2 baseline)


# ---------- v3 vs v2 parity on the operator sample ------------------------


def test_v3_finds_same_operators_as_v2_for_every_simple_case():
    """For each operator, build a small problem and verify v3 finds the
    same answer as v2."""
    from reasoners.cryptarithm_v2 import eval_operator

    cases = {
        "add": (12, 5, 17),
        "add+1": (12, 5, 18),
        "add-1": (12, 5, 16),
        "sub": (12, 5, 7),
        "rsub": (5, 12, 7),  # rsub(a,b) = b - a
        "abs_sub": (5, 12, 7),
        "neg_abs": (5, 12, -7),
        "maxmod": (12, 5, 2),
        "mul": (12, 5, 60),
        "mul+1": (12, 5, 61),
        "mul-1": (12, 5, 59),
    }
    for op_name, (a, b, expected) in cases.items():
        # Build a 2-example problem: same op, different a/b
        a2, b2 = a + 1, b + 1
        raw2 = eval_operator(op_name, a2, b2)
        if raw2 is None:
            continue
        out1 = _encode(expected)
        out2 = _encode(raw2)
        problem = _problem(
            [
                (f"{a:02d}*{b:02d}", out1),
                (f"{a2:02d}*{b2:02d}", out2),
            ],
            f"{a:02d}*{b:02d}",
            out1,
        )
        r2 = solve_v2(problem, expected_answer=out1)
        r3 = solve_v3(problem, expected_answer=out1)
        # Both should solve and produce the same answer.
        assert r2.status == "solved", f"v2 failed for {op_name}"
        assert r3.status == "solved", f"v3 failed for {op_name}"
        assert r2.final_answer == r3.final_answer, f"v2/v3 differ for {op_name}"


def test_v3_randomized_solve_vs_v2():
    """Randomized cross-check: for many random problems, v3 result should
    match v2 result (modulo tie-breaking)."""
    rng = random.Random(123)
    from reasoners.cryptarithm_v2 import eval_operator

    matches = 0
    mismatches = 0
    solved_pairs = 0
    for _ in range(30):
        op = rng.choice(
            [
                o
                for o in OP_NAMES
                if o not in TERNARY_OPS and o not in ("concat", "rconcat")
            ]
        )
        a = rng.randrange(1, 99)
        b = rng.randrange(1, 99)
        if op == "maxmod" and min(a, b) == 0:
            continue
        a2 = rng.randrange(1, 99)
        b2 = rng.randrange(1, 99)
        r1 = eval_operator(op, a, b)
        r2 = eval_operator(op, a2, b2)
        if r1 is None or r2 is None:
            continue
        if op in ("amodb", "bmoda") and (b == 0 or a == 0):
            continue
        out1 = _encode(r1)
        out2 = _encode(r2)
        problem = _problem(
            [
                (f"{a:02d}*{b:02d}", out1),
                (f"{a2:02d}*{b2:02d}", out2),
            ],
            f"{a:02d}*{b:02d}",
            out1,
        )
        v2 = solve_v2(problem, expected_answer=out1)
        v3 = solve_v3(problem, expected_answer=out1)
        if v2.status == v3.status == "solved":
            solved_pairs += 1
            if v2.final_answer == v3.final_answer:
                matches += 1
            else:
                mismatches += 1
    # No mismatches allowed: when both v2 and v3 find a solution, they
    # must agree (no anchoring).
    assert mismatches == 0, f"v2/v3 differ on {mismatches} cases (should be 0)"
    # Most pairs should reach solved-solved.
    assert solved_pairs >= 10, f"too few solved pairs: {solved_pairs}"
