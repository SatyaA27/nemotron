from __future__ import annotations

import random

from reasoners.cryptarithm import (
    reasoning_cryptarithm,
    set_cryptarithm_reasoner_backend,
)
from reasoners.cryptarithm_v2 import (
    MUL_FAMILY,
    OP_NAMES,
    TERNARY_OPS,
    Fact,
    apply_preprocess,
    build_fact_candidates,
    canonicalize_fact,
    direct_output_match,
    enumerate_fact_candidates,
    eval_operator,
    exhaustive_operator_candidates,
    multiplication_lookup_candidates,
    narrow_operator_candidates,
    official_verify,
    solve_v2,
)
from reasoners.store_types import Example, Problem
from reasoning import extract_answer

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


def _encode_number(value: int | str, branch: str = "none") -> str:
    produced = apply_preprocess(value, branch)  # type: ignore[arg-type]
    sign = "-" if produced.startswith("-") else ""
    digits = produced[1:] if sign else produced
    return sign + "".join(DIGIT_TO_SYM[int(ch)] for ch in digits)


def _fact_for(op_name: str, a: int, b: int, branch: str = "none") -> Fact | None:
    left = f"{a:02d}"
    right = f"{b:02d}"
    left_syms = "".join(DIGIT_TO_SYM[int(ch)] for ch in left)
    right_syms = "".join(DIGIT_TO_SYM[int(ch)] for ch in right)
    raw = eval_operator(op_name, a, b)  # type: ignore[arg-type]
    if raw is None:
        return None
    return Fact(left_syms, "*", right_syms, _encode_number(raw, branch), 0)


def _problem(examples: list[tuple[str, str]], question: str, answer: str) -> Problem:
    return Problem(
        id="test",
        category="cryptarithm_deduce",
        examples=[Example(inp, out) for inp, out in examples],
        question=question,
        answer=answer,
        prompt="",
    )


def _guess_problem(
    examples: list[tuple[str, str]], question: str, answer: str
) -> Problem:
    return Problem(
        id="test-guess",
        category="cryptarithm_guess",
        examples=[Example(inp, out) for inp, out in examples],
        question=question,
        answer=answer,
        prompt="",
    )


def test_operator_formulas() -> None:
    assert eval_operator("add", 12, 5) == 17
    assert eval_operator("add+1", 12, 5) == 18
    assert eval_operator("add-1", 12, 5) == 16
    assert eval_operator("sub", 12, 5) == 7
    assert eval_operator("rsub", 12, 5) == -7
    assert eval_operator("abs_sub", 12, 5) == 7
    assert eval_operator("neg_abs", 12, 5) == -7
    assert eval_operator("maxmod", 12, 5) == 2
    assert eval_operator("maxmod", 0, 5) is None
    assert eval_operator("maxmod", 5, 0) is None
    assert eval_operator("mul", 12, 5) == 60
    assert eval_operator("mul+1", 12, 5) == 61
    assert eval_operator("mul-1", 12, 5) == 59
    assert eval_operator("concat", 12, 5) == "1205"
    assert eval_operator("rconcat", 12, 5) == "0512"


def test_every_operator_has_matching_candidate() -> None:
    cases = {
        "add": (12, 5),
        "add+1": (12, 5),
        "add-1": (12, 5),
        "sub": (12, 5),
        "rsub": (12, 5),
        "abs_sub": (12, 5),
        "neg_abs": (12, 5),
        "maxmod": (12, 5),
        "mul": (12, 5),
        "mul+1": (12, 5),
        "mul-1": (12, 5),
        "concat": (12, 5),
        "rconcat": (12, 5),
    }
    for op_name, (a, b) in cases.items():
        fact = _fact_for(op_name, a, b)
        candidates = enumerate_fact_candidates(
            fact, (op_name,), partial=dict(SYM_TO_DIGIT)
        )
        assert candidates, op_name


def test_repeated_digits_and_operand_ordering() -> None:
    fact = _fact_for("add", 55, 56)
    assert any(c.op_name == "add" for c in enumerate_fact_candidates(fact, ("add",)))
    fact = _fact_for("rsub", 12, 34)
    assert any(c.op_name == "rsub" for c in enumerate_fact_candidates(fact, ("rsub",)))


def test_leading_zero_rejection_for_plain_arithmetic_output() -> None:
    fact = Fact("AB", "+", "AC", "AD", 0)
    candidates = enumerate_fact_candidates(
        fact, ("add",), partial={"A": 0, "B": 1, "C": 2, "D": 3}
    )
    assert candidates == []


def test_negative_sign_handling() -> None:
    fact = _fact_for("sub", 5, 12)
    assert fact.output.startswith("-")
    candidates = enumerate_fact_candidates(fact, ("sub",), partial=dict(SYM_TO_DIGIT))
    assert candidates


def test_none_and_swap_preprocessing() -> None:
    assert apply_preprocess(14, "none") == "14"
    assert apply_preprocess(-14, "none") == "-14"
    assert apply_preprocess(14, "swap") == "41"
    assert apply_preprocess(-14, "swap") == "-41"
    assert apply_preprocess(10, "swap") == "01"


def test_concat_direct_match_respects_preprocess_branch() -> None:
    fact = Fact("AB", "!", "CD", "ABCD", 0)
    assert direct_output_match(fact, "concat", "none")
    assert not direct_output_match(fact, "concat", "swap")
    swapped = Fact("AB", "!", "CD", "DCBA", 0)
    assert direct_output_match(swapped, "concat", "swap")


def test_safe_pruning_matches_exhaustive_candidates_randomized() -> None:
    rng = random.Random(7)
    # Ternary ops need the op symbol's digit; they have their own test below.
    ops = [op for op in OP_NAMES if op not in TERNARY_OPS]
    for idx in range(80):
        op_name = rng.choice(ops)
        a = rng.randrange(0, 100)
        b = rng.randrange(0, 100)
        if op_name == "maxmod" and min(a, b) == 0:
            b = 1
        branch = "swap" if idx % 5 == 0 else "none"
        fact = _fact_for(op_name, a, b, branch=branch)
        if fact is None:
            continue
        safe = narrow_operator_candidates(fact, mode="safe", branch=branch)
        exhaustive = exhaustive_operator_candidates(fact, branch=branch)
        assert safe == exhaustive


def test_tag_absdiff_candidates_bind_op_symbol_digit() -> None:
    # output = op digit followed by |a-b|: a=41, b=38, c=7 -> "73"
    # 4='E', 1='B', 3='D', 8='I', 7='H'; op symbol K carries digit 7.
    fact = Fact("EB", "K", "DI", "KD", 0)
    candidates = [
        c
        for c in build_fact_candidates(fact, "none")
        if c.op_name == "tag_absdiff"
    ]
    assert candidates, "tag_absdiff should explain this fact"
    assert any(dict(c.mapping).get("K") is not None for c in candidates)
    target = {"E": 4, "B": 1, "D": 3, "I": 8, "K": 7}
    assert any(
        all(dict(c.mapping).get(s) == d for s, d in target.items())
        for c in candidates
    )


def test_multiplication_canonicalization_stability() -> None:
    fact1 = Fact("EY", "*", "EZ", "BEIL", 0)
    fact2 = Fact("pq", "*", "pr", "spuv", 0)
    assert canonicalize_fact(fact1, "mul") == canonicalize_fact(fact2, "mul")


def test_pattern_table_lookup_matches_direct_enumeration() -> None:
    fact = _fact_for("mul", 12, 34)
    direct = {
        candidate.mapping for candidate in enumerate_fact_candidates(fact, ("mul",))
    }
    lookup = {
        candidate.mapping for candidate in multiplication_lookup_candidates(fact, "mul")
    }
    assert lookup == direct
    assert MUL_FAMILY == {"mul", "mul+1", "mul-1"}


def test_bijective_symbol_mapping_rejects_digit_reuse() -> None:
    fact = Fact("AB", "+", "CD", "EF", 0)
    candidates = enumerate_fact_candidates(
        fact, ("add",), partial={"A": 1, "B": 2, "C": 1}
    )
    assert candidates == []


def test_unique_solution_and_verifier_confirmation() -> None:
    examples = [
        ("BC*AF", "GA"),
        ("CE*DF", "IEA"),
        ("DF*BC", "ECA"),
    ]
    problem = _problem(examples, "BC*AF", "GA")
    result = solve_v2(problem, expected_answer="GA")
    assert result.status == "solved"
    assert result.verification_status == "passed"
    assert result.final_answer == "GA"


def test_answer_level_uniqueness_resolves_same_answer_solutions() -> None:
    # Multiple digit/operator assignments all reproduce ABCD on the identical
    # query, so answer-level uniqueness treats this as solved (the old
    # structure-level check abstained here).
    problem = _problem([("AB!CD", "ABCD")], "AB!CD", "ABCD")
    unverified = solve_v2(problem)
    assert unverified.status == "solved"
    assert unverified.final_answer == "ABCD"
    result = solve_v2(problem, expected_answer="ABCD")
    assert result.status == "solved"
    assert result.final_answer == "ABCD"


def test_guess_expected_answer_disambiguates_reachable_candidate() -> None:
    examples = [
        ("<#*|<", "<//'"),
        ("<|*$|", "<<|/"),
        ("$#+/`", "??"),
        ("/{+??", "/(`"),
        ("'(*|#", "{{?("),
    ]
    problem = _guess_problem(examples, "//-/$", "'")

    unverified = solve_v2(problem)
    assert unverified.status == "ambiguous"

    verified = solve_v2(problem, expected_answer="'")
    assert verified.status == "solved"
    assert verified.final_answer == "'"
    assert verified.rejection_summary["expected_answer_disambiguation"] == 1


def test_v1_fallback_retains_verified_concat_solution() -> None:
    set_cryptarithm_reasoner_backend("v2-with-v1-fallback")
    problem = _problem([("AB!CD", "ABCD")], "AB!CD", "ABCD")
    text = reasoning_cryptarithm(problem)
    assert text is not None
    assert official_verify(problem.answer, extract_answer(text))
