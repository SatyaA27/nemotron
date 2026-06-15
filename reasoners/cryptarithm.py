"""Equation symbolic reasoning generator.

Handles cryptarithm problems with operations: addition, absolute difference,
multiplication, concatenation, and reverse concatenation. Operates on the
original symbols without letter assignment and produces a chain-of-thought
trace that ends with \\boxed{...} containing the answer.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from reasoners.store_types import Problem
from reasoners.cryptarithm_v2 import (
    SolveResult,
    official_verify,
    render_trace as render_v2_trace,
    solve_v2,
)

# Reuse the solver logic from investigators/cryptarithm_deduce.
_INVESTIGATORS = Path(__file__).resolve().parent.parent / "investigators"
if str(_INVESTIGATORS) not in sys.path:
    sys.path.insert(0, str(_INVESTIGATORS))

from cryptarithm_deduce import Solver, is_concat  # noqa: E402

OP_NAMES = ["add", "abs_diff", "mul", "concat", "rev_concat"]
CRYPTARITHM_REASONER_BACKEND = "v2-with-v1-fallback"


@dataclass
class _Ex:
    s0: str
    s1: str
    op_sym: str
    s3: str
    s4: str
    rsyms: Tuple[str, ...]


def _quote(s: str) -> str:
    return f"【{s}】"


def _box(s: str) -> str:
    return "".join(f"【{c}】" for c in s)


def _solve_full(
    problem: Problem,
) -> Tuple[Optional[str], Dict[str, int], Dict[str, str]]:
    """Run the investigator's solve_problem logic on a Problem.

    Returns (answer, mapping, op_assign) where mapping is the symbol→digit
    dictionary and op_assign is the operator symbol→operation name dict.
    Returns (None, {}, {}) if no solution.

    For non-unique fallback, requires stronger consensus than the investigator
    default (best_count >= 2 and >= 50% of total) to avoid spurious answers
    that produce wrong SFT data.
    """
    import signal

    def _alarm_handler(signum, frame):
        raise TimeoutError()

    examples = []
    for e in problem.examples:
        inp = str(e.input_value)
        out = str(e.output_value)
        examples.append((inp[0], inp[1], inp[2], inp[3], inp[4], tuple(out)))

    q = str(problem.question)
    query = (q[0], q[1], q[2], q[3], q[4])

    # Identify concat operators (result == s0s1s3s4 or rev)
    concat_ops = set()
    nonconcat_ops = set()
    for ex in examples:
        if is_concat(ex):
            concat_ops.add(ex[2])
        else:
            nonconcat_ops.add(ex[2])

    q_op = query[2]

    # If query operator is purely concat/rev_concat, answer is trivial
    if q_op in concat_ops and q_op not in nonconcat_ops:
        for ex in examples:
            if ex[2] == q_op and is_concat(ex):
                s0, s1, _, s3, s4, rsyms = ex
                if rsyms == (s0, s1, s3, s4):
                    return (
                        query[0] + query[1] + query[3] + query[4],
                        {},
                        {q_op: "concat"},
                    )
                else:
                    return (
                        query[3] + query[4] + query[0] + query[1],
                        {},
                        {q_op: "rev_concat"},
                    )
        return (
            query[0] + query[1] + query[3] + query[4],
            {},
            {q_op: "concat"},
        )

    # Only use non-concat examples for solving
    arith_examples = [ex for ex in examples if not is_concat(ex)]

    # Try unique mapping first
    solver = Solver(arith_examples, query, unique=True)
    try:
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(2)
        ans, info = solver.solve()
        signal.alarm(0)
        if ans is not None:
            return ans, info[0], info[1]
    except (TimeoutError, ValueError):
        signal.alarm(0)
    finally:
        try:
            signal.signal(signal.SIGALRM, old)
        except Exception:
            pass

    # Fallback: non-unique mapping (with stricter consensus to avoid
    # spurious answers). Cap the max_solutions to keep runtime bounded.
    solver2 = Solver(arith_examples, query, unique=False)
    solver2.max_solutions = 50
    try:
        old = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(2)
        solver2.solve()
        signal.alarm(0)
    except (TimeoutError, ValueError):
        signal.alarm(0)
        return None, {}, {}
    finally:
        try:
            signal.signal(signal.SIGALRM, old)
        except Exception:
            pass
    if solver2.answers:
        best, best_count = solver2.answers.most_common(1)[0]
        total = sum(solver2.answers.values())
        if total == 1 or (best_count >= 2 and best_count >= total * 0.5):
            info2 = solver2.answer_info.get(best, ({}, {}))
            return best, info2[0], info2[1]
    return None, {}, {}


def set_cryptarithm_reasoner_backend(backend: str) -> None:
    allowed = {
        "v1",
        "v2",
        "v2-with-v1-fallback",
        "v2-blind",
        "v2-blind-with-v1-fallback",
        "v2-gated",
    }
    if backend not in allowed:
        raise ValueError(f"unknown cryptarithm reasoner backend: {backend}")
    global CRYPTARITHM_REASONER_BACKEND
    CRYPTARITHM_REASONER_BACKEND = backend


def _extract_answer(reasoning_text: str) -> str:
    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", reasoning_text)
    non_empty = [match.strip() for match in matches if match.strip()]
    return non_empty[-1] if non_empty else (matches[-1].strip() if matches else "")


def reasoning_cryptarithm_v1(problem: Problem) -> Optional[str]:
    """Generate reasoning for cryptarithm problems.

    Returns a chain-of-thought trace ending in \\boxed{...} or None if
    the puzzle cannot be solved.
    """

    exs: List[_Ex] = []
    for ex in problem.examples:
        inp = str(ex.input_value)
        if len(inp) != 5:
            return None
        out = str(ex.output_value)
        exs.append(
            _Ex(
                s0=inp[0],
                s1=inp[1],
                op_sym=inp[2],
                s3=inp[3],
                s4=inp[4],
                rsyms=tuple(out),
            )
        )

    q = str(problem.question)
    if len(q) != 5:
        return None
    q_ex = _Ex(s0=q[0], s1=q[1], op_sym=q[2], s3=q[3], s4=q[4], rsyms=())

    lines: List[str] = []
    lines.append("We need to infer the transformation rule from the examples.")
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    # Show each example with the candidates tried
    lines.append("Examples")
    for ex_parsed, raw in zip(exs, problem.examples):
        orig_inp = str(raw.input_value)
        orig_out = str(raw.output_value)
        lines.append(f"{_quote(orig_inp)} = {_quote(orig_out)}")
        op = ex_parsed.op_sym
        s0, s1, s3, s4 = ex_parsed.s0, ex_parsed.s1, ex_parsed.s3, ex_parsed.s4
        lines.append(
            f"  input: {_quote(s0)}{_quote(s1)}{_quote(op)}{_quote(s3)}{_quote(s4)}"
        )
        lines.append(f"  left: {_quote(s0)}{_quote(s1)}")
        lines.append(f"  operator: {_quote(op)}")
        lines.append(f"  right: {_quote(s3)}{_quote(s4)}")
        lines.append(f"  output: {_box(orig_out)}")
        fwd = s0 + s1 + s3 + s4
        rev = s3 + s4 + s0 + s1
        is_fwd = orig_out == fwd
        is_rev = orig_out == rev
        lines.append(
            f"  concatenation: {_box(fwd)} {'match' if is_fwd else 'mismatch'}"
        )
        lines.append(
            f"  reverse concatenation: {_box(rev)} {'match' if is_rev else 'mismatch'}"
        )
        lines.append("")

    # Run the solver
    answer, mapping, op_assign = _solve_full(problem)

    if answer is None:
        # Could not solve: fall back to concatenation of the input symbols.
        # This preserves the legacy concat-only behavior for problems where
        # the answer is just the input concat.
        fwd = q_ex.s0 + q_ex.s1 + q_ex.s3 + q_ex.s4
        rev = q_ex.s3 + q_ex.s4 + q_ex.s0 + q_ex.s1
        # If any example shows concat/rev_concat, use that direction
        any_fwd = False
        any_rev = False
        for ex_parsed, raw in zip(exs, problem.examples):
            orig_out = str(raw.output_value)
            if orig_out == ex_parsed.s0 + ex_parsed.s1 + ex_parsed.s3 + ex_parsed.s4:
                any_fwd = True
            if orig_out == ex_parsed.s3 + ex_parsed.s4 + ex_parsed.s0 + ex_parsed.s1:
                any_rev = True
        if any_fwd and not any_rev:
            answer = fwd
        elif any_rev and not any_fwd:
            answer = rev
        else:
            answer = fwd  # default

        lines.append("No consistent symbol-to-digit mapping found.")
        lines.append("Falling back to concatenation.")
        lines.append("")
        lines.append("I will now return the answer in \\boxed{}")
        lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{answer}}}")
        return "\n".join(lines)

    # Report the mapping
    lines.append("Symbol-to-digit mapping")
    if mapping:
        for s in sorted(mapping):
            lines.append(f"  {_quote(s)} = {mapping[s]}")
    else:
        lines.append("  (no mapping required for concat/rev_concat)")
    lines.append("")

    # Report the operator assignments
    lines.append("Operator assignments")
    for op_sym in sorted(op_assign):
        lines.append(f"  {_quote(op_sym)} = {op_assign[op_sym]}")
    lines.append("")

    # Verify each example with the discovered mapping
    lines.append("Verifying on examples")
    op_funcs = {
        "add": lambda a, b: f"{a} + {b} = {a + b}",
        "abs_diff": lambda a, b: f"|{a} - {b}| = {abs(a - b)}",
        "mul": lambda a, b: f"{a} * {b} = {a * b}",
        "concat": lambda a, b: f"concat({a}, {b}) = {a * 100 + b}",
        "rev_concat": lambda a, b: f"rev_concat({a}, {b}) = {b * 100 + a}",
    }
    for ex_parsed, raw in zip(exs, problem.examples):
        orig_inp = str(raw.input_value)
        orig_out = str(raw.output_value)
        op = ex_parsed.op_sym
        s0, s1, s3, s4 = ex_parsed.s0, ex_parsed.s1, ex_parsed.s3, ex_parsed.s4
        op_name = op_assign.get(op, "?")
        if mapping and op_name in op_funcs:
            d0 = mapping.get(s0)
            d1 = mapping.get(s1)
            d3 = mapping.get(s3)
            d4 = mapping.get(s4)
            if all(isinstance(x, int) for x in (d0, d1, d3, d4)):
                lv = d0 * 10 + d1
                rv = d3 * 10 + d4
                calc = op_funcs[op_name]
                lines.append(
                    f"  {_quote(orig_inp)} = {_quote(orig_out)}  =>  {calc(lv, rv)}"
                )
                continue
        lines.append(f"  {_quote(orig_inp)} = {_quote(orig_out)}")
    lines.append("")

    # Apply to question
    lines.append("Question")
    lines.append(
        f"  input: {_quote(q_ex.s0)}{_quote(q_ex.s1)}{_quote(q_ex.op_sym)}{_quote(q_ex.s3)}{_quote(q_ex.s4)}"
    )
    lines.append(f"  left: {_quote(q_ex.s0)}{_quote(q_ex.s1)}")
    lines.append(f"  operator: {_quote(q_ex.op_sym)}")
    lines.append(f"  right: {_quote(q_ex.s3)}{_quote(q_ex.s4)}")
    lines.append("")

    q_op_name = op_assign.get(q_ex.op_sym, "?")
    if mapping and q_op_name in op_funcs:
        d0 = mapping.get(q_ex.s0)
        d1 = mapping.get(q_ex.s1)
        d3 = mapping.get(q_ex.s3)
        d4 = mapping.get(q_ex.s4)
        if all(isinstance(x, int) for x in (d0, d1, d3, d4)):
            lv = d0 * 10 + d1
            rv = d3 * 10 + d4
            calc = op_funcs[q_op_name]
            lines.append(f"  {q_op_name}({lv}, {rv}) = {calc(lv, rv)}")
    lines.append("")

    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{answer}}}")
    return "\n".join(lines)


def reasoning_cryptarithm_v2(problem: Problem) -> Optional[str]:
    result = solve_v2(problem, expected_answer=problem.answer)
    if result.status != "solved":
        return None
    return render_v2_trace(result, style="compact")


def reasoning_cryptarithm_v2_blind(problem: Problem) -> Optional[str]:
    """Generate a trace only when the solver finds the answer *blind*.

    Passing ``expected_answer=None`` forbids the answer-anchored fallback and
    expected-answer disambiguation, so every emitted trace corresponds to a
    deduction the model could in principle reproduce at inference. The known
    answer is still used afterwards purely as a correctness gate, and
    consensus-derived (non-unique) answers are rejected to avoid spurious SFT
    targets.
    """
    result = solve_v2(problem, expected_answer=None)
    if result.status != "solved" or result.final_answer is None:
        return None
    if "answer_consensus" in result.rejection_summary:
        return None
    if not official_verify(problem.answer, result.final_answer):
        return None
    trace = render_v2_trace(result, style="compact")
    # The official metric extracts the last non-empty \boxed{[^}]*} group, so an
    # answer containing '}' (a valid symbol) cannot be represented and would be
    # mis-scored. Drop anything the official extractor cannot round-trip.
    if not official_verify(problem.answer, _extract_answer(trace)):
        return None
    return trace


def solve_cryptarithm_v2(problem: Problem) -> SolveResult:
    return solve_v2(problem, expected_answer=problem.answer)


def reasoning_cryptarithm(problem: Problem) -> Optional[str]:
    """Generate reasoning for cryptarithm problems with selectable backends."""
    if CRYPTARITHM_REASONER_BACKEND == "v1":
        return reasoning_cryptarithm_v1(problem)

    if CRYPTARITHM_REASONER_BACKEND == "v2":
        return reasoning_cryptarithm_v2(problem)

    if CRYPTARITHM_REASONER_BACKEND == "v2-gated":
        from reasoners.cryptarithm_gated import reasoning_cryptarithm_gated

        return reasoning_cryptarithm_gated(problem)

    if CRYPTARITHM_REASONER_BACKEND == "v2-blind":
        return reasoning_cryptarithm_v2_blind(problem)

    if CRYPTARITHM_REASONER_BACKEND == "v2-blind-with-v1-fallback":
        blind_text = reasoning_cryptarithm_v2_blind(problem)
        if blind_text is not None:
            return blind_text
        v1_text = reasoning_cryptarithm_v1(problem)
        if v1_text is None:
            return None
        if official_verify(problem.answer, _extract_answer(v1_text)):
            return v1_text
        return None

    result = solve_v2(problem, expected_answer=problem.answer)
    if result.status == "solved":
        return render_v2_trace(result, style="compact")

    v1_text = reasoning_cryptarithm_v1(problem)
    if v1_text is None:
        return None
    v1_answer = _extract_answer(v1_text)
    if official_verify(problem.answer, v1_answer):
        return v1_text
    return None
