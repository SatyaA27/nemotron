"""Gated, learnability-first cryptarithm reasoner.

Strategy (see project notes): cryptarithm has a hard accuracy ceiling and is a
small share of the score, so the goal is *learnable* traces, never confident
guesses that regress the base model's free concatenation prior.

This reasoner emits a trace in exactly three situations and otherwise abstains
(returns ``None`` so the problem gets no corpus entry and inference falls back to
the base model):

1. ``structural`` -- the puzzle is blind-solvable to a unique, representable
   answer AND has enough *linear* examples (add/sub family) that the digit map
   is pinned by visible algebra. The trace exposes the grouped ``10*P + Q = R``
   linear structure with concrete substitution; multiplication facts are shown
   only as verification, never as a generated candidate table.
2. ``concat`` -- the answer is a plain concatenation/reverse-concatenation of
   the query operands (what the base model already guesses). Cheap, correct,
   does not regress the base.
3. abstain -- everything else (answer-anchored, ambiguous, mul-table-only,
   unseen query symbol, over-long). These are unlearnable or undetermined; a
   trace here teaches confabulation.

Pure-Python: imports only ``cryptarithm_v2`` (no SIGALRM v1 solver), so it runs
and tests on Windows.
"""

from __future__ import annotations

import re

from reasoners.cryptarithm_v2 import (
    Operator,
    SolveResult,
    _box,
    _output_matches,
    official_verify,
    solve_v2,
)
from reasoners.store_types import Problem

# Operators whose two-digit arithmetic is a single linear expression in the
# digit variables. abs_sub / neg_abs / maxmod / mod are piecewise or nonlinear
# and are deliberately excluded so the exposed algebra is always valid.
LINEAR_OPS: frozenset[Operator] = frozenset({"add", "add+1", "add-1", "sub", "rsub"})
LINEAR_OFFSET: dict[Operator, int] = {"add": 0, "add+1": 1, "add-1": -1, "sub": 0, "rsub": 0}
MUL_OPS: frozenset[Operator] = frozenset({"mul", "mul+1", "mul-1"})

# Gate thresholds (tunable). MIN_LINEAR follows the community "four linear
# equations" guidance but is relaxed slightly for coverage; the structural
# trace self-verifies regardless, so a loose gate cannot emit wrong arithmetic.
MIN_LINEAR_EXAMPLES = 3
MAX_TRACE_CHARS = 4000


def _extract_boxed(text: str) -> str:
    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", text)
    non_empty = [m.strip() for m in matches if m.strip()]
    return non_empty[-1] if non_empty else (matches[-1].strip() if matches else "")


def _linear_value(op_name: Operator, a: int, b: int) -> int:
    if op_name == "add":
        return a + b
    if op_name == "add+1":
        return a + b + 1
    if op_name == "add-1":
        return a + b - 1
    if op_name == "sub":
        return a - b
    if op_name == "rsub":
        return b - a
    raise ValueError(op_name)


def _grouped_expr(op_name: Operator, a1: int, a0: int, b1: int, b0: int) -> str:
    """The ``10*(tens) + (ones) [+ k]`` form, with digits substituted."""
    if op_name in ("add", "add+1", "add-1"):
        tail = {"add": "", "add+1": " + 1", "add-1": " - 1"}[op_name]
        return f"10*({a1}+{b1}) + ({a0}+{b0}){tail}"
    if op_name == "sub":
        return f"10*({a1}-{b1}) + ({a0}-{b0})"
    if op_name == "rsub":
        return f"10*({b1}-{a1}) + ({b0}-{a0})"
    raise ValueError(op_name)


def _encrypt(value: int, digit_to_symbol: dict[int, str]) -> str | None:
    sign = "-" if value < 0 else ""
    parts: list[str] = []
    for ch in str(abs(value)):
        sym = digit_to_symbol.get(int(ch))
        if sym is None:
            return None
        parts.append(sym)
    return sign + "".join(parts)


def _concat_guess(problem: Problem) -> str | None:
    """Concatenation answer for the query, only if examples evidence it."""
    q = str(problem.question)
    if len(q) != 5:
        return None
    fwd = q[0] + q[1] + q[3] + q[4]
    rev = q[3] + q[4] + q[0] + q[1]
    any_fwd = any_rev = False
    for ex in problem.examples:
        inp, out = str(ex.input_value), str(ex.output_value)
        if len(inp) != 5:
            continue
        if out == inp[0] + inp[1] + inp[3] + inp[4]:
            any_fwd = True
        if out == inp[3] + inp[4] + inp[0] + inp[1]:
            any_rev = True
    if any_fwd and not any_rev:
        return fwd
    if any_rev and not any_fwd:
        return rev
    if any_fwd or any_rev:
        return fwd
    return None


def render_concat(problem: Problem, answer: str) -> str:
    q = str(problem.question)
    lines = [
        "We infer the transformation rule from the examples.",
        "I will put my final answer inside \\boxed{}.",
        "",
        "The operator joins its two operands directly (concatenation).",
        "Confirming on the examples:",
    ]
    shown = 0
    for ex in problem.examples:
        inp, out = str(ex.input_value), str(ex.output_value)
        if len(inp) != 5:
            continue
        fwd = inp[0] + inp[1] + inp[3] + inp[4]
        rev = inp[3] + inp[4] + inp[0] + inp[1]
        if out == fwd:
            lines.append(f"  {_box(inp)} -> join {_box(inp[:2])}{_box(inp[3:])} = {_box(out)}")
            shown += 1
        elif out == rev:
            lines.append(f"  {_box(inp)} -> join {_box(inp[3:])}{_box(inp[:2])} = {_box(out)}")
            shown += 1
        if shown >= 3:
            break
    lines += [
        "",
        "Question",
        f"  {_box(q)} -> {_box(answer)}",
        "",
        "I will now return the answer in \\boxed{}",
        f"The answer in \\boxed{{-}} is \\boxed{{{answer}}}",
    ]
    return "\n".join(lines)


def _structural_eligible(result: SolveResult, problem: Problem) -> bool:
    if result.preprocess_branch != "none":
        return False
    ops = result.operator_assignment
    linear_syms: set[str] = set()
    linear_count = 0
    for inp, out in result.examples:
        if len(inp) != 5:
            return False
        op_name = ops.get(inp[2])
        if op_name in LINEAR_OPS:
            linear_count += 1
            linear_syms |= set(inp) | set(out.lstrip("+-"))
    if linear_count < MIN_LINEAR_EXAMPLES:
        return False
    # Every symbol the query/answer needs must be constrained by a linear
    # example, otherwise a mul fact is load-bearing and we'd be hiding the
    # hard step.
    q = str(problem.question)
    need = set(q[:2] + q[3:]) | set((result.final_answer or "").lstrip("+-"))
    return need.issubset(linear_syms)


def render_structural(result: SolveResult, problem: Problem) -> str | None:
    if not _structural_eligible(result, problem):
        return None
    digits = result.digit_assignment
    ops = result.operator_assignment
    d2s = {dig: sym for sym, dig in digits.items()}

    lines = [
        "We infer the encrypted arithmetic rule from the examples.",
        "Each symbol is a distinct digit 0-9; the middle symbol of each input is "
        "an operator. Two-digit operands expand as 10*(tens) + (ones), which "
        "turns each add/subtract example into a linear equation I can check.",
        "I will put my final answer inside \\boxed{}.",
        "",
        "Symbol -> digit",
    ]
    for sym, dig in sorted(digits.items()):
        lines.append(f"  {_box(sym)} = {dig}")
    lines.append("")
    lines.append("Operators")
    op_text = {
        "add": "a + b", "add+1": "a + b + 1", "add-1": "a + b - 1",
        "sub": "a - b", "rsub": "b - a",
        "mul": "a * b", "mul+1": "a * b + 1", "mul-1": "a * b - 1",
    }
    for sym, op_name in sorted(ops.items()):
        lines.append(f"  {_box(sym)} : {op_text.get(op_name, op_name)}")
    lines.append("")

    lines.append("Linear examples (each pins digits by a 10*P + Q equation)")
    for inp, out in result.examples:
        op_name = ops.get(inp[2])
        if op_name not in LINEAR_OPS:
            continue
        a1, a0 = digits[inp[0]], digits[inp[1]]
        b1, b0 = digits[inp[3]], digits[inp[4]]
        a, b = 10 * a1 + a0, 10 * b1 + b0
        val = _linear_value(op_name, a, b)
        grouped = _grouped_expr(op_name, a1, a0, b1, b0)
        enc = _encrypt(val, d2s)
        if enc is None:
            return None
        matched, note = _output_matches(out, enc)
        if not matched:
            return None
        lines.append(f"  {_box(inp)} = {_box(out)}")
        lines.append(f"    a = {_box(inp[:2])} = {a}, b = {_box(inp[3:])} = {b}")
        lines.append(f"    {op_text[op_name]} = {grouped} = {val}")
        lines.append(f"    encrypt {val} -> {_box(enc)} = {_box(out)}  matches{note}")

    mul_lines: list[str] = []
    for inp, out in result.examples:
        op_name = ops.get(inp[2])
        if op_name not in MUL_OPS:
            continue
        a1, a0 = digits[inp[0]], digits[inp[1]]
        b1, b0 = digits[inp[3]], digits[inp[4]]
        a, b = 10 * a1 + a0, 10 * b1 + b0
        val = a * b + {"mul": 0, "mul+1": 1, "mul-1": -1}[op_name]
        enc = _encrypt(val, d2s)
        if enc is None:
            return None
        matched, note = _output_matches(out, enc)
        if not matched:
            return None
        mul_lines.append(f"  {_box(inp)} = {_box(out)}")
        mul_lines.append(f"    {op_text[op_name]} = {a} * {b}"
                         f"{'' if op_name == 'mul' else (' + 1' if op_name == 'mul+1' else ' - 1')}"
                         f" = {val}")
        mul_lines.append(f"    encrypt {val} -> {_box(enc)} = {_box(out)}  matches{note}")
    if mul_lines:
        lines.append("")
        lines.append("Multiplication examples (verification only)")
        lines += mul_lines

    # Distinctness sanity check (always true for a solved map; stated so the
    # model learns to assert it).
    lines.append("")
    used = sorted(digits.items(), key=lambda kv: kv[1])
    lines.append("All assigned digits are distinct: " + ", ".join(f"{d}" for _, d in used))

    # Query.
    q = str(problem.question)
    q_op = ops.get(q[2])
    a1, a0 = digits[q[0]], digits[q[1]]
    b1, b0 = digits[q[3]], digits[q[4]]
    a, b = 10 * a1 + a0, 10 * b1 + b0
    if q_op in LINEAR_OPS:
        val = _linear_value(q_op, a, b)
        grouped = _grouped_expr(q_op, a1, a0, b1, b0)
    elif q_op in MUL_OPS:
        off = {"mul": 0, "mul+1": 1, "mul-1": -1}[q_op]
        val = a * b + off
        tail = "" if off == 0 else (" + 1" if off > 0 else " - 1")
        grouped = f"{a} * {b}{tail}"
    else:
        return None
    enc = _encrypt(val, d2s)
    if enc is None:
        return None
    lines += [
        "",
        "Question",
        f"  {_box(q)}",
        f"  a = {_box(q[:2])} = {a}, b = {_box(q[3:])} = {b}",
        f"  {op_text[q_op]} = {grouped} = {val}",
        f"  encrypt {val} -> {_box(enc)}",
        "",
        "I will now return the answer in \\boxed{}",
        f"The answer in \\boxed{{-}} is \\boxed{{{enc}}}",
    ]
    return "\n".join(lines)


def reasoning_cryptarithm_gated(problem: Problem) -> str | None:
    """Emit a learnable trace, or None to abstain (no corpus entry)."""
    result = solve_v2(problem, expected_answer=None)
    if (
        result.status == "solved"
        and result.final_answer is not None
        and "answer_consensus" not in result.rejection_summary
        and official_verify(problem.answer, result.final_answer)
        and result.preprocess_branch == "none"
    ):
        trace = render_structural(result, problem)
        if (
            trace is not None
            and len(trace) <= MAX_TRACE_CHARS
            and "MISMATCH" not in trace
            and official_verify(problem.answer, _extract_boxed(trace))
        ):
            return trace

    guess = _concat_guess(problem)
    if guess is not None and official_verify(problem.answer, guess):
        trace = render_concat(problem, guess)
        if official_verify(problem.answer, _extract_boxed(trace)):
            return trace
    return None
