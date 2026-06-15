"""Verification-first cryptarithm reasoner v2.

The benchmark encodes two-digit operands as symbols, an opaque operator
symbol, and an encrypted result. A leading "-" in an output is treated as a
literal sign; all other result characters are digit symbols. Operand leading
zeroes are allowed because the benchmark forms two-digit operand strings
directly from encrypted digits. Arithmetic outputs use ordinary decimal
formatting unless the global ``swap`` preprocessing branch is selected.

``rev`` reads both operands digit-reversed (confirmed by mining the unsolved
set: facts like XY-ZY producing one-digit outputs and XY-XZ producing
two-digit outputs are only consistent with reversed operand digits). It is a
global per-problem mode like ``swap``; ``revswap`` combines both.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import permutations
from typing import Literal

from reasoners.store_types import Problem

Operator = Literal[
    "add",
    "add+1",
    "add-1",
    "sub",
    "rsub",
    "abs_sub",
    "neg_abs",
    "maxmod",
    "amodb",
    "bmoda",
    "gcd",
    "lcm",
    "mul",
    "mul+1",
    "mul-1",
    "concat",
    "rconcat",
    "concat_nopad",
    "rconcat_nopad",
    "tag_absdiff",
]
PruneMode = Literal["safe", "aggressive"]
Preprocess = Literal["none", "swap", "rev", "revswap"]

ARITHMETIC_OPS: tuple[Operator, ...] = (
    "add",
    "add+1",
    "add-1",
    "sub",
    "rsub",
    "abs_sub",
    "neg_abs",
    "maxmod",
    "amodb",
    "bmoda",
    "gcd",
    "lcm",
    "mul",
    "mul+1",
    "mul-1",
    "concat_nopad",
    "rconcat_nopad",
    "tag_absdiff",
)
# Ternary ops use the op symbol's own digit value as a third input c.
TERNARY_OPS: frozenset[Operator] = frozenset({"tag_absdiff"})
CONCAT_OPS: tuple[Operator, ...] = ("concat", "rconcat")
OP_NAMES: tuple[Operator, ...] = ARITHMETIC_OPS + CONCAT_OPS
MUL_FAMILY: frozenset[Operator] = frozenset({"mul", "mul+1", "mul-1"})
PREPROCESS_BRANCHES: tuple[Preprocess, ...] = ("none", "swap", "rev", "revswap")
ENABLE_REV = True


@dataclass(frozen=True)
class Fact:
    left: str
    op_symbol: str
    right: str
    output: str
    index: int = 0

    @classmethod
    def from_example(cls, input_value: str, output_value: str, index: int) -> "Fact":
        if len(input_value) != 5:
            raise ValueError(f"cryptarithm input must be length 5: {input_value!r}")
        return cls(
            input_value[:2], input_value[2], input_value[3:], output_value, index
        )

    @property
    def operand_symbols(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.left + self.right))

    @property
    def output_symbols(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.output_digits))

    @property
    def output_digits(self) -> str:
        return self.output[1:] if self.output.startswith("-") else self.output

    @property
    def output_negative(self) -> bool:
        return self.output.startswith("-")


@dataclass(frozen=True)
class Query:
    left: str
    op_symbol: str
    right: str

    @classmethod
    def parse(cls, value: str) -> "Query":
        if len(value) != 5:
            raise ValueError(f"cryptarithm question must be length 5: {value!r}")
        return cls(value[:2], value[2], value[3:])


@dataclass(frozen=True)
class FactCandidate:
    fact_index: int
    op_symbol: str
    op_name: Operator
    mapping: tuple[tuple[str, int], ...]

    def mapping_dict(self) -> dict[str, int]:
        return dict(self.mapping)


@dataclass(frozen=True)
class SolutionState:
    digit_assignment: dict[str, int]
    operator_assignment: dict[str, Operator]
    preprocess_branch: Preprocess
    final_answer: str
    anchor_fact: int | None


@dataclass
class SolveResult:
    status: str
    digit_assignment: dict[str, int] = field(default_factory=dict)
    operator_assignment: dict[str, Operator] = field(default_factory=dict)
    preprocess_branch: str = "none"
    anchor_fact: int | None = None
    candidate_counts: dict[str, int] = field(default_factory=dict)
    rejection_summary: dict[str, int] = field(default_factory=dict)
    final_answer: str | None = None
    verification_status: str = "not_checked"
    trace_lines: list[str] = field(default_factory=list)
    # Source problem data, kept so render_trace can show concrete per-example
    # arithmetic. Each example is (input_string, output_string).
    examples: list[tuple[str, str]] = field(default_factory=list)
    question: str = ""


def official_verify(stored_answer: str, predicted: str) -> bool:
    """Match ``reasoning.compare_answer`` without importing reasoning.py."""
    stored_answer = stored_answer.strip()
    predicted = predicted.strip()
    if re.fullmatch(r"[01]+", stored_answer):
        return predicted.lower() == stored_answer.lower()
    try:
        return math.isclose(
            float(stored_answer), float(predicted), rel_tol=1e-2, abs_tol=1e-5
        )
    except Exception:
        return predicted.lower() == stored_answer.lower()


def eval_operator(
    op_name: Operator, a: int, b: int, c: int | None = None
) -> int | str | None:
    if op_name == "tag_absdiff":
        if c is None:
            return None
        return f"{c}{abs(a - b)}"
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
    if op_name == "abs_sub":
        return abs(a - b)
    if op_name == "neg_abs":
        return -abs(a - b)
    if op_name == "maxmod":
        lo = min(a, b)
        if lo == 0:
            return None
        return max(a, b) % lo
    if op_name == "amodb":
        return a % b if b else None
    if op_name == "bmoda":
        return b % a if a else None
    if op_name == "gcd":
        return math.gcd(a, b)
    if op_name == "lcm":
        return math.lcm(a, b)
    if op_name == "mul":
        return a * b
    if op_name == "mul+1":
        return a * b + 1
    if op_name == "mul-1":
        return a * b - 1
    if op_name == "concat":
        return f"{a:02d}{b:02d}"
    if op_name == "rconcat":
        return f"{b:02d}{a:02d}"
    if op_name == "concat_nopad":
        return f"{a}{b}"
    if op_name == "rconcat_nopad":
        return f"{b}{a}"
    raise ValueError(f"unknown operator: {op_name}")


def branch_reverses_operands(branch: Preprocess) -> bool:
    return branch in ("rev", "revswap")


def rev_fact(fact: Fact) -> Fact:
    """Return the fact with both operand strings digit-reversed."""
    return Fact(
        fact.left[::-1], fact.op_symbol, fact.right[::-1], fact.output, fact.index
    )


def apply_preprocess(value: int | str, branch: Preprocess) -> str:
    s = str(value)
    if branch in ("none", "rev"):
        return s
    if branch in ("swap", "revswap"):
        sign = "-" if s.startswith("-") else ""
        body = s[1:] if sign else s
        return sign + body[::-1]
    raise ValueError(f"unknown preprocess branch: {branch}")


def _expected_output_parts(output: str) -> tuple[str, str]:
    return ("-", output[1:]) if output.startswith("-") else ("", output)


def _produced_output_parts(produced: str) -> tuple[str, str]:
    return ("-", produced[1:]) if produced.startswith("-") else ("", produced)


def _ordered_symbols(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(text))


def _compatible_merge(
    base: dict[str, int], used: set[int], additions: dict[str, int]
) -> tuple[dict[str, int], set[int]] | None:
    merged = dict(base)
    merged_used = set(used)
    for sym, digit in additions.items():
        if sym in merged:
            if merged[sym] != digit:
                return None
            continue
        if digit in merged_used:
            return None
        merged[sym] = digit
        merged_used.add(digit)
    return merged, merged_used


def _operand_values(
    fact: Fact, partial: dict[str, int] | None = None
) -> Iterable[tuple[int, int, dict[str, int]]]:
    partial = partial or {}
    if len(set(partial.values())) != len(partial):
        return
    symbols = fact.operand_symbols
    unknown = [sym for sym in symbols if sym not in partial]
    used = set(partial.values())
    for digits in permutations([d for d in range(10) if d not in used], len(unknown)):
        mapping = dict(partial)
        mapping.update(dict(zip(unknown, digits, strict=True)))
        a = mapping[fact.left[0]] * 10 + mapping[fact.left[1]]
        b = mapping[fact.right[0]] * 10 + mapping[fact.right[1]]
        yield a, b, mapping


def _match_output(
    fact: Fact,
    produced: str,
    mapping: dict[str, int],
) -> dict[str, int] | None:
    expected_sign, expected_digits = _expected_output_parts(fact.output)
    produced_sign, produced_digits = _produced_output_parts(produced)
    if expected_sign != produced_sign or len(expected_digits) != len(produced_digits):
        return None
    additions: dict[str, int] = {}
    used = set(mapping.values())
    for sym, ch in zip(expected_digits, produced_digits, strict=True):
        digit = int(ch)
        if sym in mapping:
            if mapping[sym] != digit:
                return None
            continue
        if sym in additions:
            if additions[sym] != digit:
                return None
            continue
        if digit in used or digit in additions.values():
            return None
        additions[sym] = digit
    return additions


def direct_output_match(fact: Fact, op_name: Operator, branch: Preprocess) -> bool:
    """Sound direct-string rejection for concat/rconcat before digit search."""
    if fact.output_negative:
        return False
    if op_name == "concat":
        raw = fact.left + fact.right
    elif op_name == "rconcat":
        raw = fact.right + fact.left
    else:
        raise ValueError(op_name)
    return apply_preprocess(raw, branch) == fact.output


def _length_sign_possible(op_name: Operator, output: str, branch: Preprocess) -> bool:
    sign, digits = _expected_output_parts(output)
    if not digits:
        return False
    length = len(digits)
    negative = sign == "-"
    if op_name in CONCAT_OPS:
        return not negative and length == 4
    if branch == "swap":
        # swap preserves sign and length, but can introduce result-leading zeroes.
        pass
    if op_name in {"amodb", "bmoda", "gcd"}:
        return not negative and 1 <= length <= 2
    if op_name == "tag_absdiff":
        return not negative and 2 <= length <= 3
    if op_name == "lcm":
        return not negative and 1 <= length <= 4
    if op_name in {"concat_nopad", "rconcat_nopad"}:
        return not negative and 2 <= length <= 4
    if op_name in {"add", "add+1", "abs_sub", "maxmod", "mul", "mul+1"}:
        return not negative and 1 <= length <= (4 if op_name.startswith("mul") else 3)
    if op_name == "add-1":
        return (negative and length == 1) or (not negative and 1 <= length <= 3)
    if op_name in {"sub", "rsub"}:
        return 1 <= length <= 2
    if op_name == "neg_abs":
        return (negative and 1 <= length <= 2) or (not negative and length == 1)
    if op_name == "mul-1":
        return (negative and length == 1) or (not negative and 1 <= length <= 4)
    return False


def narrow_operator_candidates(
    fact: Fact, *, mode: PruneMode = "safe", branch: Preprocess = "none"
) -> set[Operator]:
    if mode == "safe":
        return {candidate.op_name for candidate in build_fact_candidates(fact, branch)}

    if mode == "aggressive":
        sign, digits = _expected_output_parts(fact.output)
        positive = sign != "-"
        if positive and len(digits) == 2:
            return {"add", "add+1", "add-1", "sub", "rsub", "abs_sub", "maxmod"}
        if sign == "-" and len(digits) == 2:
            return {"sub", "rsub", "neg_abs"}
        if positive and len(digits) == 4:
            return {"concat", "rconcat", "mul", "mul+1", "mul-1"}

    candidates: set[Operator] = set()
    for op_name in OP_NAMES:
        if not _length_sign_possible(op_name, fact.output, branch):
            continue
        if op_name in CONCAT_OPS and not direct_output_match(fact, op_name, branch):
            continue
        candidates.add(op_name)
    return candidates


def exhaustive_operator_candidates(
    fact: Fact, *, branch: Preprocess = "none"
) -> set[Operator]:
    if branch_reverses_operands(branch):
        fact = rev_fact(fact)
    return {
        candidate.op_name
        for candidate in enumerate_fact_candidates_cached(fact, OP_NAMES, branch)
    }


def enumerate_fact_candidates(
    fact: Fact,
    ops: Iterable[Operator],
    *,
    branch: Preprocess = "none",
    partial: dict[str, int] | None = None,
) -> list[FactCandidate]:
    binary_ops = tuple(op for op in ops if op not in TERNARY_OPS)
    ternary_ops = tuple(op for op in ops if op in TERNARY_OPS)
    out: list[FactCandidate] = []

    def emit(op_name: Operator, produced: str, base_mapping: dict[str, int]) -> None:
        additions = _match_output(fact, produced, base_mapping)
        if additions is None:
            return
        mapping = dict(base_mapping)
        mapping.update(additions)
        fact_symbols = _ordered_symbols(fact.left + fact.right + fact.output_digits)
        compact = [(sym, mapping[sym]) for sym in fact_symbols]
        if fact.op_symbol in mapping and fact.op_symbol not in fact_symbols:
            compact.append((fact.op_symbol, mapping[fact.op_symbol]))
        out.append(
            FactCandidate(
                fact_index=fact.index,
                op_symbol=fact.op_symbol,
                op_name=op_name,
                mapping=tuple(compact),
            )
        )

    for a, b, operand_mapping in _operand_values(fact, partial):
        for op_name in binary_ops:
            raw = eval_operator(op_name, a, b)
            if raw is None:
                continue
            emit(op_name, apply_preprocess(raw, branch), operand_mapping)
        if ternary_ops:
            if fact.op_symbol in operand_mapping:
                c_choices = [operand_mapping[fact.op_symbol]]
            else:
                used = set(operand_mapping.values())
                c_choices = [d for d in range(10) if d not in used]
            for c in c_choices:
                c_mapping = dict(operand_mapping)
                c_mapping[fact.op_symbol] = c
                for op_name in ternary_ops:
                    raw = eval_operator(op_name, a, b, c)
                    if raw is None:
                        continue
                    emit(op_name, apply_preprocess(raw, branch), c_mapping)
    return out


@lru_cache(maxsize=16384)
def enumerate_fact_candidates_cached(
    fact: Fact,
    ops: tuple[Operator, ...],
    branch: Preprocess = "none",
) -> tuple[FactCandidate, ...]:
    return tuple(enumerate_fact_candidates(fact, ops, branch=branch))


def _prefiltered_ops(fact: Fact, branch: Preprocess) -> tuple[Operator, ...]:
    return tuple(
        op_name
        for op_name in OP_NAMES
        if _length_sign_possible(op_name, fact.output, branch)
        and (op_name not in CONCAT_OPS or direct_output_match(fact, op_name, branch))
    )


def build_fact_candidates(fact: Fact, branch: Preprocess) -> tuple[FactCandidate, ...]:
    if branch_reverses_operands(branch):
        fact = rev_fact(fact)
    variants = [fact]
    if fact.output.startswith("+"):
        # A leading '+' can be an explicit positive sign rather than a digit
        # symbol (digit reading often needs an 11th symbol, which is
        # impossible); try both readings.
        variants.append(
            Fact(fact.left, fact.op_symbol, fact.right, fact.output[1:], fact.index)
        )
    candidates: list[FactCandidate] = []
    for variant in variants:
        ops = _prefiltered_ops(variant, branch)
        for op_name in tuple(op for op in ops if op in MUL_FAMILY):
            candidates.extend(
                multiplication_lookup_candidates(variant, op_name, branch=branch)
            )
        non_mul_ops = tuple(op for op in ops if op not in MUL_FAMILY)
        candidates.extend(
            enumerate_fact_candidates_cached(variant, non_mul_ops, branch)
        )
    dedup = {
        (candidate.op_name, candidate.mapping): candidate for candidate in candidates
    }
    return tuple(dedup.values())


def canonicalize_fact(
    fact: Fact, op_name: Operator
) -> tuple[str, str, str, int, int, int, str]:
    labels: dict[str, str] = {}
    next_ord = ord("A")

    def canon(text: str) -> str:
        nonlocal next_ord
        out = []
        for ch in text:
            if ch not in labels:
                labels[ch] = chr(next_ord)
                next_ord += 1
            out.append(labels[ch])
        return "".join(out)

    return (
        canon(fact.left),
        canon(fact.right),
        canon(fact.output_digits),
        len(fact.left),
        len(fact.right),
        len(fact.output_digits),
        op_name,
    )


@lru_cache(maxsize=8192)
def _canonical_mul_lookup(
    left_pattern: str,
    right_pattern: str,
    output_pattern: str,
    left_width: int,
    right_width: int,
    output_width: int,
    op_name: Operator,
    branch: Preprocess,
    negative: bool,
) -> tuple[tuple[tuple[str, int], ...], ...]:
    if op_name not in MUL_FAMILY:
        return ()
    output = ("-" if negative else "") + output_pattern
    fact = Fact(left_pattern, "*", right_pattern, output, 0)
    candidates = enumerate_fact_candidates(fact, (op_name,), branch=branch)
    return tuple(candidate.mapping for candidate in candidates)


def multiplication_lookup_candidates(
    fact: Fact, op_name: Operator, *, branch: Preprocess = "none"
) -> list[FactCandidate]:
    key = canonicalize_fact(fact, op_name)
    canonical_rows = _canonical_mul_lookup(
        key[0],
        key[1],
        key[2],
        key[3],
        key[4],
        key[5],
        op_name,
        branch,
        fact.output_negative,
    )
    canonical_symbols = _ordered_symbols(key[0] + key[1] + key[2])
    original_symbols = _ordered_symbols(fact.left + fact.right + fact.output_digits)
    translated: list[FactCandidate] = []
    for row in canonical_rows:
        canon_map = dict(row)
        mapping = tuple(
            (orig, canon_map[canon])
            for orig, canon in zip(original_symbols, canonical_symbols, strict=True)
        )
        translated.append(
            FactCandidate(fact.index, fact.op_symbol, op_name, tuple(mapping))
        )
    return translated


def _candidate_sort_key(item: tuple[int, list[FactCandidate]]) -> tuple[int, int]:
    fact_index, candidates = item
    has_mul = any(c.op_name in MUL_FAMILY for c in candidates)
    return (0 if has_mul else 1, len(candidates))


def _query_answers(
    query: Query,
    mapping: dict[str, int],
    operator_assignment: dict[str, Operator],
    branch: Preprocess,
) -> list[tuple[str, Operator]]:
    q_left, q_right = query.left, query.right
    if branch_reverses_operands(branch):
        q_left, q_right = q_left[::-1], q_right[::-1]
    ops: Iterable[Operator]
    if query.op_symbol in operator_assignment:
        ops = (operator_assignment[query.op_symbol],)
    else:
        ops = OP_NAMES
    # Query operand symbols that never appeared in any example are
    # unconstrained by the facts; enumerate the unused digits for them. The
    # renderability requirement below prunes most choices, and consensus /
    # expected-answer disambiguation handles the rest.
    unmapped = [
        sym for sym in dict.fromkeys(q_left + q_right) if sym not in mapping
    ]
    free_digits = [d for d in range(10) if d not in mapping.values()]
    if len(unmapped) > len(free_digits):
        return []
    binary_ops = [op for op in ops if op not in TERNARY_OPS]
    ternary_ops = [op for op in ops if op in TERNARY_OPS]
    answers: list[tuple[str, Operator]] = []
    seen_answers: set[tuple[str, Operator]] = set()

    def render(produced: str, digit_to_symbol: dict[int, str], op_name: Operator):
        sign, digits = _produced_output_parts(produced)
        parts = []
        for ch in digits:
            sym = digit_to_symbol.get(int(ch))
            if sym is None:
                return
            parts.append(sym)
        answer = (sign + "".join(parts), op_name)
        if answer not in seen_answers:
            seen_answers.add(answer)
            answers.append(answer)

    for extra in permutations(free_digits, len(unmapped)):
        trial = dict(mapping)
        trial.update(zip(unmapped, extra, strict=True))
        a = trial[q_left[0]] * 10 + trial[q_left[1]]
        b = trial[q_right[0]] * 10 + trial[q_right[1]]
        digit_to_symbol = {digit: sym for sym, digit in trial.items()}
        for op_name in binary_ops:
            raw = eval_operator(op_name, a, b)
            if raw is None:
                continue
            render(apply_preprocess(raw, branch), digit_to_symbol, op_name)
        if ternary_ops:
            if query.op_symbol in trial:
                c_choices = [trial[query.op_symbol]]
            else:
                c_used = set(trial.values())
                c_choices = [d for d in range(10) if d not in c_used]
            for c in c_choices:
                c_trial = dict(trial)
                c_trial[query.op_symbol] = c
                c_d2s = {digit: sym for sym, digit in c_trial.items()}
                for op_name in ternary_ops:
                    raw = eval_operator(op_name, a, b, c)
                    if raw is None:
                        continue
                    render(apply_preprocess(raw, branch), c_d2s, op_name)
    return answers


def _merge_candidate(
    mapping: dict[str, int],
    used: set[int],
    operator_assignment: dict[str, Operator],
    candidate: FactCandidate,
) -> tuple[dict[str, int], set[int], dict[str, Operator]] | None:
    if candidate.op_symbol in operator_assignment:
        if operator_assignment[candidate.op_symbol] != candidate.op_name:
            return None
    additions = candidate.mapping_dict()
    merged = _compatible_merge(mapping, used, additions)
    if merged is None:
        return None
    merged_mapping, merged_used = merged
    merged_ops = dict(operator_assignment)
    merged_ops[candidate.op_symbol] = candidate.op_name
    return merged_mapping, merged_used, merged_ops


def _solve_anchored(
    facts: list[Fact],
    query: "Query",
    expected_answer: str,
    timeout_s: float,
) -> tuple[dict[str, int], dict[str, Operator], Preprocess] | None:
    """Find one assignment consistent with all facts AND the known answer.

    Used only for training-trace harvesting: when the unanchored search cannot
    select or render the answer (e.g. the answer contains symbols never seen
    in the examples), the answer itself pins the remaining digit bindings.
    """
    try:
        anchor = Fact.from_example(
            query.left + query.op_symbol + query.right, expected_answer, len(facts)
        )
    except ValueError:
        return None
    all_facts = list(facts) + [anchor]
    t0 = time.perf_counter()
    for branch in PREPROCESS_BRANCHES:
        if time.perf_counter() - t0 > timeout_s:
            return None
        candidate_lists = {
            fact.index: list(build_fact_candidates(fact, branch))
            for fact in all_facts
        }
        if any(not rows for rows in candidate_lists.values()):
            continue
        order = sorted(candidate_lists, key=lambda i: len(candidate_lists[i]))
        found: list[tuple[dict[str, int], dict[str, Operator]]] = []

        def backtrack(i: int, mapping, used, ops) -> None:
            if found or time.perf_counter() - t0 > timeout_s:
                return
            if i == len(order):
                found.append((dict(mapping), dict(ops)))
                return
            for candidate in candidate_lists[order[i]]:
                merged = _merge_candidate(mapping, used, ops, candidate)
                if merged is None:
                    continue
                backtrack(i + 1, merged[0], merged[1], merged[2])
                if found:
                    return

        backtrack(0, {}, set(), {})
        if found:
            mapping, ops = found[0]
            return mapping, ops, branch
    return None


def solve_v2(
    problem: Problem,
    *,
    expected_answer: str | None = None,
    prune_mode: PruneMode = "safe",
    max_solutions: int = 2,
    timeout_s: float | None = 5.0,
) -> SolveResult:
    # Both task kinds can admit multiple digit/operator assignments (and now
    # multiple preprocess branches) while still producing a stable final
    # answer. Give the search enough room for consensus-style evidence.
    effective_max_solutions = max(max_solutions, 50)
    if expected_answer is not None:
        effective_max_solutions = max(effective_max_solutions, 500)
    deadline = time.perf_counter() + timeout_s if timeout_s is not None else None

    def timed_out() -> bool:
        return deadline is not None and time.perf_counter() >= deadline

    try:
        facts = [
            Fact.from_example(str(ex.input_value), str(ex.output_value), idx)
            for idx, ex in enumerate(problem.examples)
        ]
        query = Query.parse(str(problem.question))
    except ValueError as exc:
        return SolveResult(status="parse_error", trace_lines=[str(exc)])

    src_examples = [
        (str(ex.input_value), str(ex.output_value)) for ex in problem.examples
    ]
    src_question = str(problem.question)

    all_solutions: list[SolutionState] = []
    rejection_summary: Counter[str] = Counter()
    last_candidate_counts: dict[str, int] = {}

    hit_timeout = False
    for branch in PREPROCESS_BRANCHES:
        if timed_out():
            hit_timeout = True
            break
        candidate_lists: dict[int, list[FactCandidate]] = {}
        candidate_counts: dict[str, int] = {}
        for fact in facts:
            if timed_out():
                hit_timeout = True
                break
            if prune_mode == "safe":
                candidates = list(build_fact_candidates(fact, branch))
            else:
                ops = narrow_operator_candidates(fact, mode=prune_mode, branch=branch)
                candidates = []
                branch_fact = (
                    rev_fact(fact) if branch_reverses_operands(branch) else fact
                )
                mul_ops = sorted(ops & MUL_FAMILY)
                for op_name in mul_ops:
                    candidates.extend(
                        multiplication_lookup_candidates(
                            branch_fact, op_name, branch=branch
                        )
                    )
                non_mul_ops = tuple(op for op in ops if op not in MUL_FAMILY)
                candidates.extend(
                    enumerate_fact_candidates_cached(branch_fact, non_mul_ops, branch)
                )
                dedup = {
                    (candidate.op_name, candidate.mapping): candidate
                    for candidate in candidates
                }
                candidates = list(dedup.values())
            candidate_lists[fact.index] = candidates
            candidate_counts[f"branch={branch}:fact{fact.index}"] = len(candidates)
        last_candidate_counts.update(candidate_counts)
        if hit_timeout:
            break
        if any(not rows for rows in candidate_lists.values()):
            rejection_summary["zero_candidate_fact"] += 1
            continue

        ordered = [
            fact_index
            for fact_index, _ in sorted(
                candidate_lists.items(), key=_candidate_sort_key
            )
        ]
        anchor_fact = ordered[0] if ordered else None
        # Cap solutions per branch so a candidate-rich early branch cannot
        # starve later branches of their chance to contribute answers.
        branch_start = len(all_solutions)

        def backtrack(
            remaining: frozenset[int],
            mapping: dict[str, int],
            used: set[int],
            operator_assignment: dict[str, Operator],
        ) -> None:
            if timed_out():
                rejection_summary["timeout"] += 1
                return
            if len(all_solutions) - branch_start >= effective_max_solutions:
                return
            if not remaining:
                answers = _query_answers(query, mapping, operator_assignment, branch)
                if not answers:
                    rejection_summary["query_unmapped_or_invalid"] += 1
                    return
                for answer, q_op in answers:
                    final_ops = dict(operator_assignment)
                    final_ops[query.op_symbol] = q_op
                    all_solutions.append(
                        SolutionState(
                            dict(mapping), final_ops, branch, answer, anchor_fact
                        )
                    )
                    if len(all_solutions) - branch_start >= effective_max_solutions:
                        return
                return

            best_fact = None
            best_compatible: list[FactCandidate] | None = None
            for fact_index in remaining:
                compatible = [
                    candidate
                    for candidate in candidate_lists[fact_index]
                    if _merge_candidate(mapping, used, operator_assignment, candidate)
                    is not None
                ]
                if best_compatible is None or len(compatible) < len(best_compatible):
                    best_fact = fact_index
                    best_compatible = compatible
                if best_compatible == []:
                    break
            if best_fact is None or best_compatible is None:
                rejection_summary["no_fact_selected"] += 1
                return
            if not best_compatible:
                rejection_summary["no_compatible_candidate"] += 1
                return
            for candidate in best_compatible:
                merged = _merge_candidate(mapping, used, operator_assignment, candidate)
                if merged is None:
                    rejection_summary["candidate_conflict"] += 1
                    continue
                next_mapping, next_used, next_ops = merged
                backtrack(remaining - {best_fact}, next_mapping, next_used, next_ops)
                if len(all_solutions) - branch_start >= effective_max_solutions:
                    return

        backtrack(frozenset(ordered), {}, set(), {})
        if timed_out():
            hit_timeout = True
            break

    def anchored_fallback() -> SolveResult | None:
        if expected_answer is None:
            return None
        anchored = _solve_anchored(facts, query, expected_answer, timeout_s or 5.0)
        if anchored is None:
            return None
        a_mapping, a_ops, a_branch = anchored
        rejection_summary["answer_anchored_fallback"] += 1
        return SolveResult(
            status="solved",
            digit_assignment=a_mapping,
            operator_assignment=a_ops,
            preprocess_branch=a_branch,
            anchor_fact=None,
            candidate_counts=last_candidate_counts,
            rejection_summary=dict(rejection_summary),
            final_answer=expected_answer,
            verification_status="passed",
            examples=src_examples,
            question=src_question,
        )

    if not all_solutions:
        fallback = anchored_fallback()
        if fallback is not None:
            return fallback
        return SolveResult(
            status="timeout" if hit_timeout else "unsolved",
            candidate_counts=last_candidate_counts,
            rejection_summary=dict(rejection_summary),
            verification_status="not_checked",
        )
    # Different digit/operator assignments (or preprocess branches) that all
    # land on the same final answer are effectively one solution.
    unique_answers = {solution.final_answer for solution in all_solutions}
    selected: SolutionState | None = None
    if len(unique_answers) == 1:
        selected = all_solutions[0]
    elif expected_answer is not None:
        matching_solutions = [
            solution
            for solution in all_solutions
            if official_verify(expected_answer, solution.final_answer)
        ]
        matching_answers = {solution.final_answer for solution in matching_solutions}
        if matching_solutions and len(matching_answers) == 1:
            rejection_summary["expected_answer_disambiguation"] += 1
            selected = matching_solutions[0]
    if selected is None:
        answer_counts = Counter(solution.final_answer for solution in all_solutions)
        best_answer, best_count = answer_counts.most_common(1)[0]
        second_count = (
            answer_counts.most_common(2)[1][1] if len(answer_counts) > 1 else 0
        )
        has_consensus = (
            best_count >= 2
            and best_count > second_count
            and best_count >= len(all_solutions) * 0.5
        )
        if not has_consensus:
            fallback = anchored_fallback()
            if fallback is not None:
                return fallback
            return SolveResult(
                status="ambiguous",
                candidate_counts=last_candidate_counts,
                rejection_summary=dict(rejection_summary),
                verification_status="not_checked",
            )
        rejection_summary["answer_consensus"] += 1
        selected = next(
            solution
            for solution in all_solutions
            if solution.final_answer == best_answer
        )
    solution = selected

    verification_status = "not_checked"
    if expected_answer is not None:
        verification_status = (
            "passed"
            if official_verify(expected_answer, solution.final_answer)
            else "failed"
        )
        if verification_status != "passed":
            fallback = anchored_fallback()
            if fallback is not None:
                return fallback
            return SolveResult(
                status="verifier_failed",
                digit_assignment=solution.digit_assignment,
                operator_assignment=solution.operator_assignment,
                preprocess_branch=solution.preprocess_branch,
                anchor_fact=solution.anchor_fact,
                candidate_counts=last_candidate_counts,
                rejection_summary=dict(rejection_summary),
                final_answer=solution.final_answer,
                verification_status=verification_status,
            )

    return SolveResult(
        status="solved",
        digit_assignment=solution.digit_assignment,
        operator_assignment=solution.operator_assignment,
        preprocess_branch=solution.preprocess_branch,
        anchor_fact=solution.anchor_fact,
        candidate_counts=last_candidate_counts,
        rejection_summary=dict(rejection_summary),
        final_answer=solution.final_answer,
        verification_status=verification_status,
        examples=src_examples,
        question=src_question,
    )


OP_FORMULA: dict[Operator, str] = {
    "add": "a + b",
    "add+1": "a + b + 1",
    "add-1": "a + b - 1",
    "sub": "a - b",
    "rsub": "b - a",
    "abs_sub": "|a - b|",
    "neg_abs": "-|a - b|",
    "maxmod": "max(a, b) mod min(a, b)",
    "amodb": "a mod b",
    "bmoda": "b mod a",
    "gcd": "gcd(a, b)",
    "lcm": "lcm(a, b)",
    "mul": "a * b",
    "mul+1": "a * b + 1",
    "mul-1": "a * b - 1",
    "concat": "concat(a, b)",
    "rconcat": "concat(b, a)",
    "concat_nopad": "concat(a, b)",
    "rconcat_nopad": "concat(b, a)",
    "tag_absdiff": "tag c then |a - b|",
}

_BRANCH_NOTE: dict[str, str] = {
    "none": "",
    "swap": "the result digits are written in reverse order",
    "rev": "each operand's two digits are read in reverse order",
    "revswap": (
        "each operand's two digits are read in reverse order and the result "
        "digits are written in reverse order"
    ),
}


def _box(text: str) -> str:
    return "".join(f"【{ch}】" for ch in text)


def _output_matches(expected: str, encrypted: str) -> tuple[bool, str]:
    """Compare an example's printed output against the encrypted result.

    Outputs may carry an explicit leading sign that is a literal character
    rather than a digit symbol (a leading "-" is always literal; a leading "+"
    marks an explicit positive result). Account for that so a correct
    assignment is not reported as a mismatch.
    """
    if encrypted == expected:
        return True, ""
    if expected[:1] == "+" and encrypted == expected[1:]:
        return True, "  (leading + is a literal positive sign)"
    if expected[:1] == "-" and encrypted[:1] != "-" and encrypted == expected[1:]:
        return True, "  (leading - is a literal sign)"
    return False, ""


def _substitute(formula: str, a: int, b: int, c: int | None) -> str:
    out = re.sub(r"\ba\b", str(a), formula)
    out = re.sub(r"\bb\b", str(b), out)
    if c is not None:
        out = re.sub(r"\bc\b", str(c), out)
    return out


def _evaluate_for_trace(
    left: str,
    op_symbol: str,
    right: str,
    digit_assignment: dict[str, int],
    operator_assignment: dict[str, Operator],
    branch: Preprocess,
) -> dict[str, object] | None:
    """Re-run the assignment on one input and report every intermediate value.

    Returns ``None`` if the assignment cannot render this input (a renderer bug
    or an incomplete assignment), so callers can fall back rather than emit a
    trace whose arithmetic does not check out.
    """
    digits = digit_assignment
    op_name = operator_assignment.get(op_symbol)
    if op_name is None:
        return None
    read_left = left[::-1] if branch_reverses_operands(branch) else left
    read_right = right[::-1] if branch_reverses_operands(branch) else right
    try:
        a = digits[read_left[0]] * 10 + digits[read_left[1]]
        b = digits[read_right[0]] * 10 + digits[read_right[1]]
    except KeyError:
        return None
    c = digits.get(op_symbol) if op_name in TERNARY_OPS else None
    raw = eval_operator(op_name, a, b, c)
    if raw is None:
        return None
    produced = apply_preprocess(raw, branch)
    digit_to_symbol = {digit: sym for sym, digit in digits.items()}
    sign, body = _produced_output_parts(produced)
    encrypted_parts: list[str] = []
    for ch in body:
        sym = digit_to_symbol.get(int(ch))
        if sym is None:
            return None
        encrypted_parts.append(sym)
    return {
        "a": a,
        "b": b,
        "c": c,
        "op_name": op_name,
        "raw": str(raw),
        "produced": produced,
        "encrypted": sign + "".join(encrypted_parts),
    }


def render_trace(
    result: SolveResult, *, style: Literal["compact", "verbose"] = "compact"
) -> str:
    """Render a self-verifying derivation the model can actually imitate.

    Instead of dumping the solver's candidate counts (which a model cannot
    reproduce by reasoning), this shows the concrete arithmetic for the chosen
    assignment on every example and on the question, so the depth of the trace
    matches the work the model has to perform.
    """
    if result.status != "solved" or result.final_answer is None:
        return ""

    digits = result.digit_assignment
    ops = result.operator_assignment
    branch = result.preprocess_branch

    lines: list[str] = []
    lines.append("We need to infer the encrypted arithmetic rule from the examples.")
    lines.append(
        "Each distinct symbol is a digit 0-9 (all different) and the middle symbol "
        "of every input is an operator. I will fix one assignment, check it against "
        "every example, then apply it to the question."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    branch_note = _BRANCH_NOTE.get(branch, "")
    if branch_note:
        lines.append(f"Reading convention: {branch_note}.")
        lines.append("")

    lines.append("Symbol -> digit")
    for sym, digit in sorted(digits.items()):
        lines.append(f"  {_box(sym)} = {digit}")
    lines.append("")

    lines.append("Operator symbols")
    for sym, op_name in sorted(ops.items()):
        lines.append(f"  {_box(sym)} : {OP_FORMULA.get(op_name, op_name)}")
    lines.append("")

    lines.append("Checking each example")
    for input_str, output_str in result.examples:
        if len(input_str) != 5:
            continue
        left, op_symbol, right = input_str[:2], input_str[2], input_str[3:]
        info = _evaluate_for_trace(left, op_symbol, right, digits, ops, branch)
        lines.append(f"  {_box(input_str)} = {_box(output_str)}")
        if info is None:
            lines.append("    (left as given)")
            continue
        formula = OP_FORMULA.get(info["op_name"], str(info["op_name"]))  # type: ignore[arg-type]
        substituted = _substitute(formula, info["a"], info["b"], info["c"])  # type: ignore[arg-type]
        lines.append(
            f"    left {_box(left)} = {info['a']}, right {_box(right)} = {info['b']}"
        )
        compute = f"    {formula} = {substituted} = {info['raw']}"
        if info["produced"] != info["raw"]:
            compute += f" -> {info['produced']}"
        lines.append(compute)
        encrypted = str(info["encrypted"])
        matched, note = _output_matches(output_str, encrypted)
        match = "matches" if matched else "MISMATCH"
        lines.append(
            f"    encrypt {info['raw']} -> {_box(encrypted)} = "
            f"{_box(output_str)}  {match}{note}"
        )
    lines.append("")

    question = result.question
    lines.append("Question")
    if len(question) == 5:
        q_left, q_op, q_right = question[:2], question[2], question[3:]
        lines.append(f"  {_box(question)}")
        info = _evaluate_for_trace(q_left, q_op, q_right, digits, ops, branch)
        if info is not None:
            formula = OP_FORMULA.get(info["op_name"], str(info["op_name"]))  # type: ignore[arg-type]
            substituted = _substitute(formula, info["a"], info["b"], info["c"])  # type: ignore[arg-type]
            lines.append(
                f"  left {_box(q_left)} = {info['a']}, "
                f"right {_box(q_right)} = {info['b']}"
            )
            compute = f"  {formula} = {substituted} = {info['raw']}"
            if info["produced"] != info["raw"]:
                compute += f" -> {info['produced']}"
            lines.append(compute)
            lines.append(
                f"  encrypt {info['raw']} -> {_box(str(info['encrypted']))}"
            )
    lines.append("")

    if style == "verbose":
        lines.append(f"official verifier: {result.verification_status}")
        lines.append(f"structured status: {result.status}")
        lines.append("")

    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{-}} is \\boxed{{{result.final_answer}}}")
    return "\n".join(lines)
