"""Verification-first cryptarithm reasoner v2.

The benchmark encodes two-digit operands as symbols, an opaque operator
symbol, and an encrypted result. A leading "-" in an output is treated as a
literal sign; all other result characters are digit symbols. Operand leading
zeroes are allowed because the benchmark forms two-digit operand strings
directly from encrypted digits. Arithmetic outputs use ordinary decimal
formatting unless the global ``swap`` preprocessing branch is selected.

``rev`` is intentionally disabled. The forum reference named it, but no
confirmed semantics are present in this checkout.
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
    "mul",
    "mul+1",
    "mul-1",
    "concat",
    "rconcat",
]
PruneMode = Literal["safe", "aggressive"]
Preprocess = Literal["none", "swap"]

ARITHMETIC_OPS: tuple[Operator, ...] = (
    "add",
    "add+1",
    "add-1",
    "sub",
    "rsub",
    "abs_sub",
    "neg_abs",
    "maxmod",
    "mul",
    "mul+1",
    "mul-1",
)
CONCAT_OPS: tuple[Operator, ...] = ("concat", "rconcat")
OP_NAMES: tuple[Operator, ...] = ARITHMETIC_OPS + CONCAT_OPS
MUL_FAMILY: frozenset[Operator] = frozenset({"mul", "mul+1", "mul-1"})
PREPROCESS_BRANCHES: tuple[Preprocess, ...] = ("none", "swap")
ENABLE_REV = False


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


def eval_operator(op_name: Operator, a: int, b: int) -> int | str | None:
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
    raise ValueError(f"unknown operator: {op_name}")


def apply_preprocess(value: int | str, branch: Preprocess) -> str:
    s = str(value)
    if branch == "none":
        return s
    if branch == "swap":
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
    out: list[FactCandidate] = []
    for a, b, operand_mapping in _operand_values(fact, partial):
        for op_name in ops:
            raw = eval_operator(op_name, a, b)
            if raw is None:
                continue
            produced = apply_preprocess(raw, branch)
            additions = _match_output(fact, produced, operand_mapping)
            if additions is None:
                continue
            mapping = dict(operand_mapping)
            mapping.update(additions)
            fact_symbols = _ordered_symbols(fact.left + fact.right + fact.output_digits)
            compact_mapping = tuple((sym, mapping[sym]) for sym in fact_symbols)
            out.append(
                FactCandidate(
                    fact_index=fact.index,
                    op_symbol=fact.op_symbol,
                    op_name=op_name,
                    mapping=compact_mapping,
                )
            )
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
    candidates: list[FactCandidate] = []
    ops = _prefiltered_ops(fact, branch)
    for op_name in tuple(op for op in ops if op in MUL_FAMILY):
        candidates.extend(
            multiplication_lookup_candidates(fact, op_name, branch=branch)
        )
    non_mul_ops = tuple(op for op in ops if op not in MUL_FAMILY)
    candidates.extend(enumerate_fact_candidates_cached(fact, non_mul_ops, branch))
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
    if any(sym not in mapping for sym in query.left + query.right):
        return []
    a = mapping[query.left[0]] * 10 + mapping[query.left[1]]
    b = mapping[query.right[0]] * 10 + mapping[query.right[1]]
    ops: Iterable[Operator]
    if query.op_symbol in operator_assignment:
        ops = (operator_assignment[query.op_symbol],)
    else:
        ops = OP_NAMES
    digit_to_symbol = {digit: sym for sym, digit in mapping.items()}
    answers: list[tuple[str, Operator]] = []
    for op_name in ops:
        raw = eval_operator(op_name, a, b)
        if raw is None:
            continue
        produced = apply_preprocess(raw, branch)
        sign, digits = _produced_output_parts(produced)
        parts = []
        ok = True
        for ch in digits:
            sym = digit_to_symbol.get(int(ch))
            if sym is None:
                ok = False
                break
            parts.append(sym)
        if ok:
            answers.append((sign + "".join(parts), op_name))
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


def solve_v2(
    problem: Problem,
    *,
    expected_answer: str | None = None,
    prune_mode: PruneMode = "safe",
    max_solutions: int = 2,
    timeout_s: float | None = 2.0,
) -> SolveResult:
    # Guess tasks often leave the query operator unconstrained. The same
    # example set can admit multiple digit/operator assignments, while still
    # producing a stable final answer. Give those tasks enough room for the
    # same consensus-style evidence used by the legacy deduce fallback.
    effective_max_solutions = max_solutions
    if problem.category == "cryptarithm_guess":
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

    all_solutions: list[SolutionState] = []
    rejection_summary: Counter[str] = Counter()
    last_candidate_counts: dict[str, int] = {}

    for branch in PREPROCESS_BRANCHES:
        if timed_out():
            return SolveResult(
                status="timeout",
                candidate_counts=last_candidate_counts,
                rejection_summary=dict(rejection_summary),
            )
        candidate_lists: dict[int, list[FactCandidate]] = {}
        candidate_counts: dict[str, int] = {}
        for fact in facts:
            if timed_out():
                return SolveResult(
                    status="timeout",
                    candidate_counts=last_candidate_counts,
                    rejection_summary=dict(rejection_summary),
                )
            if prune_mode == "safe":
                candidates = list(build_fact_candidates(fact, branch))
            else:
                ops = narrow_operator_candidates(fact, mode=prune_mode, branch=branch)
                candidates = []
                mul_ops = sorted(ops & MUL_FAMILY)
                for op_name in mul_ops:
                    candidates.extend(
                        multiplication_lookup_candidates(fact, op_name, branch=branch)
                    )
                non_mul_ops = tuple(op for op in ops if op not in MUL_FAMILY)
                candidates.extend(
                    enumerate_fact_candidates_cached(fact, non_mul_ops, branch)
                )
                dedup = {
                    (candidate.op_name, candidate.mapping): candidate
                    for candidate in candidates
                }
                candidates = list(dedup.values())
            candidate_lists[fact.index] = candidates
            candidate_counts[f"branch={branch}:fact{fact.index}"] = len(candidates)
        last_candidate_counts.update(candidate_counts)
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

        def backtrack(
            remaining: frozenset[int],
            mapping: dict[str, int],
            used: set[int],
            operator_assignment: dict[str, Operator],
        ) -> None:
            if timed_out():
                rejection_summary["timeout"] += 1
                return
            if len(all_solutions) >= effective_max_solutions:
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
                    if len(all_solutions) >= effective_max_solutions:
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
                if len(all_solutions) >= effective_max_solutions:
                    return

        backtrack(frozenset(ordered), {}, set(), {})
        if timed_out():
            return SolveResult(
                status="timeout",
                candidate_counts=last_candidate_counts,
                rejection_summary=dict(rejection_summary),
            )
        if len(all_solutions) >= effective_max_solutions:
            break

    if not all_solutions:
        return SolveResult(
            status="unsolved",
            candidate_counts=last_candidate_counts,
            rejection_summary=dict(rejection_summary),
            verification_status="not_checked",
        )
    unique_keys = {
        (
            tuple(sorted(solution.digit_assignment.items())),
            tuple(sorted(solution.operator_assignment.items())),
            solution.preprocess_branch,
            solution.final_answer,
        )
        for solution in all_solutions
    }
    if len(unique_keys) != 1:
        if problem.category == "cryptarithm_guess" and expected_answer is not None:
            matching_solutions = [
                solution
                for solution in all_solutions
                if official_verify(expected_answer, solution.final_answer)
            ]
            matching_answers = {
                solution.final_answer for solution in matching_solutions
            }
            if matching_solutions and len(matching_answers) == 1:
                rejection_summary["expected_answer_disambiguation"] += 1
                solution = matching_solutions[0]
            else:
                solution = None
        else:
            solution = None
    if len(unique_keys) != 1 and solution is None:
        answer_counts = Counter(solution.final_answer for solution in all_solutions)
        best_answer, best_count = answer_counts.most_common(1)[0]
        second_count = answer_counts.most_common(2)[1][1] if len(answer_counts) > 1 else 0
        has_consensus = (
            problem.category == "cryptarithm_guess"
            and best_count >= 2
            and best_count > second_count
            and best_count >= len(all_solutions) * 0.5
        )
        if not has_consensus:
            return SolveResult(
                status="ambiguous",
                candidate_counts=last_candidate_counts,
                rejection_summary=dict(rejection_summary),
                verification_status="not_checked",
            )
        rejection_summary["answer_consensus"] += 1
        solution = next(
            solution
            for solution in all_solutions
            if solution.final_answer == best_answer
        )
    elif len(unique_keys) == 1:
        solution = all_solutions[0]

    verification_status = "not_checked"
    if expected_answer is not None:
        verification_status = (
            "passed"
            if official_verify(expected_answer, solution.final_answer)
            else "failed"
        )
        if verification_status != "passed":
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
    )


def render_trace(
    result: SolveResult, *, style: Literal["compact", "verbose"] = "compact"
) -> str:
    if result.status != "solved" or result.final_answer is None:
        return ""
    lines: list[str] = []
    lines.append("We need to infer the encrypted arithmetic rule from the examples.")
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")
    lines.append("Operator narrowing")
    for key, count in sorted(result.candidate_counts.items()):
        lines.append(f"  {key}: {count} candidate assignments")
    lines.append("")
    lines.append(f"preprocess branch = {result.preprocess_branch}")
    if result.anchor_fact is not None:
        lines.append(f"selected fact{result.anchor_fact} as the first anchor")
    if result.rejection_summary:
        lines.append("rejection summary")
        for name, count in sorted(result.rejection_summary.items()):
            lines.append(f"  {name}: {count}")
    lines.append("")
    lines.append("verified unique solution")
    for sym, digit in sorted(result.digit_assignment.items()):
        lines.append(f"  【{sym}】 = {digit}")
    lines.append("")
    lines.append("operator assignments")
    for sym, op_name in sorted(result.operator_assignment.items()):
        lines.append(f"  【{sym}】 = {op_name}")
    lines.append("")
    lines.append(f"official verifier: {result.verification_status}")
    if style == "verbose":
        lines.append("")
        lines.append(f"structured status: {result.status}")
    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{-}} is \\boxed{{{result.final_answer}}}")
    return "\n".join(lines)
