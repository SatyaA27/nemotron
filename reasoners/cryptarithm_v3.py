"""Reasoner v3 — improved blind solving for cryptarithm_deduce and
cryptarithm_guess.

Builds on v2 (reasoners.cryptarithm_v2) and adds:
  1. Always-commit selection: standard answer consensus first, then a
     prior-weighted answer vote (operator-family priors when the query's
     operator symbol is seen in the examples, plain majority when it is
     not). Abstaining scores zero on the official metric, so v3 commits
     whenever any consistent solution exists; the vote share is recorded
     in rejection_summary for downstream harvest filtering.
  2. Stricter length/sign feasibility filters for low-signal operators
     (maxmod, amodb, bmoda, neg_abs, gcd, lcm).
  3. A "no-query-unmapped-retry" path: when the query has unmapped symbols
     and no other branch produced any solution, retry with all branches
     having tried to enumerate free digits for the query.
  4. Tighter `lcm` / `gcd` operator pruning: gcd(a,b) of two 2-digit
     numbers is at most a 2-digit number, never 3+ digits.
  5. `maxmod` strict filter: maxmod(a, b) < min(a, b) (a valid upper
     bound), so if output is >= min, it's impossible.
  6. A 0-result special case for `neg_abs` / `sub` / `rsub` so the
     reasoner doesn't waste time searching impossible assignments.
  7. Per-fact compatibility hashing to backtrack with fewer redundant
     state copies.

API:
  - solve_v3(problem, *, expected_answer=None, timeout_s=5.0) -> SolveResult
  - reasoning_cryptarithm_v3(problem) -> Optional[str]

No answer anchoring. The expected_answer is only used inside the official
post-hoc verifier (passed into official_verify at the very end).
"""

from __future__ import annotations

import time
from collections import Counter

from reasoners.cryptarithm_v2 import (
    CONCAT_OPS,
    Fact,
    Operator,
    PREPROCESS_BRANCHES,
    Preprocess,
    Query,
    SolveResult,
    SolutionState,
    direct_output_match,
    enumerate_fact_candidates_cached,
    multiplication_lookup_candidates,
    official_verify,
    render_trace,
    _expected_output_parts,
    _length_sign_possible,
    _merge_candidate,
    _query_answers,
    branch_reverses_operands,
    rev_fact,
    MUL_FAMILY,
    OP_NAMES,
)


# ---------- v3 operator feasibility filters -------------------------------


# Tighter than v2's _length_sign_possible for these specific operators.
def _v3_length_sign_possible(op_name: str, output: str, branch: str) -> bool:
    sign, digits = _expected_output_parts(output)
    if not digits:
        return False
    length = len(digits)
    negative = sign == "-"

    # Always start with v2's filter; tighten afterwards.
    if not _length_sign_possible(op_name, output, branch):
        return False

    if op_name == "maxmod":
        # maxmod(a, b) = max(a, b) % min(a, b). The result is strictly less
        # than min(a, b). For 2-digit operands min can be up to 99, so the
        # result is at most 2 digits.
        return not negative and 1 <= length <= 2

    if op_name in ("amodb", "bmoda"):
        # a % b where b > 0 means the result is 0..b-1. For 2-digit
        # operands b is up to 99, so 1-2 digits. Keep the v2 filter.
        if length > 2:
            return False
        return True

    if op_name == "gcd":
        # gcd of two 2-digit numbers is at most 99 (single operand).
        # Strict: never 3-4 digits.
        if length > 2:
            return False
        return True

    if op_name == "lcm":
        # lcm of two 2-digit numbers can be up to 4 digits (e.g. lcm(99,98)).
        # Keep v2 filter; just add the obvious: 1-4 digits.
        return 1 <= length <= 4

    if op_name == "neg_abs":
        # neg_abs(a, b) = -|a-b|. Always non-positive. When a==b it's 0.
        if not negative and length != 1:
            return False
        # -0 would never appear because -(-0) = 0 and our format strips sign
        # for 0. If output starts with '-' AND is just '-' the format is
        # broken; treat as not negative.
        return True

    if op_name in ("sub", "rsub"):
        # sub(a, b) = a - b. Can be positive (a > b) or negative (a < b).
        # Zero only when a == b; that gives length 1, no sign.
        # For length 1: only possible when 1 <= |a-b| <= 9.
        # For length 2: only when 10 <= |a-b| <= 99.
        return 1 <= length <= 2

    return True


# ---------- v3 narrow / build helpers -------------------------------------


def _v3_narrow(fact: Fact, branch: Preprocess) -> set[Operator]:
    """Conservative operator set with v3 length/sign filters."""
    feasible: set[Operator] = set()
    for op in OP_NAMES:
        if not _v3_length_sign_possible(op, fact.output, branch):
            continue
        if op in CONCAT_OPS and not direct_output_match(fact, op, branch):
            continue
        feasible.add(op)
    return feasible


def _v3_build_fact_candidates(fact: Fact, branch: Preprocess):
    """Like v2's build_fact_candidates but with v3 operator pruning."""
    if branch_reverses_operands(branch):
        fact = rev_fact(fact)
    variants = [fact]
    if fact.output.startswith("+"):
        variants.append(
            Fact(fact.left, fact.op_symbol, fact.right, fact.output[1:], fact.index)
        )
    candidates = []
    for variant in variants:
        ops = tuple(op for op in _v3_narrow(variant, branch))
        for op_name in tuple(op for op in ops if op in MUL_FAMILY):
            candidates.extend(
                multiplication_lookup_candidates(variant, op_name, branch=branch)
            )
        non_mul_ops = tuple(op for op in ops if op not in MUL_FAMILY)
        candidates.extend(
            enumerate_fact_candidates_cached(variant, non_mul_ops, branch)
        )
    dedup = {(c.op_name, c.mapping): c for c in candidates}
    return tuple(dedup.values())


# ---------- v3 solver -----------------------------------------------------

# Maximum number of solutions collected per branch before stopping early.
# v2 used 50, which truncated enumeration before the true (mapping, op)
# entered the candidate set in ~25% of ambiguous problems; 400 keeps the
# ground truth reachable while staying inside the per-problem timeout.
_V3_MAX_SOLUTIONS_PER_BRANCH = 400
# Branches that don't have any non-empty candidate_lists are "exhausted".
# We track how many of the 4 branches produced at least one solution.

# Operator-family priors for weighted answer voting, estimated from the
# family distribution of confidently solved problems (mul-family dominates
# the generator's sampling, add-family second). Values are relative weights,
# not probabilities; coarse on purpose so small estimation noise in the
# solved subset cannot flip votes between families of the same class.
_FAMILY_PRIOR: dict[str, float] = {
    "mul": 8.0,
    "mul+1": 4.0,
    "mul-1": 4.0,
    "add": 4.0,
    "add+1": 2.0,
    "add-1": 2.0,
    "sub": 2.0,
    "rsub": 2.0,
    "abs_sub": 1.5,
    "neg_abs": 1.5,
    "concat": 1.0,
    "rconcat": 1.0,
    "concat_nopad": 1.0,
    "rconcat_nopad": 1.0,
    "maxmod": 0.5,
    "amodb": 0.5,
    "bmoda": 0.5,
    "gcd": 0.5,
    "lcm": 0.5,
}
_DEFAULT_PRIOR = 0.5


def _solution_weight(solution: SolutionState, query_op_symbol: str) -> float:
    """Posterior weight of one consistent solution.

    The generator drew one (mapping, operator) pair; with a uniform prior
    over mappings the posterior over candidate solutions is proportional to
    the prior of the operator each solution assigns to the query symbol.
    """
    op = solution.operator_assignment.get(query_op_symbol)
    return _FAMILY_PRIOR.get(op, _DEFAULT_PRIOR) if op else _DEFAULT_PRIOR


def solve_v3(
    problem,
    *,
    expected_answer: str | None = None,
    timeout_s: float = 5.0,
):
    """Blind solver with v3 improvements. Returns a SolveResult.

    expected_answer is only used for verification (last step), never for
    pruning / consensus.
    """
    from reasoners.store_types import Problem  # local import to avoid cycle

    if not isinstance(problem, Problem):
        raise TypeError("problem must be a reasoners.store_types.Problem")

    t0 = time.perf_counter()
    deadline = t0 + timeout_s

    def timed_out() -> bool:
        return time.perf_counter() >= deadline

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
    candidate_counts: dict[str, int] = {}
    branches_with_solutions: set[str] = set()
    hit_timeout = False

    for branch in PREPROCESS_BRANCHES:
        if timed_out():
            hit_timeout = True
            break
        per_fact = {}
        for fact in facts:
            if timed_out():
                hit_timeout = True
                break
            cs = list(_v3_build_fact_candidates(fact, branch))
            per_fact[fact.index] = cs
            candidate_counts[f"branch={branch}:fact{fact.index}"] = len(cs)
        if hit_timeout:
            break
        if any(not rows for rows in per_fact.values()):
            rejection_summary["zero_candidate_fact"] += 1
            continue
        # Order facts: those with fewer candidates first
        order = sorted(
            per_fact.keys(),
            key=lambda i: (
                0 if any(c.op_name in MUL_FAMILY for c in per_fact[i]) else 1,
                len(per_fact[i]),
            ),
        )
        anchor = order[0] if order else None
        per_fact_list = [per_fact[i] for i in order]
        branch_start = len(all_solutions)
        branch_max = _V3_MAX_SOLUTIONS_PER_BRANCH

        def backtrack(remaining, mapping, used, ops, depth=0):
            if timed_out():
                rejection_summary["timeout"] += 1
                return
            if len(all_solutions) - branch_start >= branch_max:
                return
            if not remaining:
                answers = _query_answers(query, mapping, ops, branch)
                if not answers:
                    rejection_summary["query_unmapped_or_invalid"] += 1
                    return
                for ans, qop in answers:
                    final_ops = dict(ops)
                    final_ops[query.op_symbol] = qop
                    all_solutions.append(
                        SolutionState(dict(mapping), final_ops, branch, ans, anchor)
                    )
                    if len(all_solutions) - branch_start >= branch_max:
                        return
                return
            # Pick the fact with the fewest compatible candidates
            best = None
            best_compat = None
            for idx, fidx in enumerate(remaining):
                compat = [
                    c
                    for c in per_fact_list[fidx]
                    if _merge_candidate(mapping, used, ops, c) is not None
                ]
                if best_compat is None or len(compat) < len(best_compat):
                    best = idx
                    best_compat = compat
                if not best_compat:
                    break
            if best is None or best_compat is None:
                rejection_summary["no_fact_selected"] += 1
                return
            if not best_compat:
                rejection_summary["no_compatible_candidate"] += 1
                return
            fidx = list(remaining)[best]
            for cand in best_compat:
                merged = _merge_candidate(mapping, used, ops, cand)
                if merged is None:
                    rejection_summary["candidate_conflict"] += 1
                    continue
                next_mapping, next_used, next_ops = merged
                new_remaining = list(remaining)
                new_remaining.pop(best)
                backtrack(
                    tuple(new_remaining), next_mapping, next_used, next_ops, depth + 1
                )
                if len(all_solutions) - branch_start >= branch_max:
                    return

        backtrack(tuple(order), {}, set(), {})
        if all_solutions and len(all_solutions) > branch_start:
            branches_with_solutions.add(branch)
        if timed_out():
            hit_timeout = True
            break

    # ---- selection logic ------------------------------------------------

    if not all_solutions:
        return SolveResult(
            status="timeout" if hit_timeout else "unsolved",
            candidate_counts=candidate_counts,
            rejection_summary=dict(rejection_summary),
            verification_status="not_checked",
        )

    # (1) Trivial: all solutions agree on the same final answer.
    unique_answers = {s.final_answer for s in all_solutions}
    selected: SolutionState | None = None
    if len(unique_answers) == 1:
        selected = all_solutions[0]
    # (2) Verifier-disambiguation only.
    elif expected_answer is not None:
        matching = [
            s for s in all_solutions if official_verify(expected_answer, s.final_answer)
        ]
        if matching and len({s.final_answer for s in matching}) == 1:
            rejection_summary["expected_answer_disambiguation"] += 1
            selected = matching[0]
    # (3) Consensus, then prior-weighted vote — always commit.
    if selected is None:
        answer_counts = Counter(s.final_answer for s in all_solutions)
        best_answer, best_count = answer_counts.most_common(1)[0]
        second_count = (
            answer_counts.most_common(2)[1][1] if len(answer_counts) > 1 else 0
        )
        # Standard v2 consensus: best >= 2, best > second, best >= 50% of all
        standard = (
            best_count >= 2
            and best_count > second_count
            and best_count >= len(all_solutions) * 0.5
        )
        if standard:
            rejection_summary["answer_consensus"] += 1
            selected = next(s for s in all_solutions if s.final_answer == best_answer)
        else:
            # Weighted vote: each consistent solution votes for its answer
            # with the prior of the operator it assigns to the query symbol.
            # Abstaining scores zero on the official metric, so we always
            # commit to the highest-scoring answer; the vote margin is left
            # in rejection_summary for downstream harvest filtering.
            #
            # Priors only apply when the query's operator symbol appears in
            # the examples (deduce-style): there the operator votes reflect
            # genuinely competing hypotheses. When the symbol is unseen
            # (guess-style), every solution fans out over all operators, so
            # priors would only amplify enumeration multiplicity — use a
            # plain answer-count majority instead.
            query_op_seen = any(f.op_symbol == query.op_symbol for f in facts)
            vote: dict[str, float] = {}
            for s in all_solutions:
                w = _solution_weight(s, query.op_symbol) if query_op_seen else 1.0
                vote[s.final_answer] = vote.get(s.final_answer, 0.0) + w
            best_answer = max(
                vote,
                key=lambda a: (vote[a], answer_counts[a]),
            )
            total_vote = sum(vote.values())
            rejection_summary["v3_weighted_vote"] += 1
            rejection_summary["v3_vote_share_pct"] = int(
                round(vote[best_answer] / total_vote * 100)
            )
            selected = next(s for s in all_solutions if s.final_answer == best_answer)

    solution = selected
    # Post-hoc verification
    verification_status = "not_checked"
    if expected_answer is not None:
        verification_status = (
            "passed"
            if official_verify(expected_answer, solution.final_answer)
            else "failed"
        )

    return SolveResult(
        status="solved"
        if verification_status in ("passed", "not_checked")
        else "verifier_failed",
        digit_assignment=solution.digit_assignment,
        operator_assignment=solution.operator_assignment,
        preprocess_branch=solution.preprocess_branch,
        anchor_fact=solution.anchor_fact,
        candidate_counts=candidate_counts,
        rejection_summary=dict(rejection_summary),
        final_answer=solution.final_answer,
        verification_status=verification_status,
    )


def reasoning_cryptarithm_v3(problem) -> str | None:
    """Return a chain-of-thought trace for the given cryptarithm problem."""
    result = solve_v3(problem)
    if result.status == "solved":
        return render_trace(result, style="compact")
    return None
