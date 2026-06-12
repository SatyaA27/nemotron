"""Deep failure analysis for cryptarithm_deduce and cryptarithm_guess.

For every non-correct problem, records:
- status, candidate solutions (mapping + operator + answer), ground-truth answer.
- For AMBIGUOUS: is the ground truth in the candidate set?
- For UNSOLVED: what operator family is ground truth?
- For verifier_failed: concrete formatting/extraction issues.
- For guess: consensus/tie-break analysis.

Run with: uv run python scripts/crypt_failure_analysis.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.cryptarithm_v2 import (
    PREPROCESS_BRANCHES,
    Fact,
    Query,
    SolutionState,
    _merge_candidate,
    _query_answers,
    MUL_FAMILY,
    OP_NAMES,
    official_verify,
    build_fact_candidates,
)
from reasoners.cryptarithm_v3 import solve_v3, _v3_build_fact_candidates
from reasoners.store_types import Problem
from reasoning import extract_answer


def load_problems(category: str) -> list[Problem]:
    out: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("category") == category:
            out.append(Problem.from_payload(payload))
    return out


def collect_all_solutions(problem: Problem, timeout_s: float = 5.0) -> list[SolutionState]:
    """Run the backtracking search and collect ALL candidate solutions (up to 500)."""
    import time as _time
    from reasoners.cryptarithm_v2 import SolutionState

    t0 = _time.perf_counter()
    deadline = t0 + timeout_s

    def timed_out():
        return _time.perf_counter() >= deadline

    try:
        facts = [
            Fact.from_example(str(ex.input_value), str(ex.output_value), idx)
            for idx, ex in enumerate(problem.examples)
        ]
        query = Query.parse(str(problem.question))
    except ValueError:
        return []

    all_solutions: list[SolutionState] = []
    MAX_PER_BRANCH = 200  # more than default 50 to see full candidate set

    for branch in PREPROCESS_BRANCHES:
        if timed_out():
            break
        per_fact = {}
        for fact in facts:
            if timed_out():
                break
            cs = list(_v3_build_fact_candidates(fact, branch))
            per_fact[fact.index] = cs

        if any(not rows for rows in per_fact.values()):
            continue

        order = sorted(
            per_fact.keys(),
            key=lambda i: (
                0 if any(c.op_name in MUL_FAMILY for c in per_fact[i]) else 1,
                len(per_fact[i]),
            ),
        )
        per_fact_list = [per_fact[i] for i in order]
        branch_start = len(all_solutions)

        def backtrack(remaining, mapping, used, ops):
            if timed_out() or len(all_solutions) - branch_start >= MAX_PER_BRANCH:
                return
            if not remaining:
                answers = _query_answers(query, mapping, ops, branch)
                for ans, qop in answers:
                    final_ops = dict(ops)
                    final_ops[query.op_symbol] = qop
                    all_solutions.append(
                        SolutionState(dict(mapping), final_ops, branch, ans, None)
                    )
                    if len(all_solutions) - branch_start >= MAX_PER_BRANCH:
                        return
                return
            best = None
            best_compat = None
            for idx, fidx in enumerate(remaining):
                compat = [
                    c for c in per_fact_list[fidx]
                    if _merge_candidate(mapping, used, ops, c) is not None
                ]
                if best_compat is None or len(compat) < len(best_compat):
                    best = idx
                    best_compat = compat
                if not best_compat:
                    break
            if best is None or not best_compat:
                return
            fidx = list(remaining)[best]
            for cand in best_compat:
                merged = _merge_candidate(mapping, used, ops, cand)
                if merged is None:
                    continue
                next_mapping, next_used, next_ops = merged
                new_remaining = list(remaining)
                new_remaining.pop(best)
                backtrack(tuple(new_remaining), next_mapping, next_used, next_ops)
                if len(all_solutions) - branch_start >= MAX_PER_BRANCH:
                    return

        backtrack(tuple(order), {}, set(), {})

    return all_solutions


def brute_force_ground_truth_op(problem: Problem, timeout_s: float = 10.0) -> dict | None:
    """For UNSOLVED problems: try to find (mapping, op) consistent with all examples + answer."""
    import time as _time

    t0 = _time.perf_counter()
    deadline = t0 + timeout_s

    try:
        facts = [
            Fact.from_example(str(ex.input_value), str(ex.output_value), idx)
            for idx, ex in enumerate(problem.examples)
        ]
        query = Query.parse(str(problem.question))
        answer_fact = Fact.from_example(
            query.left + query.op_symbol + query.right,
            problem.answer,
            len(facts)
        )
        all_facts = facts + [answer_fact]
    except ValueError:
        return None

    for branch in PREPROCESS_BRANCHES:
        if _time.perf_counter() >= deadline:
            break
        # Build candidates for all facts including anchor
        candidate_lists = {}
        valid = True
        for fact in all_facts:
            cs = list(build_fact_candidates(fact, branch))
            if not cs:
                valid = False
                break
            candidate_lists[fact.index] = cs
        if not valid:
            continue

        order = sorted(candidate_lists, key=lambda i: len(candidate_lists[i]))
        found = []

        def backtrack(idx, mapping, used, ops):
            if found or _time.perf_counter() >= deadline:
                return
            if idx == len(order):
                found.append({"mapping": dict(mapping), "ops": dict(ops), "branch": branch})
                return
            fidx = order[idx]
            for cand in candidate_lists[fidx]:
                merged = _merge_candidate(mapping, used, ops, cand)
                if merged is None:
                    continue
                backtrack(idx + 1, merged[0], merged[1], merged[2])
                if found:
                    return

        backtrack(0, {}, set(), {})
        if found:
            return found[0]

    return None


def analyze_verifier_failed(problem: Problem, result) -> dict:
    """Analyze why a solved problem fails verification."""
    from reasoners.cryptarithm_v3 import reasoning_cryptarithm_v3

    trace = reasoning_cryptarithm_v3(problem)
    submission = extract_answer(trace) if trace else ""

    issues = []
    if not submission:
        issues.append("no_submission_extracted")
    elif "}" in problem.answer:
        issues.append("answer_contains_brace")
    else:
        # Check if solver's answer vs ground truth
        if result.final_answer and result.final_answer != submission:
            issues.append(f"extraction_mismatch: solver={result.final_answer!r} extracted={submission!r}")
        if not official_verify(problem.answer, submission):
            issues.append(f"wrong_answer: submitted={submission!r} gt={problem.answer!r}")

    return {
        "id": problem.id,
        "gt_answer": problem.answer,
        "solver_answer": result.final_answer,
        "submission": submission,
        "issues": issues,
    }


def _process_problem(args):
    """Worker for multiprocessing."""
    problem_payload, category = args
    problem = Problem.from_payload(problem_payload)

    result = solve_v3(problem)

    is_scorable = "}" not in problem.answer
    from reasoners.cryptarithm_v3 import reasoning_cryptarithm_v3

    trace = reasoning_cryptarithm_v3(problem)
    submission = extract_answer(trace) if trace else ""
    is_correct = (
        is_scorable
        and result.status == "solved"
        and bool(submission)
        and official_verify(problem.answer, submission)
    )

    out = {
        "id": problem.id,
        "category": category,
        "status": result.status,
        "gt_answer": problem.answer,
        "is_scorable": is_scorable,
        "is_correct": is_correct,
        "solver_answer": result.final_answer,
        "submission": submission,
        "rejection": dict(result.rejection_summary),
        "operator_assignment": dict(result.operator_assignment) if result.operator_assignment else {},
    }

    if result.status == "ambiguous" and is_scorable:
        # Collect all candidate solutions to check if GT is among them
        solutions = collect_all_solutions(problem)
        candidate_answers = [s.final_answer for s in solutions]
        candidate_ops = list({
            op for s in solutions for op in s.operator_assignment.values()
        })
        gt_in_candidates = any(official_verify(problem.answer, a) for a in candidate_answers)
        unique_answers = list(set(candidate_answers))
        out["candidates"] = {
            "count": len(solutions),
            "unique_answers": unique_answers[:20],  # cap for JSON size
            "gt_in_candidates": gt_in_candidates,
            "candidate_ops": candidate_ops,
            "answer_counts": dict(Counter(candidate_answers).most_common(10)),
        }

    elif result.status == "unsolved" and is_scorable:
        # Try to find the ground truth operator
        gt_info = brute_force_ground_truth_op(problem)
        out["gt_operator_info"] = gt_info

    elif result.status == "solved" and not is_correct and is_scorable:
        # verifier_failed: analyze why
        issues = []
        if not submission:
            issues.append("no_submission_extracted")
        else:
            if result.final_answer and result.final_answer != submission:
                issues.append(f"extraction_mismatch: solver={result.final_answer!r} extracted={submission!r}")
            if not official_verify(problem.answer, submission):
                issues.append(f"wrong_answer: submitted={submission!r} gt={problem.answer!r}")
        out["verifier_failed_issues"] = issues

    return out


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_path = ROOT / "artifacts" / "crypt_failure_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for category in ["cryptarithm_deduce", "cryptarithm_guess"]:
        print(f"\n=== {category} ===")
        problems = load_problems(category)
        if args.limit:
            problems = problems[:args.limit]
        total = len(problems)
        print(f"  Loaded {total} problems")

        payloads = [(p.to_payload(), category) for p in problems]

        t0 = time.perf_counter()
        results = []

        with mp.Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap(_process_problem, payloads, chunksize=4), 1):
                results.append(r)
                if i % 50 == 0:
                    elapsed = time.perf_counter() - t0
                    print(f"  [{i}/{total}] elapsed={elapsed:.1f}s", flush=True)

        elapsed = time.perf_counter() - t0
        print(f"  Done in {elapsed:.1f}s")

        # Aggregate
        status_counts = Counter(r["status"] for r in results)
        scorable = [r for r in results if r["is_scorable"]]
        correct = [r for r in results if r["is_correct"]]
        n_scorable = len(scorable)
        n_correct = len(correct)

        # AMBIGUOUS analysis
        ambiguous = [r for r in results if r["status"] == "ambiguous" and r["is_scorable"]]
        amb_gt_in_cands = [r for r in ambiguous if r.get("candidates", {}).get("gt_in_candidates")]
        # How many have all candidates agreeing on the same answer?
        amb_answer_level_unique = [
            r for r in ambiguous
            if len(r.get("candidates", {}).get("unique_answers", [])) == 1
        ]
        # Majority vote analysis
        amb_majority_correct = 0
        for r in ambiguous:
            cands = r.get("candidates", {})
            ac = cands.get("answer_counts", {})
            if ac:
                majority_ans = max(ac, key=ac.get)
                if official_verify(r["gt_answer"], majority_ans):
                    amb_majority_correct += 1

        # Oracle accuracy for deduce
        verifier_failed = [r for r in results if r["status"] == "solved" and not r["is_correct"] and r["is_scorable"]]
        unsolved = [r for r in results if r["status"] == "unsolved" and r["is_scorable"]]

        # UNSOLVED: what ops are GT?
        unsolved_op_dist = Counter()
        unsolved_missing_ops = []
        known_ops = set(OP_NAMES)
        for r in unsolved:
            gt_info = r.get("gt_operator_info")
            if gt_info:
                for op in gt_info["ops"].values():
                    unsolved_op_dist[op] += 1
            else:
                unsolved_missing_ops.append(r["id"])

        # verifier_failed: issue breakdown
        vf_issues = Counter()
        for r in verifier_failed:
            for issue in r.get("verifier_failed_issues", ["unknown"]):
                # Categorize
                if issue.startswith("extraction_mismatch"):
                    vf_issues["extraction_mismatch"] += 1
                elif issue.startswith("wrong_answer"):
                    vf_issues["wrong_answer"] += 1
                else:
                    vf_issues[issue] += 1

        # Oracle accuracy: correct + ambiguous where GT in candidates + solved_wrong where GT findable
        oracle_correct = n_correct + len(amb_gt_in_cands)
        oracle_accuracy = round(oracle_correct / n_scorable * 100, 2) if n_scorable else 0

        # Majority vote accuracy for guess
        # For guess: among ambiguous, how many does majority vote get right?
        guess_majority_acc = 0
        if category == "cryptarithm_guess":
            # All are ambiguous or unsolved
            all_amb = [r for r in results if r["status"] == "ambiguous"]
            majority_correct_count = 0
            gt_in_any = 0
            for r in all_amb:
                cands = r.get("candidates", {})
                if cands.get("gt_in_candidates"):
                    gt_in_any += 1
                ac = cands.get("answer_counts", {})
                if ac:
                    majority_ans = max(ac, key=ac.get)
                    if official_verify(r["gt_answer"], majority_ans):
                        majority_correct_count += 1

        # Representative problem IDs per bucket
        def sample_ids(lst, n=3):
            return [r["id"] for r in lst[:n]]

        cat_result = {
            "category": category,
            "total": total,
            "scorable": n_scorable,
            "correct": n_correct,
            "blind_accuracy_pct": round(n_correct / n_scorable * 100, 2) if n_scorable else 0,
            "status_counts": dict(status_counts),
            "elapsed_s": round(elapsed, 2),

            "ambiguous_analysis": {
                "count": len(ambiguous),
                "gt_in_candidates": len(amb_gt_in_cands),
                "gt_in_candidates_pct": round(len(amb_gt_in_cands) / len(ambiguous) * 100, 2) if ambiguous else 0,
                "answer_level_unique": len(amb_answer_level_unique),
                "majority_vote_correct": amb_majority_correct,
                "majority_vote_acc_pct": round(amb_majority_correct / len(ambiguous) * 100, 2) if ambiguous else 0,
                "oracle_reachable_additional": len(amb_gt_in_cands),
                "representative_ids": sample_ids(ambiguous),
                "representative_gt_in_cands_ids": sample_ids(amb_gt_in_cands),
                "representative_not_in_cands_ids": sample_ids([r for r in ambiguous if not r.get("candidates", {}).get("gt_in_candidates")]),
            },

            "unsolved_analysis": {
                "count": len(unsolved),
                "gt_op_distribution": dict(unsolved_op_dist),
                "could_not_find_gt_op": len(unsolved_missing_ops),
                "missing_op_ids": unsolved_missing_ops[:5],
                "representative_ids": sample_ids(unsolved),
            },

            "verifier_failed_analysis": {
                "count": len(verifier_failed),
                "issue_breakdown": dict(vf_issues),
                "representative_ids": sample_ids(verifier_failed),
                "examples": [
                    {
                        "id": r["id"],
                        "gt": r["gt_answer"],
                        "solver": r["solver_answer"],
                        "submission": r["submission"],
                        "issues": r.get("verifier_failed_issues", [])
                    }
                    for r in verifier_failed[:5]
                ],
            },

            "oracle_accuracy": {
                "correct": n_correct,
                "ambiguous_gt_in_candidates": len(amb_gt_in_cands),
                "oracle_total": oracle_correct,
                "oracle_accuracy_pct": oracle_accuracy,
                "comment": "Oracle = correct + ambiguous where GT is among candidates (perfect tie-breaker)",
            },
        }

        if category == "cryptarithm_guess":
            all_amb_guess = [r for r in results if r["status"] == "ambiguous"]
            gt_in_any_count = sum(1 for r in all_amb_guess if r.get("candidates", {}).get("gt_in_candidates"))
            majority_correct_count = 0
            for r in all_amb_guess:
                ac = r.get("candidates", {}).get("answer_counts", {})
                if ac:
                    ma = max(ac, key=ac.get)
                    if official_verify(r["gt_answer"], ma):
                        majority_correct_count += 1
            cat_result["guess_analysis"] = {
                "total_ambiguous": len(all_amb_guess),
                "gt_in_candidates": gt_in_any_count,
                "gt_in_candidates_pct": round(gt_in_any_count / len(all_amb_guess) * 100, 2) if all_amb_guess else 0,
                "majority_vote_correct": majority_correct_count,
                "majority_vote_acc_pct": round(majority_correct_count / n_scorable * 100, 2) if n_scorable else 0,
                "achievable_acc_with_oracle_pct": round(gt_in_any_count / n_scorable * 100, 2) if n_scorable else 0,
            }

        all_results[category] = cat_result

    # Recommendations
    all_results["recommendations"] = generate_recommendations(all_results)

    out_path.write_text(json.dumps(all_results, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {out_path}")
    print_summary(all_results)
    return 0


def generate_recommendations(results: dict) -> list[dict]:
    recs = []

    deduce = results.get("cryptarithm_deduce", {})
    amb = deduce.get("ambiguous_analysis", {})
    gt_in_cands = amb.get("gt_in_candidates", 0)
    total_amb = amb.get("count", 0)
    pct_unique = amb.get("answer_level_unique", 0)

    if gt_in_cands > 0:
        recs.append({
            "rank": 1,
            "name": "oracle_tie_break_for_ambiguous_deduce",
            "description": (
                f"{gt_in_cands}/{total_amb} ambiguous problems have GT in candidate set. "
                "A tie-break that selects the correct candidate would recover these. "
                "Strategy: prefer operators in order: mul family > add family > sub > concat > exotic."
            ),
            "expected_gain_deduce_scorable_pct": amb.get("oracle_reachable_additional", 0),
        })

    mv_correct = amb.get("majority_vote_correct", 0)
    if mv_correct > 0:
        recs.append({
            "rank": 2,
            "name": "majority_answer_vote_for_ambiguous",
            "description": (
                f"Majority answer vote among all candidate solutions gets {mv_correct} "
                f"/{total_amb} ambiguous problems right ({amb.get('majority_vote_acc_pct', 0)}%). "
                "Already partially implemented as consensus, but need to lower threshold or "
                "weight by operator family prior."
            ),
        })

    unsolved = deduce.get("unsolved_analysis", {})
    gt_ops = unsolved.get("gt_op_distribution", {})
    missing_ops = [op for op in gt_ops if op not in [
        "mul", "add", "sub", "rsub", "mul+1", "mul-1", "add+1", "add-1",
        "abs_sub", "neg_abs", "gcd", "lcm", "maxmod", "amodb", "bmoda",
        "concat", "rconcat", "concat_nopad", "rconcat_nopad", "tag_absdiff"
    ]]
    if missing_ops:
        recs.append({
            "rank": 3,
            "name": "missing_operators_in_hypothesis_space",
            "description": f"Unsolved GT operators not in hypothesis space: {missing_ops}. Add these operators.",
            "operators": missing_ops,
        })
    elif gt_ops:
        recs.append({
            "rank": 3,
            "name": "unsolved_operator_timeout_or_search_limit",
            "description": (
                f"Unsolved GT operators found: {gt_ops}. All are in hypothesis space. "
                "Failures likely due to search limits (MAX_PER_BRANCH=50) or timeout (5s). "
                "Consider increasing limits or using targeted search."
            ),
            "gt_op_distribution": gt_ops,
        })

    guess = results.get("cryptarithm_guess", {})
    guess_analysis = guess.get("guess_analysis", {})
    gt_in_cands_guess = guess_analysis.get("gt_in_candidates", 0)
    total_amb_guess = guess_analysis.get("total_ambiguous", 0)
    mv_guess = guess_analysis.get("majority_vote_correct", 0)
    n_scorable_guess = guess.get("scorable", 1)

    recs.append({
        "rank": 4,
        "name": "guess_category_tie_break",
        "description": (
            f"cryptarithm_guess: {gt_in_cands_guess}/{total_amb_guess} ambiguous have GT in candidates "
            f"(oracle acc={guess_analysis.get('achievable_acc_with_oracle_pct', 0)}%). "
            f"Majority vote gets {mv_guess}/{n_scorable_guess}={guess_analysis.get('majority_vote_acc_pct', 0)}%. "
            "For guess: since operator is unknown, enumerate all op families and pick the most common answer. "
            "Additionally, operator family prior (mul dominant) would help select from ties."
        ),
    })

    return recs


def print_summary(results: dict):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for cat in ["cryptarithm_deduce", "cryptarithm_guess"]:
        r = results.get(cat, {})
        print(f"\n{cat}:")
        print(f"  Total: {r.get('total')}, Scorable: {r.get('scorable')}")
        print(f"  Blind accuracy: {r.get('blind_accuracy_pct')}%")
        print(f"  Status: {r.get('status_counts')}")

        amb = r.get("ambiguous_analysis", {})
        print(f"  AMBIGUOUS ({amb.get('count')}): GT in candidates: {amb.get('gt_in_candidates')} ({amb.get('gt_in_candidates_pct')}%)")
        print(f"    Answer-level unique: {amb.get('answer_level_unique')}")
        print(f"    Majority vote correct: {amb.get('majority_vote_correct')} ({amb.get('majority_vote_acc_pct')}%)")

        uns = r.get("unsolved_analysis", {})
        print(f"  UNSOLVED ({uns.get('count')}): GT op dist: {uns.get('gt_op_distribution')}")

        vf = r.get("verifier_failed_analysis", {})
        print(f"  VERIFIER_FAILED ({vf.get('count')}): {vf.get('issue_breakdown')}")

        oracle = r.get("oracle_accuracy", {})
        print(f"  ORACLE accuracy: {oracle.get('oracle_accuracy_pct')}% (gain: +{oracle.get('ambiguous_gt_in_candidates')} from ambiguous)")

        if cat == "cryptarithm_guess":
            ga = r.get("guess_analysis", {})
            print(f"  GUESS oracle: {ga.get('achievable_acc_with_oracle_pct')}%, majority vote: {ga.get('majority_vote_acc_pct')}%")

    recs = results.get("recommendations", [])
    print(f"\nRecommendations ({len(recs)}):")
    for rec in recs:
        print(f"  [{rec['rank']}] {rec['name']}: {rec['description'][:120]}...")


if __name__ == "__main__":
    sys.exit(main())
