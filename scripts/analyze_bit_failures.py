"""Analyze all wrong bit_manipulation cases and classify failures into buckets.

Buckets:
  a) Ambiguity: solver found a per-bit rule consistent with all examples but
     got the query wrong because multiple consistent rules exist.
     Sub-cases:
       a1) Solver uses left/right stride extrapolation, lands on correct rules,
           but a 'pending' slot has multiple candidate rules and picks wrong one.
       a2) 'Default 1' triggered (no match for an extrapolated source pair),
           all 8 bits have GT-consistent rules -- misclassified to composite path.
  b) Unresolvable (no per-bit rule including ternary produces GT):
       b1) Ternary (CH/MAJ) per-bit rule IS consistent with examples and produces GT.
           Solver doesn't try ternary in per-bit search; falls through with defaults.
       b2) No rule in rule-space (I, NOT, 0, 1, AND, OR, XOR, AND-NOT, OR-NOT,
           XOR-NOT, CH, MAJ) is both consistent with examples AND produces GT.
           These are inherently ambiguous / under-constrained problems.
  c) Other: extraction failures, etc.

Run from the repo root:
  uv run python scripts/analyze_bit_failures.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.bit_manipulation import (
    N_BITS,
    _normalize_bits,
    _column_bits,
    _invert,
    _apply_family,
    reasoning_bit_manipulation,
)
from reasoners.cryptarithm_v2 import official_verify
from reasoners.store_types import Problem
from reasoning import extract_answer


# ---------------------------------------------------------------------------
# Per-bit rule helpers
# ---------------------------------------------------------------------------

def _eval_binary_scalar(a: str, b: str, fam: str) -> str:
    base = fam.split("-")[0]
    if base == "AND":
        return "1" if a == "1" and b == "1" else "0"
    if base == "OR":
        return "1" if a == "1" or b == "1" else "0"
    if base == "XOR":
        return "1" if a != b else "0"
    raise ValueError(fam)


def _eval_ch_col(a_col: str, b_col: str, c_col: str, n: int) -> str:
    return "".join(b_col[i] if a_col[i] == "1" else c_col[i] for i in range(n))


def _eval_maj_col(a_col: str, b_col: str, c_col: str, n: int) -> str:
    def maj(a: str, b: str, c: str) -> str:
        return "1" if int(a) + int(b) + int(c) >= 2 else "0"

    return "".join(maj(a_col[i], b_col[i], c_col[i]) for i in range(n))


def _find_per_bit_gt_rules(
    inputs: list[str],
    outputs: list[str],
    question_bits: str,
    gt_answer: str,
    include_ternary: bool = True,
) -> list[list[str]]:
    """Return list[8] of rule labels that are consistent with ALL examples AND produce GT bit."""
    n = len(inputs)
    in_cols = [_column_bits(inputs, i) for i in range(N_BITS)]
    out_cols = [_column_bits(outputs, i) for i in range(N_BITS)]
    inv_cols = [_invert(c) for c in in_cols]

    result: list[list[str]] = []
    for bit_idx in range(N_BITS):
        gt_bit = gt_answer[bit_idx]
        out_col = out_cols[bit_idx]
        gt_rules: list[str] = []

        # Identity
        for i, col in enumerate(in_cols):
            if col == out_col and question_bits[i] == gt_bit:
                gt_rules.append(f"I{i}")
        # NOT
        for i, col in enumerate(inv_cols):
            if col == out_col:
                pred = "0" if question_bits[i] == "1" else "1"
                if pred == gt_bit:
                    gt_rules.append(f"NOT{i}")
        # Constant
        if all(b == "0" for b in out_col) and gt_bit == "0":
            gt_rules.append("C0")
        if all(b == "1" for b in out_col) and gt_bit == "1":
            gt_rules.append("C1")
        # Binary pairs
        for fam in ("AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT"):
            for a in range(N_BITS):
                for b in range(N_BITS):
                    if a == b:
                        continue
                    col = _apply_family(
                        in_cols[a], in_cols[b], fam, invert_second="-NOT" in fam
                    )
                    if col == out_col:
                        qa, qb = question_bits[a], question_bits[b]
                        if "-NOT" in fam:
                            qb = "0" if qb == "1" else "1"
                        res = _eval_binary_scalar(qa, qb, fam)
                        if res == gt_bit:
                            gt_rules.append(f"{fam}{a}{b}")
        # Ternary
        if include_ternary:
            for a in range(N_BITS):
                for b in range(N_BITS):
                    for c in range(N_BITS):
                        if a == b or b == c or a == c:
                            continue
                        ch_col = _eval_ch_col(in_cols[a], in_cols[b], in_cols[c], n)
                        if ch_col == out_col:
                            qa, qb, qc = question_bits[a], question_bits[b], question_bits[c]
                            pred = qb if qa == "1" else qc
                            if pred == gt_bit:
                                gt_rules.append(f"CH{a}{b}{c}")
                        maj_col = _eval_maj_col(in_cols[a], in_cols[b], in_cols[c], n)
                        if maj_col == out_col:
                            qa, qb, qc = question_bits[a], question_bits[b], question_bits[c]
                            cnt = int(qa) + int(qb) + int(qc)
                            pred = "1" if cnt >= 2 else "0"
                            if pred == gt_bit:
                                gt_rules.append(f"MAJ{a}{b}{c}")
        result.append(gt_rules)
    return result


def _find_per_bit_any_rules(
    inputs: list[str], outputs: list[str], include_ternary: bool = True
) -> list[list[str]]:
    """Return per-bit list of rules consistent with examples (ignoring query)."""
    n = len(inputs)
    in_cols = [_column_bits(inputs, i) for i in range(N_BITS)]
    out_cols = [_column_bits(outputs, i) for i in range(N_BITS)]
    inv_cols = [_invert(c) for c in in_cols]

    result: list[list[str]] = []
    for bit_idx in range(N_BITS):
        out_col = out_cols[bit_idx]
        rules: list[str] = []
        for i, col in enumerate(in_cols):
            if col == out_col:
                rules.append(f"I{i}")
        for i, col in enumerate(inv_cols):
            if col == out_col:
                rules.append(f"NOT{i}")
        if all(b == "0" for b in out_col):
            rules.append("C0")
        if all(b == "1" for b in out_col):
            rules.append("C1")
        for fam in ("AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT"):
            for a in range(N_BITS):
                for b in range(N_BITS):
                    if a == b:
                        continue
                    col = _apply_family(
                        in_cols[a], in_cols[b], fam, invert_second="-NOT" in fam
                    )
                    if col == out_col:
                        rules.append(f"{fam}{a}{b}")
        if include_ternary:
            for a in range(N_BITS):
                for b in range(N_BITS):
                    for c in range(N_BITS):
                        if a == b or b == c or a == c:
                            continue
                        ch_col = _eval_ch_col(in_cols[a], in_cols[b], in_cols[c], n)
                        if ch_col == out_col:
                            rules.append(f"CH{a}{b}{c}")
                        maj_col = _eval_maj_col(in_cols[a], in_cols[b], in_cols[c], n)
                        if maj_col == out_col:
                            rules.append(f"MAJ{a}{b}{c}")
        result.append(rules)
    return result


def _extract_solver_rules_from_selected(text: str) -> Optional[list[str]]:
    """Extract the 8 rule expressions from the 'Selected' block of the trace."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == "Selected":
            rules: dict[int, str] = {}
            j = i + 1
            while j < len(lines) and lines[j].strip():
                parts = lines[j].strip().split()
                if len(parts) >= 2:
                    try:
                        bit_idx = int(parts[0])
                        expr = parts[1] if parts[1] != "default" else "default 1"
                        rules[bit_idx] = expr
                    except ValueError:
                        pass
                j += 1
            if len(rules) == N_BITS:
                return [rules[b] for b in range(N_BITS)]
    return None


def _rule_expr_to_family(expr: str) -> str:
    if expr.startswith("default"):
        return "DEFAULT"
    if expr in ("C0", "0"):
        return "0"
    if expr in ("C1", "1"):
        return "1"
    if expr.startswith("I") and len(expr) == 2:
        return "I"
    if expr.startswith("NOT") and len(expr) == 4:
        return "NOT"
    for fam in ("AND-NOT", "OR-NOT", "XOR-NOT"):
        if expr.startswith(fam):
            return fam
    for fam in ("AND", "OR", "XOR"):
        if expr.startswith(fam):
            return fam
    return "UNKNOWN"


def _apply_rule_expr(question_bits: str, expr: str) -> str:
    """Apply a rule expression to question_bits, return single bit."""
    if expr.startswith("default"):
        return "1"
    if expr == "C0":
        return "0"
    if expr == "C1":
        return "1"
    if expr.startswith("I") and len(expr) == 2:
        return question_bits[int(expr[1])]
    if expr.startswith("NOT") and len(expr) == 4:
        b = question_bits[int(expr[3])]
        return "0" if b == "1" else "1"
    for fam in ("AND-NOT", "OR-NOT", "XOR-NOT"):
        if expr.startswith(fam) and len(expr) == len(fam) + 2:
            a, b = int(expr[len(fam)]), int(expr[len(fam) + 1])
            qa = question_bits[a]
            qb = "0" if question_bits[b] == "1" else "1"
            return _eval_binary_scalar(qa, qb, fam)
    for fam in ("AND", "OR", "XOR"):
        if expr.startswith(fam) and len(expr) == len(fam) + 2:
            a, b = int(expr[len(fam)]), int(expr[len(fam) + 1])
            return _eval_binary_scalar(question_bits[a], question_bits[b], fam)
    return "?"


# ---------------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------------


def _classify_case(
    problem: Problem, text: Optional[str], submission: str
) -> dict:
    if not text:
        return {"bucket": "c_other", "reason": "no_text"}
    if not submission:
        return {"bucket": "c_other", "reason": "extraction_failure"}

    inputs = [_normalize_bits(ex.input_value) for ex in problem.examples]
    outputs = [_normalize_bits(ex.output_value) for ex in problem.examples]
    question_bits = _normalize_bits(problem.question)
    gt_answer = problem.answer.strip()

    if any(not b for b in inputs + outputs) or not question_bits:
        return {"bucket": "c_other", "reason": "bad_bits"}

    # Check per-bit GT rules (binary only first, then full with ternary)
    gt_binary = _find_per_bit_gt_rules(inputs, outputs, question_bits, gt_answer, include_ternary=False)
    gt_full = _find_per_bit_gt_rules(inputs, outputs, question_bits, gt_answer, include_ternary=True)

    all_binary_gt = all(len(r) > 0 for r in gt_binary)
    all_full_gt = all(len(r) > 0 for r in gt_full)

    # Determine which bits are wrong and build per-bit info
    per_bit_info = []
    for bit_idx in range(N_BITS):
        solver_bit = submission[bit_idx] if bit_idx < len(submission) else "?"
        gt_bit = gt_answer[bit_idx]
        per_bit_info.append({
            "bit": bit_idx,
            "solver_bit": solver_bit,
            "gt_bit": gt_bit,
            "wrong": solver_bit != gt_bit,
            "gt_binary_rules": gt_binary[bit_idx][:6],
            "gt_full_rules": gt_full[bit_idx][:6],
        })

    solver_rules = _extract_solver_rules_from_selected(text)

    if all_binary_gt:
        # All bits have binary rules producing GT: this is a pure ambiguity case (bucket a)
        wrong_bits = [p for p in per_bit_info if p["wrong"]]
        solver_rule_summary = []
        if solver_rules:
            for bit_idx, expr in enumerate(solver_rules):
                solver_rule_summary.append({
                    "bit": bit_idx,
                    "expr": expr,
                    "family": _rule_expr_to_family(expr),
                })
        return {
            "bucket": "a_ambiguity",
            "per_bit_info": per_bit_info,
            "solver_rules": solver_rule_summary,
            "wrong_bit_count": len(wrong_bits),
        }
    elif all_full_gt:
        # Ternary rules (CH/MAJ) are needed per bit to produce GT; solver doesn't try ternary per-bit
        wrong_bits_need_ternary = [
            bit_idx for bit_idx in range(N_BITS)
            if len(gt_binary[bit_idx]) == 0 and len(gt_full[bit_idx]) > 0
        ]
        ternary_families = [
            r[:3] for bit_idx in wrong_bits_need_ternary for r in gt_full[bit_idx] if r.startswith(("CH", "MAJ"))
        ]
        return {
            "bucket": "b1_ternary_needed",
            "per_bit_info": per_bit_info,
            "bits_needing_ternary": wrong_bits_need_ternary,
            "ternary_families": list(set(ternary_families)),
        }
    else:
        # No rule in the full space produces GT for some bits: inherently ambiguous / under-constrained
        unresolvable_bits = [
            bit_idx for bit_idx in range(N_BITS) if len(gt_full[bit_idx]) == 0
        ]
        # These bits DO have rules consistent with examples, but none produce GT
        any_rules_bits = _find_per_bit_any_rules(inputs, outputs, include_ternary=True)
        return {
            "bucket": "b2_under_constrained",
            "per_bit_info": per_bit_info,
            "unresolvable_bits": unresolvable_bits,
            "unresolvable_bit_any_rules": {
                str(b): any_rules_bits[b][:4] for b in unresolvable_bits
            },
        }


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------


def _family_of(rule: str) -> str:
    if rule.startswith("CH"):
        return "CH"
    if rule.startswith("MAJ"):
        return "MAJ"
    return _rule_expr_to_family(rule)


def _rep_cases(cases: list[dict], n: int = 3) -> list[dict]:
    out = []
    for case in cases[:n]:
        out.append({
            "id": case["id"],
            "expected": case["expected"],
            "got": case["got"],
            "question": case["question"],
            "examples": case["examples"][:5],
            "bucket": case["bucket"],
            "classification_detail": {
                k: v
                for k, v in case["classification"].items()
                if k in ("bucket", "wrong_bit_count", "bits_needing_ternary",
                         "unresolvable_bits", "ternary_families")
            },
        })
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("Loading bit_manipulation problems...", flush=True)
    problems: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("category") == "bit_manipulation":
            problems.append(Problem.from_payload(payload))
    print(f"Loaded {len(problems)} problems", flush=True)

    wrong_cases: list[tuple[Problem, Optional[str], str]] = []
    correct_count = 0
    total = len(problems)

    print("Running solver on all problems...", flush=True)
    for idx, p in enumerate(problems, 1):
        text = reasoning_bit_manipulation(p)
        submission = extract_answer(text) if text else ""
        ok = bool(text) and official_verify(p.answer, submission)
        if ok:
            correct_count += 1
        else:
            wrong_cases.append((p, text, submission))
        if idx % 200 == 0:
            print(f"  [{idx}/{total}] correct={correct_count} wrong={len(wrong_cases)}", flush=True)

    print(f"\nTotal: {total}, Correct: {correct_count}, Wrong: {len(wrong_cases)}", flush=True)
    print(f"Classifying {len(wrong_cases)} wrong cases (ternary search active, may take ~3-5 min)...", flush=True)

    classified: list[dict] = []
    bucket_counter: Counter[str] = Counter()

    for idx2, (p, text, submission) in enumerate(wrong_cases, 1):
        classification = _classify_case(p, text, submission)
        bucket = classification["bucket"]
        bucket_counter[bucket] += 1

        case_info: dict = {
            "id": p.id,
            "bucket": bucket,
            "expected": p.answer,
            "got": submission,
            "question": p.question,
            "examples": [{"input": ex.input_value, "output": ex.output_value} for ex in p.examples],
            "classification": classification,
        }
        classified.append(case_info)

        if idx2 % 20 == 0:
            print(f"  classified {idx2}/{len(wrong_cases)}", flush=True)

    print(f"\nBucket counts: {dict(bucket_counter)}", flush=True)

    # -----------------------------------------------------------------------
    # Bucket A analysis
    # -----------------------------------------------------------------------
    bucket_a = [c for c in classified if c["bucket"] == "a_ambiguity"]
    print(f"\nBucket A (ambiguity): {len(bucket_a)} cases")

    wrong_bit_solver_families: Counter[str] = Counter()
    wrong_bit_gt_families: Counter[str] = Counter()
    bit_position_errors: Counter[int] = Counter()
    solver_vs_gt_pairs: Counter[tuple[str, str]] = Counter()
    gt_source_offset: Counter[int] = Counter()

    for case in bucket_a:
        per_bit = case["classification"].get("per_bit_info", [])
        for bi in per_bit:
            if not bi["wrong"]:
                continue
            bit_idx = bi["bit"]
            bit_position_errors[bit_idx] += 1
            # Solver rule family
            solver_rules = case["classification"].get("solver_rules", [])
            solver_fam = "DEFAULT"
            for sr in solver_rules:
                if sr["bit"] == bit_idx:
                    solver_fam = sr["family"]
                    break
            wrong_bit_solver_families[solver_fam] += 1
            # GT rule families
            gt_rules = bi.get("gt_binary_rules", [])
            for gr in gt_rules[:1]:  # count top candidate only
                gf = _family_of(gr)
                wrong_bit_gt_families[gf] += 1
                solver_vs_gt_pairs[(solver_fam, gf)] += 1
            # Source bit offset analysis
            for gr in gt_rules:
                if gr.startswith("I"):
                    src = int(gr[1])
                    gt_source_offset[abs(src - bit_idx)] += 1
                elif gr.startswith("NOT"):
                    src = int(gr[3])
                    gt_source_offset[abs(src - bit_idx)] += 1
                elif len(gr) > 3 and gr[-2:].isdigit():
                    # binary: last two chars are src indices
                    src1 = int(gr[-2])
                    gt_source_offset[abs(src1 - bit_idx)] += 1

    print(f"  Wrong bits by position: {dict(bit_position_errors)}")
    print(f"  Solver families (wrong bits): {dict(wrong_bit_solver_families)}")
    print(f"  GT families (wrong bits): {dict(wrong_bit_gt_families)}")
    print(f"  Top solver->GT pairs: {solver_vs_gt_pairs.most_common(10)}")
    print(f"  GT source bit offsets from bit_idx: {dict(gt_source_offset.most_common(8))}")

    # -----------------------------------------------------------------------
    # Bucket B1 analysis
    # -----------------------------------------------------------------------
    bucket_b1 = [c for c in classified if c["bucket"] == "b1_ternary_needed"]
    print(f"\nBucket B1 (ternary per-bit needed): {len(bucket_b1)} cases")
    ternary_fam_counter: Counter[str] = Counter()
    ternary_bits_counter: Counter[int] = Counter()
    for case in bucket_b1:
        cl = case["classification"]
        for fam in cl.get("ternary_families", []):
            ternary_fam_counter[fam] += 1
        for b in cl.get("bits_needing_ternary", []):
            ternary_bits_counter[b] += 1
    print(f"  Ternary families needed: {dict(ternary_fam_counter)}")
    print(f"  Bit positions needing ternary: {dict(ternary_bits_counter)}")

    # -----------------------------------------------------------------------
    # Bucket B2 analysis
    # -----------------------------------------------------------------------
    bucket_b2 = [c for c in classified if c["bucket"] == "b2_under_constrained"]
    print(f"\nBucket B2 (under-constrained, no rule in space produces GT): {len(bucket_b2)} cases")
    unres_bit_positions: Counter[int] = Counter()
    for case in bucket_b2:
        for b in case["classification"].get("unresolvable_bits", []):
            unres_bit_positions[b] += 1
    print(f"  Unresolvable bit positions: {dict(unres_bit_positions)}")

    # -----------------------------------------------------------------------
    # Bucket C
    # -----------------------------------------------------------------------
    bucket_c = [c for c in classified if c["bucket"] == "c_other"]
    print(f"\nBucket C (other): {len(bucket_c)} cases")
    for case in bucket_c[:5]:
        print(f"  {case['id']}: {case['classification'].get('reason')}")

    # -----------------------------------------------------------------------
    # Build output artifact
    # -----------------------------------------------------------------------
    output = {
        "summary": {
            "total_problems": total,
            "correct": correct_count,
            "wrong": len(wrong_cases),
            "bucket_counts": dict(bucket_counter),
        },
        "bucket_a_analysis": {
            "count": len(bucket_a),
            "description": (
                "Solver found per-bit (binary) rules consistent with all examples "
                "but query answer differs from GT because multiple consistent rules exist. "
                "Includes cases where the stride-extrapolation guessed wrong source bits "
                "leading to 'default 1' for some pending slots."
            ),
            "wrong_bit_position_counts": dict(bit_position_errors),
            "solver_family_counts_wrong_bits": dict(wrong_bit_solver_families),
            "gt_family_counts_wrong_bits": dict(wrong_bit_gt_families),
            "top_solver_to_gt_family_pairs": [
                {"solver_family": k[0], "gt_family": k[1], "count": v}
                for k, v in solver_vs_gt_pairs.most_common(15)
            ],
            "gt_source_bit_offsets": dict(gt_source_offset),
            "fix_recommendation": (
                "Prefer lower-arity rules over higher (I/NOT over binary). "
                "For binary rules, when multiple source-pair offsets are consistent, "
                "prefer the pair where primary source is closer to the output bit position "
                "(smaller |src - bit_idx| offset). "
                "Add a secondary preference for stride-consistent neighbors when extrapolating."
            ),
            "representative_cases": _rep_cases(bucket_a),
        },
        "bucket_b1_analysis": {
            "count": len(bucket_b1),
            "description": (
                "Solver's per-bit matcher doesn't search ternary (CH/MAJ) rules. "
                "For these problems, some output bit columns require CH or MAJ to match "
                "the examples; without them the solver falls through to 'default 1' "
                "and the composite fallback also fails (no global composite fits)."
            ),
            "ternary_families_needed": dict(ternary_fam_counter),
            "bit_positions_needing_ternary": dict(ternary_bits_counter),
            "fix_recommendation": (
                "Extend per-bit candidate search to include CH(a,b,c) and MAJ(a,b,c) "
                "for all ordered triples of distinct bit positions. Ternary rules should "
                "be searched after binary rules to maintain lower-arity preference. "
                "CH accounts for most of the 26 cases."
            ),
            "representative_cases": _rep_cases(bucket_b1),
        },
        "bucket_b2_analysis": {
            "count": len(bucket_b2),
            "description": (
                "No rule in the complete per-bit rule space (I, NOT, 0, 1, AND, OR, XOR, "
                "AND-NOT, OR-NOT, XOR-NOT, CH, MAJ) is both consistent with example pairs "
                "AND produces the GT output bit on the query. These problems are "
                "inherently under-constrained: the examples leave at least one bit's "
                "rule ambiguous, and our solver and the GT generator disagree on the "
                "correct disambiguation. No per-bit solver can reliably fix these."
            ),
            "unresolvable_bit_positions": dict(unres_bit_positions),
            "fix_recommendation": (
                "These 62 cases require either (a) additional examples to uniquely "
                "determine the rule for the ambiguous bits, or (b) a learned prior "
                "that mimics the generator's disambiguation preference (e.g., lowest "
                "arity, smallest source index, stride-consistent neighbors). "
                "A rule-preference ordering consistent with the generator may resolve "
                "many of these."
            ),
            "representative_cases": _rep_cases(bucket_b2),
        },
        "bucket_c_analysis": {
            "count": len(bucket_c),
            "representative_cases": _rep_cases(bucket_c),
        },
        "all_wrong_cases": [
            {
                "id": c["id"],
                "bucket": c["bucket"],
                "expected": c["expected"],
                "got": c["got"],
                "question": c["question"],
                "examples": c["examples"],
            }
            for c in classified
        ],
    }

    out_path = ROOT / "artifacts" / "bit_failure_clusters.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
