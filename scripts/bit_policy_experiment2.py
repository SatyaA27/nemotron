"""Bit-manipulation policy experiment 2 — expanded 44-operand-variant rule space.

Extends experiment 1 by using 44 operand variants:
  v[0..21]  = T(x) for each of the 22 transforms (identity, SHL(1-7), SHR(1-7), ROL(1-7))
  v[22..43] = NOT(T(x)) for each corresponding plain transform

This adds NAND/NOR/XNOR coverage that the original composite families lacked.

Tiers (canonical order defines "first" and complexity rank):
  T0: constants (0x00, 0xFF)
  T1: single operand from the 44 variants
  T2: pairs AND/OR/XOR over unordered pairs of the 44 variants
      (canonical order: for vi<=vj: AND, OR, XOR)
  T3: CH then MAJ over triples of 44 variants
      CH: order-sensitive in first arg; enumerate (vi, vj, vk) with vk>=vj
          vi in 0..43, vj in 0..43, vk in vj..43  [vi is selector]
      MAJ: symmetric; enumerate vi<=vj<=vk
      canonical order: all CH before all MAJ, each in (vi,vj,vk) lex order
  T4: 6 mixed parenthesized triple forms from the old investigator:
        (a XOR b) AND c
        (a AND b) XOR c
        (a OR  b) XOR c
        (a XOR b) OR  c
        (a AND b) OR  c
        (a OR  b) AND c
      where (a,b) unordered (vi<vj), c distinct from both (all 44 variants)
      canonical order: vi, vj, vk, then 6 forms in the order above

Bit-parallel packing: all N example input bytes are packed into one big integer
(N*8 bits) per operand variant, and outputs likewise. Consistency check is a
single integer comparison.

Policies evaluated (vs P0 baseline from prior experiment):
  Q1: expanded-first-canonical, P0 fallback
  Q2: expanded-minimal-complexity (tier, then canonical_idx, then sum of operand ids),
      P0 fallback
  Q3: expanded-first, but fall back to P0 whenever ANY consistent rules disagree on
      the query AND P0's answer is among the predicted set.

Usage:
  uv run python scripts/bit_policy_experiment2.py
  uv run python scripts/bit_policy_experiment2.py --limit 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.bit_manipulation import (
    reasoning_bit_manipulation,
    _apply_transform,
    _bits_str_to_int,
    _int_to_bits_str,
)
from reasoners.store_types import Problem
from reasoning import extract_answer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_TRANSFORMS = 22   # 0=identity, 1-7=SHL, 8-14=SHR, 15-21=ROL
N_VARIANTS = 44     # 0..21 plain, 22..43 NOT(plain)


# ---------------------------------------------------------------------------
# Build 44-variant values for a single byte
# ---------------------------------------------------------------------------
def _compute_variants_single(val: int) -> list[int]:
    """Return list of 44 variant values (0..255 each) for a single 8-bit input."""
    plain = [_apply_transform(val, t) for t in range(N_TRANSFORMS)]
    nots = [v ^ 0xFF for v in plain]
    return plain + nots


# ---------------------------------------------------------------------------
# Bit-parallel packing helpers
# ---------------------------------------------------------------------------
def _pack_examples(byte_list: list[int]) -> int:
    """Pack a list of bytes into one big integer (MSB-first)."""
    result = 0
    for b in byte_list:
        result = (result << 8) | (b & 0xFF)
    return result


def _build_packed_variants(inputs_int: list[int]) -> tuple[list[int], int]:
    """
    For each of 44 variants, pack all example input bytes into one big integer.
    Returns (packed_variants[44], mask) where mask has N*8 bits set.
    """
    n = len(inputs_int)
    mask = (1 << (n * 8)) - 1

    plain_packed = []
    for t in range(N_TRANSFORMS):
        transformed = [_apply_transform(inp, t) for inp in inputs_int]
        plain_packed.append(_pack_examples(transformed))

    # NOT variants: XOR with mask (each byte-slot flipped)
    packed = plain_packed + [p ^ mask for p in plain_packed]
    return packed, mask


# ---------------------------------------------------------------------------
# T0-T2 enumeration (bit-parallel, returns rules up to T2)
# Rule format: (tier, canonical_idx, operand_ids_tuple, combiner_label, query_pred_int)
# ---------------------------------------------------------------------------
def _enumerate_t0t2(
    packed_variants: list[int],
    packed_output: int,
    query_variants: list[int],
    mask: int,
) -> list[tuple[int, int, tuple[int, ...], str, int]]:
    """Enumerate T0 (constants), T1 (single operand), T2 (pairs AND/OR/XOR)."""
    rules: list[tuple[int, int, tuple[int, ...], str, int]] = []

    # --- T0: constants ---
    zero_packed = 0           # all examples output 0x00
    ones_packed = mask        # all examples output 0xFF

    if packed_output == zero_packed:
        rules.append((0, 0, (), "CONST0", 0))
    if packed_output == ones_packed:
        rules.append((0, 1, (), "CONST1", 0xFF))

    # --- T1: single operand (44 variants) ---
    for vi in range(N_VARIANTS):
        if packed_variants[vi] == packed_output:
            rules.append((1, vi, (vi,), "I", query_variants[vi]))

    # --- T2: pairs AND/OR/XOR over unordered pairs (vi <= vj) ---
    idx2 = 0
    for vi in range(N_VARIANTS):
        pv1 = packed_variants[vi]
        qv1 = query_variants[vi]
        for vj in range(vi, N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            # AND
            if (pv1 & pv2) == packed_output:
                rules.append((2, idx2, (vi, vj), "AND", qv1 & qv2))
            idx2 += 1
            # OR
            if (pv1 | pv2) == packed_output:
                rules.append((2, idx2, (vi, vj), "OR", qv1 | qv2))
            idx2 += 1
            # XOR
            if (pv1 ^ pv2) == packed_output:
                rules.append((2, idx2, (vi, vj), "XOR", qv1 ^ qv2))
            idx2 += 1

    return rules


# ---------------------------------------------------------------------------
# T3-T4 enumeration (bit-parallel)
# ---------------------------------------------------------------------------
def _enumerate_t3t4(
    packed_variants: list[int],
    packed_output: int,
    query_variants: list[int],
    mask: int,
) -> list[tuple[int, int, tuple[int, ...], str, int]]:
    """
    Enumerate T3 (CH, MAJ triples) and T4 (6 mixed triple forms).
    T3 CH:  (vi selector, vj, vk) with vk >= vj; vi runs over all 44.
    T3 MAJ: symmetric (vi, vj, vk) with vi <= vj <= vk.
    T4:     (vi, vj) unordered inner pair (vi < vj), vk any 44 variants distinct from vi,vj.
            6 forms in canonical order: XOR_AND, AND_XOR, OR_XOR, XOR_OR, AND_OR, OR_AND.
    """
    rules: list[tuple[int, int, tuple[int, ...], str, int]] = []

    # Precompute NOT of each packed variant (within mask = bit-flip each byte slot)
    not_packed = [pv ^ mask for pv in packed_variants]

    # -----------------------------------------------------------------------
    # T3 — CH: all vi, vj in 0..43, vk in vj..43
    # canonical_idx counts (vi, vj, vk) triples in lex order
    # -----------------------------------------------------------------------
    idx3_ch = 0
    for vi in range(N_VARIANTS):
        pv1 = packed_variants[vi]
        np1 = not_packed[vi]    # ~a packed
        qv1 = query_variants[vi]
        qnv1 = qv1 ^ 0xFF
        for vj in range(N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            ab = pv1 & pv2           # a & b (packed)
            nac = np1                # ~a (packed, will AND with c)
            qab = qv1 & qv2
            qnac = qnv1
            for vk in range(vj, N_VARIANTS):
                pv3 = packed_variants[vk]
                qv3 = query_variants[vk]
                # CH(a,b,c) = (a&b) | (~a&c)
                ch_val = ab | (nac & pv3)
                if ch_val == packed_output:
                    qch = qab | (qnac & qv3)
                    rules.append((3, idx3_ch, (vi, vj, vk), "CH", qch))
                idx3_ch += 1

    # T3 — MAJ: vi <= vj <= vk (symmetric)
    idx3_maj = 0
    for vi in range(N_VARIANTS):
        pv1 = packed_variants[vi]
        qv1 = query_variants[vi]
        for vj in range(vi, N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            ab = pv1 & pv2
            qab = qv1 & qv2
            for vk in range(vj, N_VARIANTS):
                pv3 = packed_variants[vk]
                qv3 = query_variants[vk]
                # MAJ(a,b,c) = (a&b)|(a&c)|(b&c)
                maj_val = ab | (pv1 & pv3) | (pv2 & pv3)
                if maj_val == packed_output:
                    qmaj = qab | (qv1 & qv3) | (qv2 & qv3)
                    rules.append((3, idx3_maj, (vi, vj, vk), "MAJ", qmaj))
                idx3_maj += 1

    # -----------------------------------------------------------------------
    # T4 — 6 mixed triple forms; inner pair (vi, vj) unordered (vi < vj),
    # outer operand vk in 0..43, vk != vi, vk != vj
    # -----------------------------------------------------------------------
    # canonical_idx: outer loop (vi, vj, vk), inner 6 forms in fixed order
    T4_FORM_LABELS = ["XOR_AND", "AND_XOR", "OR_XOR", "XOR_OR", "AND_OR", "OR_AND"]
    idx4 = 0
    for vi in range(N_VARIANTS):
        pv1 = packed_variants[vi]
        qv1 = query_variants[vi]
        for vj in range(vi + 1, N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            # Precompute inner ops
            inner_xor_p = pv1 ^ pv2
            inner_and_p = pv1 & pv2
            inner_or_p  = pv1 | pv2
            inner_xor_q = qv1 ^ qv2
            inner_and_q = qv1 & qv2
            inner_or_q  = qv1 | qv2

            for vk in range(N_VARIANTS):
                if vk == vi or vk == vj:
                    continue
                pv3 = packed_variants[vk]
                qv3 = query_variants[vk]

                # (a XOR b) AND c
                if (inner_xor_p & pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "XOR_AND", inner_xor_q & qv3))
                idx4 += 1
                # (a AND b) XOR c
                if (inner_and_p ^ pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "AND_XOR", inner_and_q ^ qv3))
                idx4 += 1
                # (a OR b) XOR c
                if (inner_or_p ^ pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "OR_XOR", inner_or_q ^ qv3))
                idx4 += 1
                # (a XOR b) OR c
                if (inner_xor_p | pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "XOR_OR", inner_xor_q | qv3))
                idx4 += 1
                # (a AND b) OR c
                if (inner_and_p | pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "AND_OR", inner_and_q | qv3))
                idx4 += 1
                # (a OR b) AND c
                if (inner_or_p & pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "OR_AND", inner_or_q & qv3))
                idx4 += 1

    return rules


# ---------------------------------------------------------------------------
# Complexity key for Q2 minimal-complexity policy
# ---------------------------------------------------------------------------
def _rule_complexity(tier: int, canonical_idx: int, operand_ids: tuple[int, ...]) -> tuple:
    """Complexity = (tier, canonical_idx, sum_of_operand_ids)."""
    return (tier, canonical_idx, sum(operand_ids))


# ---------------------------------------------------------------------------
# Load problems
# ---------------------------------------------------------------------------
def _load_bit_problems(limit: Optional[int] = None) -> list[Problem]:
    out: list[Problem] = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        try:
            payload = json.loads(path.read_text().splitlines()[0])
        except (json.JSONDecodeError, IndexError):
            continue
        if payload.get("category") == "bit_manipulation":
            out.append(Problem.from_payload(payload))
    if limit:
        out = out[:limit]
    return out


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def run(limit: Optional[int] = None) -> None:
    print(f"Loading bit_manipulation problems (limit={limit})...")
    problems = _load_bit_problems(limit)
    n = len(problems)
    print(f"  {n} problems loaded.")

    # Predictions
    p0_preds: list[str] = []
    q1_preds: list[str] = []
    q2_preds: list[str] = []
    q3_preds: list[str] = []

    # Per-tier explanation: count how many problems are FIRST explained at each tier
    tier_first_count: Counter[int] = Counter()
    n_explained_none = 0

    # Disagree diagnostics
    n_disagree = 0
    disagree_first_correct = 0
    disagree_majority_correct = 0
    disagree_minimal_correct = 0

    # Per-problem records for artifact
    per_problem: list[dict] = []

    t_start = time.perf_counter()

    # -----------------------------------------------------------------------
    # Pass 1: P0 + T0-T2 for all problems
    # -----------------------------------------------------------------------
    print("Pass 1: P0 + T0-T2 enumeration...")

    # Store per-problem intermediate data for Pass 2
    phase1: list[tuple] = []  # (prob, p0_ans, rules_t0t2, query_int, pv, po, mask, qv)

    for idx, prob in enumerate(problems, 1):
        if idx % 200 == 0 or idx == n:
            elapsed = time.perf_counter() - t_start
            print(f"  [{idx}/{n}] elapsed={elapsed:.1f}s", flush=True)

        # P0: run reasoner
        trace = reasoning_bit_manipulation(prob)
        p0_ans = extract_answer(trace) if trace else ""
        p0_preds.append(p0_ans)

        # Validate examples
        valid_examples = all(
            len(ex.input_value) == 8 and all(c in "01" for c in ex.input_value)
            and len(ex.output_value) == 8 and all(c in "01" for c in ex.output_value)
            for ex in prob.examples
        )

        if not valid_examples:
            phase1.append((prob, p0_ans, [], None, [], 0, 0, []))
            continue

        inputs_int = [_bits_str_to_int(ex.input_value) for ex in prob.examples]
        outputs_int = [_bits_str_to_int(ex.output_value) for ex in prob.examples]

        packed_variants, mask = _build_packed_variants(inputs_int)
        packed_output = _pack_examples(outputs_int)

        query_int = None
        query_variants: list[int] = []
        if len(prob.question) == 8 and all(c in "01" for c in prob.question):
            query_int = _bits_str_to_int(prob.question)
            query_variants = _compute_variants_single(query_int)

        rules_t0t2 = _enumerate_t0t2(packed_variants, packed_output, query_variants, mask)
        phase1.append((prob, p0_ans, rules_t0t2, query_int, packed_variants, packed_output, mask, query_variants))

    t_pass1 = time.perf_counter() - t_start
    print(f"Pass 1 done. elapsed={t_pass1:.1f}s")

    # Identify problems unexplained after T0-T2 (have valid data but no T0-T2 rules)
    unexplained_after_t2 = [
        i for i, (prob, p0_ans, rules_t0t2, query_int, pv, po, mask, qv) in enumerate(phase1)
        if not rules_t0t2 and len(pv) == N_VARIANTS
    ]
    print(f"  {len(unexplained_after_t2)} problems unexplained after T0-T2 -> running T3-T4 on these.")

    # -----------------------------------------------------------------------
    # Pass 2: T3-T4 on unexplained problems only
    # -----------------------------------------------------------------------
    t3t4_rules: dict[int, list] = {}
    t_t3t4_start = time.perf_counter()
    print("Pass 2: T3-T4 on unexplained problems...")
    for count, i in enumerate(unexplained_after_t2, 1):
        if count % 20 == 0 or count == len(unexplained_after_t2):
            elapsed2 = time.perf_counter() - t_t3t4_start
            print(f"  [{count}/{len(unexplained_after_t2)}] elapsed={elapsed2:.1f}s", flush=True)
        _, _, _, query_int, pv, po, mask, qv = phase1[i]
        if pv and query_int is not None:
            t3t4_rules[i] = _enumerate_t3t4(pv, po, qv, mask)
        else:
            t3t4_rules[i] = []

    t_t3t4 = time.perf_counter() - t_t3t4_start
    print(f"Pass 2 done. T3-T4 elapsed={t_t3t4:.1f}s")

    # -----------------------------------------------------------------------
    # Combine rules and compute policies
    # -----------------------------------------------------------------------
    print("Computing policies and diagnostics...")
    for i, (prob, p0_ans, rules_t0t2, query_int, pv, po, mask, qv) in enumerate(phase1):
        all_rules = list(rules_t0t2)
        if i in t3t4_rules:
            all_rules.extend(t3t4_rules[i])

        # First-explaining tier
        if all_rules:
            tier_first_count[all_rules[0][0]] += 1
        else:
            n_explained_none += 1

        # Build prediction strings (rule[4] is the query prediction as int 0..255)
        rule_preds_str = [_int_to_bits_str(r[4]) for r in all_rules]

        # ----------------------------------------------------------------
        # Q1: first consistent rule, P0 fallback
        # ----------------------------------------------------------------
        q1 = rule_preds_str[0] if rule_preds_str else p0_ans
        q1_preds.append(q1)

        # ----------------------------------------------------------------
        # Q2: minimal-complexity rule, P0 fallback
        # ----------------------------------------------------------------
        if not all_rules:
            q2 = p0_ans
        else:
            min_rule = min(all_rules, key=lambda r: _rule_complexity(r[0], r[1], r[2]))
            q2 = _int_to_bits_str(min_rule[4])
        q2_preds.append(q2)

        # ----------------------------------------------------------------
        # Q3: expanded-first, fall back to P0 on disagree if P0 in prediction set
        # ----------------------------------------------------------------
        if not rule_preds_str:
            q3 = p0_ans
        else:
            unique_preds = set(rule_preds_str)
            if len(unique_preds) == 1:
                q3 = rule_preds_str[0]
            else:
                # Disagreement
                if p0_ans and p0_ans in unique_preds:
                    q3 = p0_ans
                else:
                    q3 = rule_preds_str[0]  # fall back to first canonical
        q3_preds.append(q3)

        # ----------------------------------------------------------------
        # Disagree diagnostics
        # ----------------------------------------------------------------
        if len(all_rules) > 1:
            unique_preds_set = set(rule_preds_str)
            if len(unique_preds_set) > 1:
                n_disagree += 1
                first_pred = rule_preds_str[0]
                pred_counts: Counter[str] = Counter(rule_preds_str)
                majority_pred = pred_counts.most_common(1)[0][0]
                min_r = min(all_rules, key=lambda r: _rule_complexity(r[0], r[1], r[2]))
                minimal_pred = _int_to_bits_str(min_r[4])
                gt = prob.answer
                if first_pred == gt:
                    disagree_first_correct += 1
                if majority_pred == gt:
                    disagree_majority_correct += 1
                if minimal_pred == gt:
                    disagree_minimal_correct += 1

        per_problem.append({
            "id": prob.id,
            "p0_correct": p0_ans == prob.answer,
            "q1_correct": q1 == prob.answer,
            "q2_correct": q2 == prob.answer,
            "q3_correct": q3 == prob.answer,
            "n_rules": len(all_rules),
            "first_tier": all_rules[0][0] if all_rules else -1,
        })

    wall_clock = time.perf_counter() - t_start

    # -----------------------------------------------------------------------
    # Tier stats
    # -----------------------------------------------------------------------
    n_explained_t = {k: tier_first_count.get(k, 0) for k in range(5)}
    n_explained_total = sum(tier_first_count.values())

    # -----------------------------------------------------------------------
    # Scoring
    # -----------------------------------------------------------------------
    p0_correct_mask = [p0_preds[i] == problems[i].answer for i in range(n)]
    p0_correct_n = sum(p0_correct_mask)

    policies: dict[str, list[str]] = {
        "P0": p0_preds,
        "Q1": q1_preds,
        "Q2": q2_preds,
        "Q3": q3_preds,
    }

    results: dict[str, dict] = {}
    for pname, preds in policies.items():
        correct_mask = [preds[i] == problems[i].answer for i in range(n)]
        n_correct = sum(correct_mask)
        wrong_ids = [problems[i].id for i in range(n) if not correct_mask[i]]
        if pname == "P0":
            reg_ids: list[str] = []
            fix_ids: list[str] = []
            regressions = 0
            fixes = 0
        else:
            reg_ids = [
                problems[i].id for i in range(n)
                if p0_correct_mask[i] and not correct_mask[i]
            ]
            fix_ids = [
                problems[i].id for i in range(n)
                if not p0_correct_mask[i] and correct_mask[i]
            ]
            regressions = len(reg_ids)
            fixes = len(fix_ids)
        results[pname] = {
            "correct": n_correct,
            "total": n,
            "accuracy": round(n_correct / n, 6) if n else 0.0,
            "regressions_from_P0": regressions,
            "regression_ids": reg_ids,
            "fixes_over_P0": fixes,
            "fix_ids": fix_ids,
            "wrong_ids": wrong_ids,
        }

    # -----------------------------------------------------------------------
    # P0-wrong analysis
    # -----------------------------------------------------------------------
    p0_wrong_now_explained = sum(
        1 for rec in per_problem if not rec["p0_correct"] and rec["n_rules"] > 0
    )
    p0_wrong_still_unexplained_ids = [
        rec["id"] for rec in per_problem if not rec["p0_correct"] and rec["n_rules"] == 0
    ]
    p0_wrong_total = n - p0_correct_n

    # -----------------------------------------------------------------------
    # Print summary
    # -----------------------------------------------------------------------
    print()
    print("=" * 80)
    print("EXPANDED RULE SPACE (44 operand variants) — EXPERIMENT 2")
    print("=" * 80)
    t2_pair_count = 3 * (N_VARIANTS * (N_VARIANTS + 1) // 2)
    print(f"\nOperand variants: {N_VARIANTS} (22 plain + 22 NOT'd)")
    print(f"T2 pair count per problem: {t2_pair_count}")
    print()
    print("Per-tier explanation counts (problems FIRST explained at each tier):")
    print(f"  T0 (constants)        : {n_explained_t[0]}")
    print(f"  T1 (single operand)   : {n_explained_t[1]}")
    print(f"  T2 (pairs AND/OR/XOR) : {n_explained_t[2]}")
    print(f"  T3 (CH / MAJ)         : {n_explained_t[3]}")
    print(f"  T4 (mixed triples)    : {n_explained_t[4]}")
    print(f"  NONE                  : {n_explained_none}")
    print(f"  TOTAL EXPLAINED       : {n_explained_total}/{n}")
    print()
    print("Prior experiment (old 22-transform space): 1300/1602 explained (zero_rules=302)")
    print(f"This experiment (44-variant expanded):     {n_explained_total}/{n} explained (none={n_explained_none})")
    print()
    print("P0-wrong analysis:")
    print(f"  P0 wrong total                      : {p0_wrong_total}")
    print(f"  Now explained by expanded space     : {p0_wrong_now_explained}")
    print(f"  Still unexplained (no rules at all) : {len(p0_wrong_still_unexplained_ids)}")
    print()
    print("Policy results:")
    print(f"{'Policy':<8} {'Correct':>8} {'Total':>7} {'Acc%':>8}  {'Regressions':>12}  {'Fixes':>6}")
    print("-" * 62)
    for pname in ("P0", "Q1", "Q2", "Q3"):
        r = results[pname]
        reg = r["regressions_from_P0"] if pname != "P0" else "-"
        fix = r["fixes_over_P0"] if pname != "P0" else "-"
        print(
            f"{pname:<8} {r['correct']:>8} {r['total']:>7} {r['accuracy']*100:>7.3f}%  "
            f"{str(reg):>12}  {str(fix):>6}"
        )
    print("=" * 80)
    print()
    if n_disagree > 0:
        print(f"Disagree-set diagnostics ({n_disagree} problems with conflicting rule predictions):")
        print(f"  GT == first rule pred   : {disagree_first_correct}/{n_disagree} ({100*disagree_first_correct/n_disagree:.1f}%)")
        print(f"  GT == majority pred     : {disagree_majority_correct}/{n_disagree} ({100*disagree_majority_correct/n_disagree:.1f}%)")
        print(f"  GT == minimal rule pred : {disagree_minimal_correct}/{n_disagree} ({100*disagree_minimal_correct/n_disagree:.1f}%)")
    print()
    print(f"Wall-clock time: {wall_clock:.1f}s (pass1={t_pass1:.1f}s, T3-T4={t_t3t4:.1f}s on {len(unexplained_after_t2)} problems)")

    # -----------------------------------------------------------------------
    # Write artifact
    # -----------------------------------------------------------------------
    artifact_path = ROOT / "artifacts" / "bit_policy_matrix2.json"
    artifact = {
        "meta": {
            "n_problems": n,
            "wall_clock_seconds": round(wall_clock, 2),
            "pass1_seconds": round(t_pass1, 2),
            "t3t4_seconds": round(t_t3t4, 2),
            "n_t3t4_problems": len(unexplained_after_t2),
            "n_variants": N_VARIANTS,
            "description": (
                "Expanded 44-operand-variant rule space. "
                "T0=constants, T1=single-variant, T2=pairs(AND/OR/XOR unordered), "
                "T3=CH(all vi, unordered vj<=vk) + MAJ(vi<=vj<=vk), "
                "T4=6 mixed parenthesized forms (vi<vj inner pair, vk distinct outer)."
            ),
        },
        "tier_stats": {
            "T0_constants": n_explained_t[0],
            "T1_single": n_explained_t[1],
            "T2_pairs": n_explained_t[2],
            "T3_CH_MAJ": n_explained_t[3],
            "T4_mixed": n_explained_t[4],
            "none": n_explained_none,
            "total_explained": n_explained_total,
        },
        "p0_wrong_analysis": {
            "p0_wrong_total": p0_wrong_total,
            "now_explained": p0_wrong_now_explained,
            "still_unexplained_count": len(p0_wrong_still_unexplained_ids),
            "still_unexplained_ids": p0_wrong_still_unexplained_ids,
        },
        "policy_results": results,
        "disagree_stats": {
            "total_disagree": n_disagree,
            "first_correct": disagree_first_correct,
            "majority_correct": disagree_majority_correct,
            "minimal_correct": disagree_minimal_correct,
        },
        "per_problem": per_problem,
    }
    artifact_path.write_text(json.dumps(artifact, indent=2))
    print(f"\nArtifact written to: {artifact_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bit-manipulation policy experiment 2 (expanded rule space)")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N problems (smoke test)",
    )
    args = parser.parse_args()
    run(limit=args.limit)
