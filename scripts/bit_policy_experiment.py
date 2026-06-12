"""Bit-manipulation policy experiment.

Evaluates six prediction policies (P0–P5) over all 1602 bit_manipulation
problems and writes a full artifact to artifacts/bit_policy_matrix.json.

Usage:
    uv run python scripts/bit_policy_experiment.py
    uv run python scripts/bit_policy_experiment.py --limit 50   # smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Generator, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.bit_manipulation import (
    reasoning_bit_manipulation,
    _apply_transform,
    _composite_apply_byte,
    _bits_str_to_int,
    _int_to_bits_str,
)
from reasoners.store_types import Problem
from reasoning import extract_answer

# ---------------------------------------------------------------------------
# Canonical family order (matches task spec)
# ---------------------------------------------------------------------------
_UNARY_FAMILIES = ("I", "NOT")
_BINARY_FAMILIES = ("AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT")
_TERNARY_FAMILIES = ("CH", "MAJ")

# Family complexity order index (for P4 minimal-complexity tiebreak)
_FAMILY_ORDER: dict[str, int] = {}
for _i, _f in enumerate(("0", "1") + _UNARY_FAMILIES + _BINARY_FAMILIES + _TERNARY_FAMILIES):
    _FAMILY_ORDER[_f] = _i

ENUM_CAP = 5000  # per problem, for P2/P3/P4/P5


# ---------------------------------------------------------------------------
# Full enumerator: yields ALL consistent composite rules in canonical order
# ---------------------------------------------------------------------------
def all_composite_rules(
    inputs_int: list[int],
    outputs_int: list[int],
    cap: int = ENUM_CAP,
) -> Generator[tuple[str, tuple[int, ...]], None, None]:
    """Yield all consistent (family, transforms) tuples in canonical order.

    Canonical order:
      1. Constants: "0" then "1" (no transforms)
      2. Unary (I then NOT): t=0..21
      3. Binary families (AND, OR, XOR, AND-NOT, OR-NOT, XOR-NOT):
         (t1, t2) lexicographic
      4. Ternary (CH then MAJ): (t1, t2, t3) lexicographic

    Caps at `cap` total yielded rules.
    """
    yielded = 0

    # Pre-compute all 22 transforms for each input
    pre: list[list[int]] = [
        [_apply_transform(inp, t) for inp in inputs_int] for t in range(22)
    ]

    # -----------------------------------------------------------------------
    # 1. Constants
    # -----------------------------------------------------------------------
    if outputs_int and all(o == 0 for o in outputs_int):
        yield ("0", ())
        yielded += 1
    if outputs_int and all(o == 0xFF for o in outputs_int):
        if yielded < cap:
            yield ("1", ())
            yielded += 1

    # -----------------------------------------------------------------------
    # 2. Unary: I and NOT, t=0..21
    # -----------------------------------------------------------------------
    for t in range(22):
        ok_i = ok_not = True
        for a, o in zip(pre[t], outputs_int):
            if a != o:
                ok_i = False
            if (a ^ 0xFF) != o:
                ok_not = False
            if not ok_i and not ok_not:
                break
        if ok_i:
            if yielded >= cap:
                return
            yield ("I", (t,))
            yielded += 1
        if ok_not:
            if yielded >= cap:
                return
            yield ("NOT", (t,))
            yielded += 1

    # -----------------------------------------------------------------------
    # 3. Binary families: lexicographic (t1, t2)
    # -----------------------------------------------------------------------
    for t1 in range(22):
        tv1 = pre[t1]
        for t2 in range(22):
            tv2 = pre[t2]
            ok_and = ok_or = ok_xor = True
            ok_and_not = ok_or_not = ok_xor_not = True
            for a, b, o in zip(tv1, tv2, outputs_int):
                nb = b ^ 0xFF
                if (a & b) != o:
                    ok_and = False
                if (a | b) != o:
                    ok_or = False
                if (a ^ b) != o:
                    ok_xor = False
                if (a & nb) != o:
                    ok_and_not = False
                if (a | nb) != o:
                    ok_or_not = False
                if (a ^ nb) != o:
                    ok_xor_not = False
                if not (ok_and or ok_or or ok_xor or ok_and_not or ok_or_not or ok_xor_not):
                    break
            for fam, ok in (
                ("AND", ok_and),
                ("OR", ok_or),
                ("XOR", ok_xor),
                ("AND-NOT", ok_and_not),
                ("OR-NOT", ok_or_not),
                ("XOR-NOT", ok_xor_not),
            ):
                if ok:
                    if yielded >= cap:
                        return
                    yield (fam, (t1, t2))
                    yielded += 1

    # -----------------------------------------------------------------------
    # 4. Ternary: CH then MAJ, lexicographic (t1, t2, t3)
    # -----------------------------------------------------------------------
    for t1 in range(22):
        tv1 = pre[t1]
        for t2 in range(22):
            tv2 = pre[t2]
            for t3 in range(22):
                tv3 = pre[t3]
                ok_ch = ok_maj = True
                for a, b, c, o in zip(tv1, tv2, tv3, outputs_int):
                    if ((a & b) | ((a ^ 0xFF) & c)) != o:
                        ok_ch = False
                    if ((a & b) | (a & c) | (b & c)) != o:
                        ok_maj = False
                    if not ok_ch and not ok_maj:
                        break
                for fam, ok in (("CH", ok_ch), ("MAJ", ok_maj)):
                    if ok:
                        if yielded >= cap:
                            return
                        yield (fam, (t1, t2, t3))
                        yielded += 1


# ---------------------------------------------------------------------------
# Apply a composite rule to the query input, returning an 8-bit string
# ---------------------------------------------------------------------------
def _predict(query_int: int, family: str, transforms: tuple[int, ...]) -> str:
    tv = tuple(_apply_transform(query_int, t) for t in transforms)
    result = _composite_apply_byte(family, tv)
    if result is None:
        return ""
    return _int_to_bits_str(result)


# ---------------------------------------------------------------------------
# Rule complexity key for P4
# ---------------------------------------------------------------------------
def _rule_complexity(family: str, transforms: tuple[int, ...]) -> tuple[int, int, int]:
    """(arity, family_order_index, sum_of_transform_ids)"""
    arity = len(transforms)
    fam_idx = _FAMILY_ORDER.get(family, 999)
    return (arity, fam_idx, sum(transforms))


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

    # Per-policy predictions: indexed by problem position
    # P0: P0_preds[i] = str (8 bits or "")
    p0_preds: list[str] = []
    p1_preds: list[str] = []
    p2_preds: list[str] = []
    p3_preds: list[str] = []
    p4_preds: list[str] = []
    p5_preds: list[str] = []

    # Diagnostic counters
    n_zero_rules = 0
    n_one_rule = 0
    n_agree = 0      # >1 rules, all predictions agree
    n_disagree = 0   # >1 rules, predictions differ

    # Among disagree problems: how often GT == first/majority/minimal
    disagree_first_correct = 0
    disagree_majority_correct = 0
    disagree_minimal_correct = 0

    t_start = time.perf_counter()

    for idx, prob in enumerate(problems, 1):
        if idx % 100 == 0 or idx == n:
            elapsed = time.perf_counter() - t_start
            print(f"  [{idx}/{n}] elapsed={elapsed:.1f}s", flush=True)

        # ----------------------------------------------------------------
        # P0: run reasoning_bit_manipulation, extract \boxed answer
        # ----------------------------------------------------------------
        trace = reasoning_bit_manipulation(prob)
        if trace:
            p0_ans = extract_answer(trace)
        else:
            p0_ans = ""
        p0_preds.append(p0_ans)

        # ----------------------------------------------------------------
        # Enumerate all consistent composite rules
        # ----------------------------------------------------------------
        inputs_int = [_bits_str_to_int(ex.input_value) for ex in prob.examples]
        outputs_int = [_bits_str_to_int(ex.output_value) for ex in prob.examples]
        # Validate 8-bit strings before converting
        # (problems are already validated by _normalize_bits internally,
        # but examples may include non-8-bit strings — be safe)
        valid_examples = all(
            len(ex.input_value) == 8 and all(c in "01" for c in ex.input_value)
            and len(ex.output_value) == 8 and all(c in "01" for c in ex.output_value)
            for ex in prob.examples
        )
        if not valid_examples:
            rules: list[tuple[str, tuple[int, ...]]] = []
        else:
            rules = list(all_composite_rules(inputs_int, outputs_int, cap=ENUM_CAP))

        query_int = _bits_str_to_int(prob.question) if (
            len(prob.question) == 8 and all(c in "01" for c in prob.question)
        ) else None

        # Compute predicted outputs for each rule
        if query_int is not None and rules:
            rule_preds = [_predict(query_int, f, t) for f, t in rules]
        else:
            rule_preds = []

        # Classify rule set
        n_rules = len(rules)
        if n_rules == 0:
            n_zero_rules += 1
        elif n_rules == 1:
            n_one_rule += 1
        else:
            unique_preds = set(p for p in rule_preds if p)
            if len(unique_preds) <= 1:
                n_agree += 1
            else:
                n_disagree += 1
                # Compute first / majority / minimal predictions for diagnostics
                first_pred = rule_preds[0] if rule_preds else ""
                # Majority
                pred_counts: Counter[str] = Counter(p for p in rule_preds if p)
                if pred_counts:
                    majority_pred = pred_counts.most_common(1)[0][0]
                else:
                    majority_pred = ""
                # Minimal
                if rule_preds:
                    _, minimal_pred = min(
                        zip((_rule_complexity(f, t) for f, t in rules), rule_preds),
                        key=lambda x: x[0],
                    )
                else:
                    minimal_pred = ""

                gt = prob.answer
                if first_pred == gt:
                    disagree_first_correct += 1
                if majority_pred == gt:
                    disagree_majority_correct += 1
                if minimal_pred == gt:
                    disagree_minimal_correct += 1

        # ----------------------------------------------------------------
        # P1: first rule in canonical order, fall back to P0
        # ----------------------------------------------------------------
        if rule_preds and rule_preds[0]:
            p1_preds.append(rule_preds[0])
        else:
            p1_preds.append(p0_ans)

        # ----------------------------------------------------------------
        # P2: composite-consensus-strict
        # If all rules agree -> that answer; else -> P0
        # ----------------------------------------------------------------
        if not rule_preds:
            p2_preds.append(p0_ans)
        else:
            valid_rule_preds = [p for p in rule_preds if p]
            if not valid_rule_preds:
                p2_preds.append(p0_ans)
            else:
                unique = set(valid_rule_preds)
                if len(unique) == 1:
                    p2_preds.append(valid_rule_preds[0])
                else:
                    p2_preds.append(p0_ans)

        # ----------------------------------------------------------------
        # P3: composite-majority
        # Disagreement -> most common prediction (ties: canonical order = first winner)
        # ----------------------------------------------------------------
        if not rule_preds:
            p3_preds.append(p0_ans)
        else:
            valid_rule_preds = [p for p in rule_preds if p]
            if not valid_rule_preds:
                p3_preds.append(p0_ans)
            else:
                counts: Counter[str] = Counter(valid_rule_preds)
                max_count = counts.most_common(1)[0][1]
                # Among tied predictions, pick the one that appears first in rule_preds
                for rp in valid_rule_preds:
                    if counts[rp] == max_count:
                        p3_preds.append(rp)
                        break

        # ----------------------------------------------------------------
        # P4: composite-minimal
        # Disagreement -> minimal complexity rule's prediction
        # ----------------------------------------------------------------
        if not rules or query_int is None:
            p4_preds.append(p0_ans)
        else:
            valid_pairs = [
                (_rule_complexity(f, t), _predict(query_int, f, t))
                for f, t in rules
            ]
            valid_pairs = [(c, p) for c, p in valid_pairs if p]
            if not valid_pairs:
                p4_preds.append(p0_ans)
            else:
                _, minimal_p = min(valid_pairs, key=lambda x: x[0])
                p4_preds.append(minimal_p)

        # ----------------------------------------------------------------
        # P5: like P2 but on disagreement: if P0 is in the prediction set,
        # keep P0; otherwise take majority
        # ----------------------------------------------------------------
        if not rule_preds:
            p5_preds.append(p0_ans)
        else:
            valid_rule_preds = [p for p in rule_preds if p]
            if not valid_rule_preds:
                p5_preds.append(p0_ans)
            else:
                unique = set(valid_rule_preds)
                if len(unique) == 1:
                    p5_preds.append(valid_rule_preds[0])
                else:
                    # Disagreement: check if P0 is in the prediction set
                    if p0_ans and p0_ans in unique:
                        p5_preds.append(p0_ans)
                    else:
                        # Majority (same tie-break as P3)
                        counts2: Counter[str] = Counter(valid_rule_preds)
                        max_count2 = counts2.most_common(1)[0][1]
                        for rp in valid_rule_preds:
                            if counts2[rp] == max_count2:
                                p5_preds.append(rp)
                                break

    wall_clock = time.perf_counter() - t_start

    # -----------------------------------------------------------------------
    # Scoring
    # -----------------------------------------------------------------------
    policies = {
        "P0": p0_preds,
        "P1": p1_preds,
        "P2": p2_preds,
        "P3": p3_preds,
        "P4": p4_preds,
        "P5": p5_preds,
    }

    # Correct mask for P0
    p0_correct_mask = [
        preds == prob.answer
        for preds, prob in zip(p0_preds, problems)
    ]

    results: dict[str, dict] = {}
    for pname, preds in policies.items():
        correct_mask = [pred == prob.answer for pred, prob in zip(preds, problems)]
        n_correct = sum(correct_mask)
        wrong_ids = [prob.id for prob, ok in zip(problems, correct_mask) if not ok]
        regressions = sum(
            1 for p0ok, pok in zip(p0_correct_mask, correct_mask) if p0ok and not pok
        )
        fixes = sum(
            1 for p0ok, pok in zip(p0_correct_mask, correct_mask) if not p0ok and pok
        )
        results[pname] = {
            "correct": n_correct,
            "total": n,
            "accuracy": round(n_correct / n, 6) if n else 0.0,
            "regressions_from_P0": regressions,
            "fixes_over_P0": fixes,
            "wrong_ids": wrong_ids,
        }

    # -----------------------------------------------------------------------
    # Rule-set statistics
    # -----------------------------------------------------------------------
    rule_stats = {
        "zero_rules": n_zero_rules,
        "one_rule": n_one_rule,
        "gt1_agree": n_agree,
        "gt1_disagree": n_disagree,
    }

    disagree_stats = {
        "first_correct": disagree_first_correct,
        "majority_correct": disagree_majority_correct,
        "minimal_correct": disagree_minimal_correct,
        "total_disagree": n_disagree,
    }

    # -----------------------------------------------------------------------
    # Print summary table
    # -----------------------------------------------------------------------
    print()
    print("=" * 72)
    print(f"{'Policy':<8} {'Correct':>8} {'Total':>7} {'Acc%':>8}  {'Regressions':>12}  {'Fixes':>6}")
    print("-" * 72)
    for pname in ("P0", "P1", "P2", "P3", "P4", "P5"):
        r = results[pname]
        reg = r["regressions_from_P0"] if pname != "P0" else "-"
        fix = r["fixes_over_P0"] if pname != "P0" else "-"
        print(
            f"{pname:<8} {r['correct']:>8} {r['total']:>7} {r['accuracy']*100:>7.3f}%  "
            f"{str(reg):>12}  {str(fix):>6}"
        )
    print("=" * 72)
    print()
    print("Rule-set stats across all problems:")
    print(f"  Zero consistent composite rules : {n_zero_rules}")
    print(f"  Exactly one consistent rule     : {n_one_rule}")
    print(f"  >1 rules, all agree on query    : {n_agree}")
    print(f"  >1 rules, predictions disagree  : {n_disagree}")
    print()
    if n_disagree > 0:
        print(f"Among {n_disagree} disagree problems:")
        print(f"  GT == first rule prediction : {disagree_first_correct}/{n_disagree}")
        print(f"  GT == majority prediction   : {disagree_majority_correct}/{n_disagree}")
        print(f"  GT == minimal rule pred.    : {disagree_minimal_correct}/{n_disagree}")
    print()
    print(f"Wall-clock time: {wall_clock:.1f}s")

    # -----------------------------------------------------------------------
    # Write artifact
    # -----------------------------------------------------------------------
    artifact_path = ROOT / "artifacts" / "bit_policy_matrix.json"
    artifact = {
        "meta": {
            "n_problems": n,
            "wall_clock_seconds": round(wall_clock, 2),
            "enum_cap": ENUM_CAP,
        },
        "policy_results": results,
        "rule_stats": rule_stats,
        "disagree_stats": disagree_stats,
    }
    artifact_path.write_text(json.dumps(artifact, indent=2))
    print(f"Artifact written to: {artifact_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bit-manipulation policy experiment")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N problems (smoke test)",
    )
    args = parser.parse_args()
    run(limit=args.limit)
