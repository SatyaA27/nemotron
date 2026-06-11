"""Phase 2: test relaxed-constraint hypotheses on unsolved cryptarithm problems.

H1: symbol->digit map need not be injective
H2: swap preprocess is per-fact, not global
H3: op symbol does not determine the operation (free op per fact)

Each variant is scored by: of the unsolved problems, how many now admit a
consistent assignment whose query answer matches the known ground truth.

Usage:
    uv run python3 scripts/mine_cryptarithm_phase2.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from itertools import product
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoners.cryptarithm_v2 import (
    ARITHMETIC_OPS,
    CONCAT_OPS,
    OP_NAMES,
    Fact,
    Query,
    apply_preprocess,
    build_fact_candidates,
    eval_operator,
    official_verify,
)
from reasoners.store_types import Problem

ROOT = Path(__file__).resolve().parent.parent


def noninjective_candidates(fact: Fact, branch: str) -> list[tuple[str, dict]]:
    """Enumerate (op_name, mapping) without the distinct-digit constraint."""
    out = []
    symbols = list(dict.fromkeys(fact.left + fact.right))
    for digits in product(range(10), repeat=len(symbols)):
        mapping = dict(zip(symbols, digits))
        a = mapping[fact.left[0]] * 10 + mapping[fact.left[1]]
        b = mapping[fact.right[0]] * 10 + mapping[fact.right[1]]
        for op_name in OP_NAMES:
            raw = eval_operator(op_name, a, b)
            if raw is None:
                continue
            produced = apply_preprocess(raw, branch)
            sign = "-" if produced.startswith("-") else ""
            digits_str = produced[1:] if sign else produced
            esign = "-" if fact.output.startswith("-") else ""
            edigits = fact.output[1:] if esign else fact.output
            if sign != esign or len(digits_str) != len(edigits):
                continue
            full = dict(mapping)
            ok = True
            for sym, ch in zip(edigits, digits_str):
                d = int(ch)
                if sym in full and full[sym] != d:
                    ok = False
                    break
                full[sym] = d
            if ok:
                out.append((op_name, full))
    return out


def merge(base: dict, add: dict, injective: bool) -> dict | None:
    merged = dict(base)
    for sym, digit in add.items():
        if sym in merged:
            if merged[sym] != digit:
                return None
        else:
            if injective and digit in merged.values():
                return None
            merged[sym] = digit
    return merged


def solve_variant(
    problem: Problem,
    *,
    injective: bool = True,
    per_fact_branch: bool = False,
    free_ops: bool = False,
    deadline_s: float = 8.0,
) -> dict:
    """Returns dict with status and whether any consistent assignment verifies."""
    t0 = time.perf_counter()
    facts = [
        Fact.from_example(str(ex.input_value), str(ex.output_value), idx)
        for idx, ex in enumerate(problem.examples)
    ]
    query = Query.parse(str(problem.question))
    branches = ("none", "swap")

    # candidate lists: (op_name, mapping_dict, branch)
    cand: dict[int, list[tuple[str, dict, str]]] = {}
    for fact in facts:
        rows: list[tuple[str, dict, str]] = []
        for branch in branches:
            if injective:
                for c in build_fact_candidates(fact, branch):
                    rows.append((c.op_name, c.mapping_dict(), branch))
            else:
                for op_name, mp in noninjective_candidates(fact, branch):
                    rows.append((op_name, mp, branch))
        if per_fact_branch:
            cand[fact.index] = rows
        else:
            cand[fact.index] = rows  # branch filtering happens during search
        if time.perf_counter() - t0 > deadline_s:
            return {"status": "timeout"}
    if any(not rows for rows in cand.values()):
        return {"status": "zero_fact"}

    answers: Counter[str] = Counter()
    n_solutions = 0
    MAX_SOL = 4000

    order = sorted(cand, key=lambda i: len(cand[i]))

    def backtrack(i: int, mapping: dict, ops: dict, branch_used: str | None):
        nonlocal n_solutions
        if time.perf_counter() - t0 > deadline_s or n_solutions >= MAX_SOL:
            return
        if i == len(order):
            # render query under allowed ops/branches
            if any(s not in mapping for s in query.left + query.right):
                return
            a = mapping[query.left[0]] * 10 + mapping[query.left[1]]
            b = mapping[query.right[0]] * 10 + mapping[query.right[1]]
            if free_ops or query.op_symbol not in ops:
                q_ops = OP_NAMES
            else:
                q_ops = (ops[query.op_symbol],)
            q_branches = branches if (per_fact_branch or branch_used is None) else (branch_used,)
            d2s: dict[int, str] = {}
            for sym, d in mapping.items():
                d2s.setdefault(d, sym)
            for op_name in q_ops:
                raw = eval_operator(op_name, a, b)
                if raw is None:
                    continue
                for qb in q_branches:
                    produced = apply_preprocess(raw, qb)
                    sign = "-" if produced.startswith("-") else ""
                    ds = produced[1:] if sign else produced
                    if all(int(ch) in d2s for ch in ds):
                        ans = sign + "".join(d2s[int(ch)] for ch in ds)
                        answers[ans] += 1
                        n_solutions += 1
            return
        fi = order[i]
        for op_name, mp, branch in cand[fi]:
            if not per_fact_branch and branch_used is not None and branch != branch_used:
                continue
            if not free_ops:
                fact_sym = facts[fi].op_symbol
                if fact_sym in ops and ops[fact_sym] != op_name:
                    continue
            merged = merge(mapping, mp, injective)
            if merged is None:
                continue
            new_ops = dict(ops)
            if not free_ops:
                new_ops[facts[fi].op_symbol] = op_name
            backtrack(
                i + 1,
                merged,
                new_ops,
                branch if branch_used is None and not per_fact_branch else branch_used,
            )

    backtrack(0, {}, {}, None)
    if not answers:
        return {"status": "no_solution"}
    expected = problem.answer
    verified = any(official_verify(expected, ans) for ans in answers)
    top, top_n = answers.most_common(1)[0]
    return {
        "status": "solutions",
        "n_distinct_answers": len(answers),
        "verified_reachable": verified,
        "consensus_correct": official_verify(expected, top),
        "consensus_share": top_n / sum(answers.values()),
    }


def run_one(args: tuple[str, str]) -> tuple[str, str, dict]:
    pid, variant = args
    problem = Problem.load_from_json(pid)
    kwargs = dict(
        injective=variant != "H1_noninjective",
        per_fact_branch=variant == "H2_perfact_branch",
        free_ops=variant == "H3_free_ops",
    )
    try:
        return pid, variant, solve_variant(problem, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return pid, variant, {"status": f"error:{exc}"}


def main() -> None:
    rows = [
        json.loads(line)
        for line in open(ROOT / "artifacts/cryptarithm_mining_phase1.jsonl")
    ]
    targets = [
        r["id"]
        for r in rows
        if r["status"] in ("unsolved", "timeout") and r["n_zero_facts"] == 0
    ]
    import random

    random.seed(0)
    sample = random.sample(targets, min(80, len(targets)))
    variants = ["baselineish", "H1_noninjective", "H2_perfact_branch", "H3_free_ops"]
    jobs = [(pid, v) for v in variants for pid in sample]
    with Pool(22) as pool:
        results = pool.map(run_one, jobs)

    agg: dict[str, Counter] = {v: Counter() for v in variants}
    for pid, variant, res in results:
        c = agg[variant]
        c["total"] += 1
        c[res["status"]] += 1
        if res.get("verified_reachable"):
            c["verified_reachable"] += 1
        if res.get("consensus_correct"):
            c["consensus_correct"] += 1
    for v in variants:
        print(v, dict(agg[v]))


if __name__ == "__main__":
    main()
