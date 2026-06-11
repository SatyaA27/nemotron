"""Phase 3: test operand-digit-reversal ("rev") hypothesis.

Variants:
- rev_global: all facts read operands digit-reversed; query too.
- rev_perfact: each fact independently normal or reversed; query tried both ways.
Both are combined with the existing none/swap output branches.

Scored against ground-truth answers on the unsolved set.

Usage:
    uv run python3 scripts/mine_cryptarithm_phase3.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoners.cryptarithm_v2 import (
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


def rev_fact(fact: Fact) -> Fact:
    return Fact(fact.left[::-1], fact.op_symbol, fact.right[::-1], fact.output, fact.index)


def solve_with_rev(problem: Problem, *, mode: str, deadline_s: float = 8.0) -> dict:
    t0 = time.perf_counter()
    facts = [
        Fact.from_example(str(ex.input_value), str(ex.output_value), idx)
        for idx, ex in enumerate(problem.examples)
    ]
    query = Query.parse(str(problem.question))

    # rev_choices per config-key: which (rev, out_branch) combos are allowed,
    # and whether they must be uniform across facts.
    out_branches = ("none", "swap")
    rev_choices = (False, True)

    # candidate rows per fact: (op_name, mapping, rev, out_branch)
    cand: dict[int, list[tuple[str, dict, bool, str]]] = {}
    for fact in facts:
        rows = []
        for rev in rev_choices:
            f = rev_fact(fact) if rev else fact
            for ob in out_branches:
                for c in build_fact_candidates(f, ob):
                    rows.append((c.op_name, c.mapping_dict(), rev, ob))
        cand[fact.index] = rows
        if time.perf_counter() - t0 > deadline_s:
            return {"status": "timeout"}
    if any(not rows for rows in cand.values()):
        return {"status": "zero_fact"}

    answers: Counter[str] = Counter()
    n_solutions = 0
    MAX_SOL = 4000
    order = sorted(cand, key=lambda i: len(cand[i]))
    uniform = mode == "rev_global"

    def render_query(mapping: dict, ops: dict, rev: bool, ob: str) -> None:
        nonlocal n_solutions
        ql, qr = (query.left, query.right)
        if rev:
            ql, qr = ql[::-1], qr[::-1]
        if any(s not in mapping for s in ql + qr):
            return
        a = mapping[ql[0]] * 10 + mapping[ql[1]]
        b = mapping[qr[0]] * 10 + mapping[qr[1]]
        q_ops = (ops[query.op_symbol],) if query.op_symbol in ops else OP_NAMES
        d2s = {d: s for s, d in mapping.items()}
        for op_name in q_ops:
            raw = eval_operator(op_name, a, b)
            if raw is None:
                continue
            produced = apply_preprocess(raw, ob)
            sign = "-" if produced.startswith("-") else ""
            ds = produced[1:] if sign else produced
            if all(int(ch) in d2s for ch in ds):
                ans = sign + "".join(d2s[int(ch)] for ch in ds)
                answers[ans] += 1
                n_solutions += 1

    def backtrack(i, mapping, ops, used, rev_state, ob_state):
        nonlocal n_solutions
        if time.perf_counter() - t0 > deadline_s or n_solutions >= MAX_SOL:
            return
        if i == len(order):
            revs = (rev_state,) if rev_state is not None else rev_choices
            obs = (ob_state,) if ob_state is not None else out_branches
            for rv in revs:
                for ob in obs:
                    render_query(mapping, ops, rv, ob)
            return
        fi = order[i]
        for op_name, mp, rev, ob in cand[fi]:
            if uniform:
                if rev_state is not None and rev != rev_state:
                    continue
                if ob_state is not None and ob != ob_state:
                    continue
            sym = facts[fi].op_symbol
            if sym in ops and ops[sym] != op_name:
                continue
            merged = dict(mapping)
            merged_used = set(used)
            ok = True
            for s, d in mp.items():
                if s in merged:
                    if merged[s] != d:
                        ok = False
                        break
                elif d in merged_used:
                    ok = False
                    break
                else:
                    merged[s] = d
                    merged_used.add(d)
            if not ok:
                continue
            new_ops = dict(ops)
            new_ops[sym] = op_name
            backtrack(
                i + 1,
                merged,
                new_ops,
                merged_used,
                (rev if uniform else None) if rev_state is None else rev_state,
                (ob if uniform else None) if ob_state is None else ob_state,
            )

    backtrack(0, {}, {}, set(), None, None)
    if not answers:
        return {"status": "no_solution"}
    expected = problem.answer
    top, top_n = answers.most_common(1)[0]
    return {
        "status": "solutions",
        "n_distinct_answers": len(answers),
        "verified_reachable": any(official_verify(expected, a) for a in answers),
        "consensus_correct": official_verify(expected, top),
        "consensus_share": top_n / sum(answers.values()),
        "unique": len(answers) == 1,
        "unique_correct": len(answers) == 1 and official_verify(expected, top),
    }


def run_one(args):
    pid, mode = args
    problem = Problem.load_from_json(pid)
    try:
        return pid, mode, solve_with_rev(problem, mode=mode)
    except Exception as exc:  # noqa: BLE001
        return pid, mode, {"status": f"error:{exc}"}


def main() -> None:
    rows = [
        json.loads(line)
        for line in open(ROOT / "artifacts/cryptarithm_mining_phase1.jsonl")
    ]
    targets = [
        r["id"] for r in rows if r["status"] in ("unsolved", "timeout", "zero_fact")
    ] + [r["id"] for r in rows if r["n_zero_facts"] > 0]
    targets = sorted(set(targets))
    import random

    random.seed(0)
    sample = random.sample(targets, min(120, len(targets)))
    modes = ["rev_global", "rev_perfact"]
    jobs = [(pid, m) for m in modes for pid in sample]
    with Pool(22) as pool:
        results = pool.map(run_one, jobs)

    agg = {m: Counter() for m in modes}
    detail = []
    for pid, mode, res in results:
        c = agg[mode]
        c["total"] += 1
        c[res["status"]] += 1
        for k in ("verified_reachable", "consensus_correct", "unique", "unique_correct"):
            if res.get(k):
                c[k] += 1
        detail.append({"id": pid, "mode": mode, **res})
    with open(ROOT / "artifacts/cryptarithm_mining_phase3.jsonl", "w") as f:
        for d in detail:
            f.write(json.dumps(d) + "\n")
    for m in modes:
        print(m, dict(agg[m]))


if __name__ == "__main__":
    main()
