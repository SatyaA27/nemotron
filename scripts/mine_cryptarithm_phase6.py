"""Phase 6: ternary-op hypothesis — the op symbol itself has a digit value c
that participates in the formula, e.g. result = a + b + c.

Anchored mining on the still-unexplained problems.

Usage:
    uv run python3 scripts/mine_cryptarithm_phase6.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from itertools import permutations
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reasoners.store_types import Problem

ROOT = Path(__file__).resolve().parent.parent


def _lib2():
    lib = {}
    lib["add"] = lambda a, b: a + b
    lib["sub"] = lambda a, b: a - b
    lib["rsub"] = lambda a, b: b - a
    lib["abs_sub"] = lambda a, b: abs(a - b)
    lib["neg_abs"] = lambda a, b: -abs(a - b)
    lib["mul"] = lambda a, b: a * b
    lib["maxmod"] = lambda a, b: max(a, b) % min(a, b) if min(a, b) else None
    lib["amodb"] = lambda a, b: a % b if b else None
    lib["bmoda"] = lambda a, b: b % a if a else None
    lib["gcd"] = lambda a, b: math.gcd(a, b)
    lib["lcm"] = lambda a, b: math.lcm(a, b)
    lib["concat"] = lambda a, b: f"{a:02d}{b:02d}"
    lib["rconcat"] = lambda a, b: f"{b:02d}{a:02d}"
    lib["concat_nopad"] = lambda a, b: f"{a}{b}"
    lib["rconcat_nopad"] = lambda a, b: f"{b}{a}"
    lib["add+1"] = lambda a, b: a + b + 1
    lib["add-1"] = lambda a, b: a + b - 1
    lib["mul+1"] = lambda a, b: a * b + 1
    lib["mul-1"] = lambda a, b: a * b - 1
    return lib


def _lib3():
    lib = {}
    lib["a+b+c"] = lambda a, b, c: a + b + c
    lib["a+b-c"] = lambda a, b, c: a + b - c
    lib["a-b+c"] = lambda a, b, c: a - b + c
    lib["a-b-c"] = lambda a, b, c: a - b - c
    lib["b-a+c"] = lambda a, b, c: b - a + c
    lib["b-a-c"] = lambda a, b, c: b - a - c
    lib["|a-b|+c"] = lambda a, b, c: abs(a - b) + c
    lib["|a-b|-c"] = lambda a, b, c: abs(a - b) - c
    lib["a*b+c"] = lambda a, b, c: a * b + c
    lib["a*b-c"] = lambda a, b, c: a * b - c
    lib["c*(a+b)"] = lambda a, b, c: c * (a + b)
    lib["a+b*c"] = lambda a, b, c: a + b * c
    lib["a*c+b"] = lambda a, b, c: a * c + b
    lib["(a+b)%max(c,1)"] = lambda a, b, c: (a + b) % c if c else None
    lib["concat(c,a+b)"] = lambda a, b, c: f"{c}{a + b}"
    lib["concat(c,a*b)"] = lambda a, b, c: f"{c}{a * b}"
    lib["concat(c,|a-b|)"] = lambda a, b, c: f"{c}{abs(a - b)}"
    lib["concat(a+b,c)"] = lambda a, b, c: f"{a + b}{c}"
    return lib


LIB2 = _lib2()
LIB3 = _lib3()


def fact_candidates(left, opsym, right, output, branch_rev, branch_swap):
    out = []
    symbols2 = list(dict.fromkeys(left + right))
    symbols3 = list(dict.fromkeys(left + right + opsym))
    lt, rt = (left[::-1], right[::-1]) if branch_rev else (left, right)
    esign = "-" if output.startswith("-") else ""
    edigits = output[1:] if esign else output

    def try_match(name, raw, mapping):
        if raw is None:
            return
        s = str(raw)
        sign = "-" if s.startswith("-") else ""
        ds = s[1:] if sign else s
        if branch_swap:
            ds = ds[::-1]
        if sign != esign or len(ds) != len(edigits):
            return
        full = dict(mapping)
        used = set(mapping.values())
        for sym, ch in zip(edigits, ds):
            d = int(ch)
            if sym in full:
                if full[sym] != d:
                    return
            elif d in used:
                return
            else:
                full[sym] = d
                used.add(d)
        out.append((name, full))

    for digits in permutations(range(10), len(symbols2)):
        mapping = dict(zip(symbols2, digits))
        a = mapping[lt[0]] * 10 + mapping[lt[1]]
        b = mapping[rt[0]] * 10 + mapping[rt[1]]
        for name, fn in LIB2.items():
            try_match(name, fn(a, b), mapping)
    for digits in permutations(range(10), len(symbols3)):
        mapping = dict(zip(symbols3, digits))
        a = mapping[lt[0]] * 10 + mapping[lt[1]]
        b = mapping[rt[0]] * 10 + mapping[rt[1]]
        c = mapping[opsym]
        for name, fn in LIB3.items():
            try_match(name, fn(a, b, c), mapping)
    return out


def mine_problem(pid: str, deadline_s: float = 120.0) -> dict:
    t0 = time.perf_counter()
    p = Problem.load_from_json(pid)
    facts = []
    for ex in p.examples:
        inp, out = str(ex.input_value), str(ex.output_value)
        facts.append((inp[:2], inp[2], inp[3:], out))
    q = str(p.question)
    facts.append((q[:2], q[2], q[3:], str(p.answer)))

    solutions = []
    timed_out = False
    for branch_rev in (False, True):
        for branch_swap in (False, True):
            if time.perf_counter() - t0 > deadline_s:
                timed_out = True
                break
            cands = [
                fact_candidates(left, opsym, right, output, branch_rev, branch_swap)
                for left, opsym, right, output in facts
            ]
            if any(not rows for rows in cands):
                continue
            order = sorted(range(len(facts)), key=lambda i: len(cands[i]))

            def backtrack(i, mapping, used, ops):
                nonlocal timed_out
                if time.perf_counter() - t0 > deadline_s:
                    timed_out = True
                    return
                if len(solutions) >= 50:
                    return
                if i == len(order):
                    solutions.append(dict(ops))
                    return
                fi = order[i]
                opsym = facts[fi][1]
                for name, mp in cands[fi]:
                    if opsym in ops and ops[opsym] != name:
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
                    new_ops[opsym] = name
                    backtrack(i + 1, merged, merged_used, new_ops)

            backtrack(0, {}, set(), {})

    ops_in_solutions = Counter()
    for ops in solutions:
        for name in set(ops.values()):
            ops_in_solutions[name] += 1
    status = "explained" if solutions else ("timeout" if timed_out else "still_unexplained")
    return {"id": pid, "status": status, "n_solutions": len(solutions), "ops": dict(ops_in_solutions)}


def main() -> None:
    rows = [json.loads(line) for line in open(ROOT / "artifacts/cryptarithm_mining_phase5.jsonl")]
    targets = [r["id"] for r in rows if r["status"] != "explained"]
    print(f"mining {len(targets)} problems")
    with Pool(22) as pool:
        results = pool.map(mine_problem, targets)
    with open(ROOT / "artifacts/cryptarithm_mining_phase6.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(dict(Counter(r["status"] for r in results)))
    ternary = Counter()
    for r in results:
        if r["status"] != "explained":
            continue
        for op in r["ops"]:
            if op in LIB3:
                ternary[op] += 1
    print("ternary ops by problem count:")
    for op, n in ternary.most_common(30):
        print(f"  {op}: {n}")


if __name__ == "__main__":
    main()
