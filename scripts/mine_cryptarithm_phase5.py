"""Phase 5: answer-anchored discovery on the 96 anchored-fail problems.

Wider formula library than v2, plus parse variants:
- leading '+' in an output may be an explicit positive sign
Reports ops appearing in solutions per problem.

Usage:
    uv run python3 scripts/mine_cryptarithm_phase5.py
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

V2_OPS = {
    "add", "add+1", "add-1", "sub", "rsub", "abs_sub", "neg_abs", "maxmod",
    "amodb", "bmoda", "gcd", "lcm", "mul", "mul+1", "mul-1",
    "concat", "rconcat", "concat_nopad", "rconcat_nopad",
}


def _lib():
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
    for k in (-3, -2, -1, 1, 2, 3):
        lib[f"add{k:+d}"] = lambda a, b, k=k: a + b + k
        lib[f"mul{k:+d}"] = lambda a, b, k=k: a * b + k
    for k in (-2, -1, 1, 2):
        lib[f"sub{k:+d}"] = lambda a, b, k=k: a - b + k
        lib[f"rsub{k:+d}"] = lambda a, b, k=k: b - a + k
        lib[f"abs_sub{k:+d}"] = lambda a, b, k=k: abs(a - b) + k
    lib["neg_abs+1"] = lambda a, b: -abs(a - b) + 1
    lib["neg_abs-1"] = lambda a, b: -abs(a - b) - 1
    lib["xor"] = lambda a, b: a ^ b
    lib["and"] = lambda a, b: a & b
    lib["or"] = lambda a, b: a | b
    lib["digit_add"] = lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a + b) % 10
    lib["digit_mul"] = lambda a, b: ((a // 10 * (b // 10)) % 10) * 10 + (a % 10 * (b % 10)) % 10
    lib["digit_absdiff"] = lambda a, b: abs(a // 10 - b // 10) * 10 + abs(a % 10 - b % 10)
    lib["addmod100"] = lambda a, b: (a + b) % 100
    lib["mulmod100"] = lambda a, b: (a * b) % 100
    lib["avg_floor"] = lambda a, b: (a + b) // 2
    lib["a+2b"] = lambda a, b: a + 2 * b
    lib["2a+b"] = lambda a, b: 2 * a + b
    lib["2(a+b)"] = lambda a, b: 2 * (a + b)
    lib["adivb"] = lambda a, b: a // b if b else None
    lib["bdiva"] = lambda a, b: b // a if a else None
    lib["maxdivmin"] = lambda a, b: max(a, b) // min(a, b) if min(a, b) else None
    lib["sumsq"] = lambda a, b: a * a + b * b
    lib["asq"] = lambda a, b: a * a
    lib["bsq"] = lambda a, b: b * b
    lib["min"] = lambda a, b: min(a, b)
    lib["max"] = lambda a, b: max(a, b)
    lib["sub_swapped_digits"] = lambda a, b: (a % 10 * 10 + a // 10) - (b % 10 * 10 + b // 10)
    return lib


LIB = _lib()


def fact_candidates(left, right, output, branch_rev, branch_swap):
    variants = [output]
    if output.startswith("+"):
        variants.append(output[1:])  # '+' as explicit positive sign
    out = []
    symbols = list(dict.fromkeys(left + right))
    if branch_rev:
        left, right = left[::-1], right[::-1]
    for variant in variants:
        esign = "-" if variant.startswith("-") else ""
        edigits = variant[1:] if esign else variant
        for digits in permutations(range(10), len(symbols)):
            mapping = dict(zip(symbols, digits))
            a = mapping[left[0]] * 10 + mapping[left[1]]
            b = mapping[right[0]] * 10 + mapping[right[1]]
            for name, fn in LIB.items():
                raw = fn(a, b)
                if raw is None:
                    continue
                s = str(raw)
                sign = "-" if s.startswith("-") else ""
                ds = s[1:] if sign else s
                if branch_swap:
                    ds = ds[::-1]
                if sign != esign or len(ds) != len(edigits):
                    continue
                full = dict(mapping)
                used = set(mapping.values())
                ok = True
                for sym, ch in zip(edigits, ds):
                    d = int(ch)
                    if sym in full:
                        if full[sym] != d:
                            ok = False
                            break
                    elif d in used:
                        ok = False
                        break
                    else:
                        full[sym] = d
                        used.add(d)
                if ok:
                    tag = name if variant is output else f"{name}|+sign"
                    out.append((tag, full))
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
                fact_candidates(left, right, output, branch_rev, branch_swap)
                for left, _, right, output in facts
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
                    solutions.append((dict(ops), branch_rev, branch_swap))
                    return
                fi = order[i]
                opsym = facts[fi][1]
                for name, mp in cands[fi]:
                    base = name.split("|")[0]
                    if opsym in ops and ops[opsym].split("|")[0] != base:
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
    for ops, _, _ in solutions:
        for name in set(v.split("|")[0] for v in ops.values()):
            ops_in_solutions[name] += 1
    plus_sign_used = sum(
        1 for ops, _, _ in solutions if any("|+sign" in v for v in ops.values())
    )
    status = "explained" if solutions else ("timeout" if timed_out else "still_unexplained")
    return {
        "id": pid,
        "status": status,
        "n_solutions": len(solutions),
        "ops": dict(ops_in_solutions),
        "plus_sign_solutions": plus_sign_used,
    }


def main() -> None:
    rows = json.load(open(ROOT / "artifacts/cryptarithm_anchored.json"))
    targets = [r["id"] for r in rows if r["anchored"] == "anchored_fail"]
    print(f"mining {len(targets)} problems")
    with Pool(22) as pool:
        results = pool.map(mine_problem, targets)
    with open(ROOT / "artifacts/cryptarithm_mining_phase5.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(dict(Counter(r["status"] for r in results)))
    novel = Counter()
    for r in results:
        for op in r["ops"]:
            if op not in V2_OPS:
                novel[op] += 1
    print("novel ops by problem count:")
    for op, n in novel.most_common(30):
        print(f"  {op}: {n}")
    print("problems with +sign solutions:", sum(1 for r in results if r["plus_sign_solutions"]))


if __name__ == "__main__":
    main()
