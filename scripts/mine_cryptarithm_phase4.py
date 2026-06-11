"""Phase 4: answer-anchored extended-op discovery on remaining unsolved problems.

Treats (query -> known answer) as an additional fact, searches a wide formula
library jointly over all facts (global rev/swap branches, injective mapping,
one op per op-symbol), and reports which non-current ops appear in solutions.

Usage:
    uv run python3 scripts/mine_cryptarithm_phase4.py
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

CURRENT_OPS = {
    "add+0", "add+1", "add-1", "sub+0", "rsub+0", "abs_sub+0", "neg_abs",
    "maxmod", "mul+0", "mul+1", "mul-1", "concat", "rconcat",
}


def _lib() -> dict[str, callable]:
    lib: dict[str, callable] = {}
    for k in range(-3, 4):
        lib[f"add{k:+d}"] = lambda a, b, k=k: a + b + k
        lib[f"mul{k:+d}"] = lambda a, b, k=k: a * b + k
    for k in range(-2, 3):
        lib[f"sub{k:+d}"] = lambda a, b, k=k: a - b + k
        lib[f"rsub{k:+d}"] = lambda a, b, k=k: b - a + k
        lib[f"abs_sub{k:+d}"] = lambda a, b, k=k: abs(a - b) + k
    lib["neg_abs"] = lambda a, b: -abs(a - b)
    lib["neg_abs+1"] = lambda a, b: -abs(a - b) + 1
    lib["neg_abs-1"] = lambda a, b: -abs(a - b) - 1
    lib["maxmod"] = lambda a, b: max(a, b) % min(a, b) if min(a, b) else None
    lib["amodb"] = lambda a, b: a % b if b else None
    lib["bmoda"] = lambda a, b: b % a if a else None
    lib["adivb"] = lambda a, b: a // b if b else None
    lib["bdiva"] = lambda a, b: b // a if a else None
    lib["maxdivmin"] = lambda a, b: max(a, b) // min(a, b) if min(a, b) else None
    lib["gcd"] = lambda a, b: math.gcd(a, b)
    lib["lcm"] = lambda a, b: math.lcm(a, b)
    lib["avg_floor"] = lambda a, b: (a + b) // 2
    lib["avg_exact"] = lambda a, b: (a + b) // 2 if (a + b) % 2 == 0 else None
    lib["a+2b"] = lambda a, b: a + 2 * b
    lib["2a+b"] = lambda a, b: 2 * a + b
    lib["2(a+b)"] = lambda a, b: 2 * (a + b)
    lib["addmod100"] = lambda a, b: (a + b) % 100
    lib["mulmod100"] = lambda a, b: (a * b) % 100
    lib["xor"] = lambda a, b: a ^ b
    lib["and"] = lambda a, b: a & b
    lib["or"] = lambda a, b: a | b
    lib["sumsq"] = lambda a, b: a * a + b * b
    lib["digit_add"] = lambda a, b: ((a // 10 + b // 10) % 10) * 10 + (a + b) % 10
    lib["digit_mul"] = lambda a, b: ((a // 10 * (b // 10)) % 10) * 10 + (a % 10 * (b % 10)) % 10
    lib["concat"] = lambda a, b: f"{a:02d}{b:02d}"
    lib["rconcat"] = lambda a, b: f"{b:02d}{a:02d}"
    lib["concat_nopad"] = lambda a, b: f"{a}{b}"
    lib["rconcat_nopad"] = lambda a, b: f"{b}{a}"
    return lib


LIB = _lib()


def fact_candidates(left, right, output, branch_rev, branch_swap):
    """Yield (op_name, mapping) explaining one fact."""
    if branch_rev:
        left, right = left[::-1], right[::-1]
    esign = "-" if output.startswith("-") else ""
    edigits = output[1:] if esign else output
    symbols = list(dict.fromkeys(left + right))
    out = []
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
                out.append((name, full))
    return out


def mine_problem(pid: str, deadline_s: float = 60.0) -> dict:
    t0 = time.perf_counter()
    p = Problem.load_from_json(pid)
    facts = []
    for ex in p.examples:
        inp, out = str(ex.input_value), str(ex.output_value)
        facts.append((inp[:2], inp[2], inp[3:], out))
    q = str(p.question)
    facts.append((q[:2], q[2], q[3:], str(p.answer)))  # answer-anchored

    ops_used: Counter[str] = Counter()
    n_solutions = 0
    for branch_rev in (False, True):
        for branch_swap in (False, True):
            if time.perf_counter() - t0 > deadline_s:
                return {"id": pid, "status": "timeout", "ops": dict(ops_used)}
            cands = []
            for left, opsym, right, output in facts:
                rows = fact_candidates(left, right, output, branch_rev, branch_swap)
                cands.append(rows)
            if any(not rows for rows in cands):
                continue
            order = sorted(range(len(facts)), key=lambda i: len(cands[i]))

            def backtrack(i, mapping, used, ops):
                nonlocal n_solutions
                if time.perf_counter() - t0 > deadline_s or n_solutions >= 200:
                    return
                if i == len(order):
                    n_solutions += 1
                    for name in set(ops.values()):
                        ops_used[name] += 1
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
    status = "explained" if n_solutions else "still_unexplained"
    return {"id": pid, "status": status, "n_solutions": n_solutions, "ops": dict(ops_used)}


def main() -> None:
    rows = [
        json.loads(line)
        for line in open(ROOT / "artifacts/cryptarithm_mining_phase1.jsonl")
    ]
    targets = [
        r["id"]
        for r in rows
        if r["status"] in ("unsolved", "verifier_failed") and not r["unseen_answer"]
    ]
    print(f"mining {len(targets)} problems")
    with Pool(22) as pool:
        results = pool.map(mine_problem, targets)
    with open(ROOT / "artifacts/cryptarithm_mining_phase4.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    status = Counter(r["status"] for r in results)
    print(dict(status))
    new_op_problems: Counter[str] = Counter()
    for r in results:
        novel = {op for op in r["ops"] if op not in CURRENT_OPS}
        # ops that appear in every solution of an explained problem are load-bearing
        for op in novel:
            if r["ops"][op] == r.get("n_solutions"):
                new_op_problems[f"{op} (always)"] += 1
            else:
                new_op_problems[f"{op} (sometimes)"] += 1
    for op, n in new_op_problems.most_common(40):
        print(f"{op}: {n} problems")


if __name__ == "__main__":
    main()
