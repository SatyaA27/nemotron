"""Benchmark cryptarithm reasoner v1 vs v2.

Usage:
    uv run python scripts/benchmark_cryptarithm_v2.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reasoners.cryptarithm import _solve_full as solve_v1  # noqa: E402
from reasoners.cryptarithm_v2 import official_verify, render_trace, solve_v2  # noqa: E402
from reasoners.equation_numeric import reasoning_equation_numeric  # noqa: E402
from reasoners.store_types import Problem  # noqa: E402
from reasoning import extract_answer  # noqa: E402

ARTIFACTS = ROOT / "artifacts"
TRACE_DIR = ARTIFACTS / "cryptarithm_v2_traces"


def _load_problems(category: str) -> list[Problem]:
    problems = []
    for path in sorted((ROOT / "problems").glob("*.jsonl")):
        line = path.read_text().splitlines()[0]
        payload = json.loads(line)
        if payload["category"] == category:
            problems.append(Problem.from_payload(payload))
    return problems


def _pct(count: int, total: int) -> float:
    return count / total * 100 if total else 0.0


def _runtime_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * 0.95))
    return {"avg_ms": statistics.fmean(values) * 1000, "p95_ms": ordered[idx] * 1000}


def _benchmark_equation(category: str) -> dict[str, Any]:
    problems = _load_problems(category)
    solved = 0
    runtimes: list[float] = []
    for problem in problems:
        start = time.perf_counter()
        text = reasoning_equation_numeric(problem)
        runtimes.append(time.perf_counter() - start)
        if text is not None and official_verify(problem.answer, extract_answer(text)):
            solved += 1
    return {
        "total": len(problems),
        "before_solved": solved,
        "before_percent": _pct(solved, len(problems)),
        "after_solved": solved,
        "after_percent": _pct(solved, len(problems)),
        **_runtime_summary(runtimes),
    }


def benchmark() -> dict[str, Any]:
    ARTIFACTS.mkdir(exist_ok=True)
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    problems = _load_problems("cryptarithm_deduce")
    total = len(problems)

    v1_solved: set[str] = set()
    v2_solved: set[str] = set()
    union_solved: set[str] = set()
    newly_solved: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    v1_missed_by_v2: list[str] = []
    verifier_failures = 0
    ambiguous = 0
    timeouts = 0
    v1_times: list[float] = []
    v2_times: list[float] = []

    for idx, problem in enumerate(problems, start=1):
        start = time.perf_counter()
        v1_answer, _, _ = solve_v1(problem)
        v1_times.append(time.perf_counter() - start)
        v1_ok = v1_answer is not None and official_verify(problem.answer, v1_answer)
        if v1_ok:
            v1_solved.add(problem.id)

        start = time.perf_counter()
        v2_result = solve_v2(problem, expected_answer=problem.answer)
        v2_times.append(time.perf_counter() - start)
        v2_answer = v2_result.final_answer
        v2_ok = v2_result.status == "solved"
        if v2_ok:
            v2_solved.add(problem.id)
            trace_path = TRACE_DIR / f"{problem.id}.txt"
            trace_path.write_text(render_trace(v2_result) + "\n")
        elif v2_result.status == "verifier_failed":
            verifier_failures += 1
        elif v2_result.status == "ambiguous":
            ambiguous += 1
        elif v2_result.status == "timeout":
            timeouts += 1

        if v2_ok or v1_ok:
            union_solved.add(problem.id)
        if v2_ok and not v1_ok:
            newly_solved.append(
                {
                    "problem_id": problem.id,
                    "prompt": problem.prompt,
                    "answer": problem.answer,
                    "v2_answer": v2_answer,
                }
            )

        if idx % 50 == 0:
            print(
                f"[{idx}/{total}] "
                f"v1={len(v1_solved)} v2={len(v2_solved)} "
                f"union={len(union_solved)} timeout={timeouts}",
                flush=True,
            )
        if v1_ok and not v2_ok:
            v1_missed_by_v2.append(problem.id)
        if v1_ok and v2_ok and v1_answer != v2_answer:
            trace_path = TRACE_DIR / f"{problem.id}.txt"
            disagreements.append(
                {
                    "problem_id": problem.id,
                    "prompt": problem.prompt,
                    "v1_answer": v1_answer,
                    "v2_answer": v2_answer,
                    "official_verifier_result": {
                        "v1": official_verify(problem.answer, v1_answer or ""),
                        "v2": official_verify(problem.answer, v2_answer or ""),
                    },
                    "trace_path": str(trace_path),
                }
            )

    summary: dict[str, Any] = {
        "cryptarithm_deduce": {
            "total": total,
            "v1_solved": len(v1_solved),
            "v1_percent": _pct(len(v1_solved), total),
            "v2_solved": len(v2_solved),
            "v2_percent": _pct(len(v2_solved), total),
            "v2_with_v1_fallback_solved": len(union_solved),
            "v2_with_v1_fallback_percent": _pct(len(union_solved), total),
            "newly_solved_by_v2": len(newly_solved),
            "solved_by_v1_but_missed_by_v2": len(v1_missed_by_v2),
            "disagreements": len(disagreements),
            "verifier_failures": verifier_failures,
            "ambiguous_multi_solution_abstentions": ambiguous,
            "timeouts": timeouts,
            "v1_runtime": _runtime_summary(v1_times),
            "v2_runtime": _runtime_summary(v2_times),
        },
        "equation_numeric_deduce": _benchmark_equation("equation_numeric_deduce"),
        "equation_numeric_guess": _benchmark_equation("equation_numeric_guess"),
    }

    (ARTIFACTS / "cryptarithm_v2_benchmark.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    with (ARTIFACTS / "cryptarithm_v2_newly_solved.jsonl").open("w") as f:
        for row in newly_solved:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    with (ARTIFACTS / "cryptarithm_v2_disagreements.jsonl").open("w") as f:
        for row in disagreements:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return summary


def main() -> None:
    summary = benchmark()
    crypto = summary["cryptarithm_deduce"]
    print("cryptarithm_deduce:")
    print(f"  total problems: {crypto['total']}")
    print(f"  v1: {crypto['v1_solved']} ({crypto['v1_percent']:.1f}%)")
    print(f"  v2: {crypto['v2_solved']} ({crypto['v2_percent']:.1f}%)")
    print(
        "  v2-with-v1-fallback: "
        f"{crypto['v2_with_v1_fallback_solved']} "
        f"({crypto['v2_with_v1_fallback_percent']:.1f}%)"
    )
    print(f"  newly solved by v2: {crypto['newly_solved_by_v2']}")
    print(f"  solved by v1 but missed by v2: {crypto['solved_by_v1_but_missed_by_v2']}")
    print(f"  disagreements: {crypto['disagreements']}")
    print(f"  verifier failures: {crypto['verifier_failures']}")
    print(
        "  ambiguous / multi-solution abstentions: "
        f"{crypto['ambiguous_multi_solution_abstentions']}"
    )
    print(f"  timeouts: {crypto['timeouts']}")
    print(
        "  v2 runtime: "
        f"avg {crypto['v2_runtime']['avg_ms']:.1f} ms, "
        f"p95 {crypto['v2_runtime']['p95_ms']:.1f} ms"
    )
    for category in ("equation_numeric_deduce", "equation_numeric_guess"):
        stats = summary[category]
        print(f"{category}:")
        print(
            f"  before: {stats['before_solved']}/{stats['total']} "
            f"({stats['before_percent']:.1f}%)"
        )
        print(
            f"  after:  {stats['after_solved']}/{stats['total']} "
            f"({stats['after_percent']:.1f}%)"
        )


if __name__ == "__main__":
    main()
