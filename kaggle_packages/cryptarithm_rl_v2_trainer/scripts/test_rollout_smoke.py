#!/usr/bin/env python3
from __future__ import annotations

from rl_common import RolloutRecord, extract_answer, score_and_advantage


def main() -> int:
    assert extract_answer("work \\boxed{ABC=123}") == "ABC=123"
    records = [
        RolloutRecord("a", "cryptarithm_deduce", "p", "\\boxed{123}", [1], [2], [1, 2], [-0.1], "123", "", 0.0, 0.0),
        RolloutRecord("b", "cryptarithm_deduce", "p", "\\boxed{999}", [1], [3], [1, 3], [-0.2], "123", "", 0.0, 0.0),
        RolloutRecord("c", "cryptarithm_guess", "p", "\\boxed{7}", [1], [4], [1, 4], [-0.3], "7", "", 0.0, 0.0),
        RolloutRecord("d", "cryptarithm_guess", "p", "\\boxed{8}", [1], [5], [1, 5], [-0.4], "7", "", 0.0, 0.0),
    ]
    metrics = score_and_advantage(records, fail_on_zero=True)
    assert metrics["nonzero_advantages"] == 4
    assert metrics["n_correct"] == 2
    print("OK rollout smoke:", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
