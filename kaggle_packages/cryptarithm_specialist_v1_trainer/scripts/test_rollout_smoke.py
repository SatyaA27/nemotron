#!/usr/bin/env python3
from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

from rl_common import CorpusEntry, RolloutRecord, extract_answer, score_and_advantage
from run_rollout_step import run_rollout_attempts


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]


def fake_output(text: str):
    return SimpleNamespace(
        prompt_token_ids=[1],
        outputs=[
            SimpleNamespace(
                text=text,
                token_ids=[2],
                logprobs=[{2: SimpleNamespace(logprob=-0.1)}],
            )
        ],
    )


def main() -> int:
    assert extract_answer("work \\boxed{ABC=123}") == "ABC=123"
    records = [
        RolloutRecord(
            "a",
            "cryptarithm_deduce",
            "p",
            "\\boxed{123}",
            [1],
            [2],
            [1, 2],
            [-0.1],
            "123",
            "",
            0.0,
            0.0,
        ),
        RolloutRecord(
            "b",
            "cryptarithm_deduce",
            "p",
            "\\boxed{999}",
            [1],
            [3],
            [1, 3],
            [-0.2],
            "123",
            "",
            0.0,
            0.0,
        ),
        RolloutRecord(
            "c",
            "cryptarithm_guess",
            "p",
            "\\boxed{7}",
            [1],
            [4],
            [1, 4],
            [-0.3],
            "7",
            "",
            0.0,
            0.0,
        ),
        RolloutRecord(
            "d",
            "cryptarithm_guess",
            "p",
            "\\boxed{8}",
            [1],
            [5],
            [1, 5],
            [-0.4],
            "7",
            "",
            0.0,
            0.0,
        ),
    ]
    metrics = score_and_advantage(records, fail_on_zero=True)
    assert metrics["nonzero_advantages"] == 4
    assert metrics["n_correct"] == 2
    calls = {"n": 0}
    entries = [
        CorpusEntry("p0", "synthetic", "cryptarithm_deduce", "A", "problem p0"),
        CorpusEntry("p1", "synthetic", "cryptarithm_deduce", "B", "problem p1"),
    ]
    args = Namespace(
        seed=100,
        step=2,
        categories=["cryptarithm_deduce"],
        batch_size=2,
        replay_fraction=0.0,
        max_zero_advantage_retries=2,
        allow_zero_advantages=False,
    )

    def generate(prompts):
        calls["n"] += 1
        if calls["n"] == 1:
            return [fake_output("\\boxed{wrong}") for _ in prompts]
        return [
            fake_output("\\boxed{A}" if "p0" in prompt else "\\boxed{wrong}")
            for prompt in prompts
        ]

    retry_records, retry_metrics, retry_history = run_rollout_attempts(
        args, entries, FakeTokenizer(), generate
    )
    assert calls["n"] == 2
    assert len(retry_records) == 2
    assert retry_metrics["nonzero_advantages"] > 0
    assert retry_history[0]["nonzero_advantages"] == 0
    assert retry_history[1]["nonzero_advantages"] > 0
    assert retry_history[0]["retry_seed"] == 2100
    assert retry_history[1]["retry_seed"] == 2101
    print("OK rollout smoke:", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
