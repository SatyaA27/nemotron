from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_train_bit_rl.py"
SPEC = importlib.util.spec_from_file_location("kaggle_train_bit_rl", SCRIPT_PATH)
bit_rl = importlib.util.module_from_spec(SPEC)
sys.modules["kaggle_train_bit_rl"] = bit_rl
assert SPEC.loader is not None
SPEC.loader.exec_module(bit_rl)


def zero_config(**overrides):
    values = {
        "format_reward": 0.0,
        "valid_box_reward": 0.0,
        "same_length_reward": 0.0,
        "hamming_reward_coef": 0.0,
        "intermediate_check_reward": 0.0,
        "self_correction_reward": 0.0,
        "multiple_box_penalty": 0.0,
        "invalid_bitstring_penalty": 0.0,
        "loop_penalty": 0.0,
        "contradiction_penalty": 0.0,
    }
    values.update(overrides)
    return bit_rl.RewardConfig(**values)


def score(text: str, gold: str = "1010", **overrides):
    return bit_rl.score_completion(text, gold, config=zero_config(**overrides))


class FakeChatTokenizer:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if self.fail:
            raise RuntimeError("template unavailable")
        return "<chat>" + messages[0]["content"] + "<gen>"


def test_build_rl_prompt_matches_eval_chat_template():
    tokenizer = FakeChatTokenizer()
    wrapped = bit_rl.build_rl_prompt("What is NOT 1010?", tokenizer)
    assert wrapped == (
        "<chat>What is NOT 1010?"
        + bit_rl.COMPETITION_INSTRUCTION
        + "<gen>"
    )
    assert tokenizer.calls == [
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is NOT 1010?" + bit_rl.COMPETITION_INSTRUCTION,
                }
            ],
            "kwargs": {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": True,
            },
        }
    ]


def test_build_rl_prompt_falls_back_to_user_content_on_template_failure():
    tokenizer = FakeChatTokenizer(fail=True)
    wrapped = bit_rl.build_rl_prompt("What is NOT 1010?", tokenizer)
    assert wrapped == "What is NOT 1010?" + bit_rl.COMPETITION_INSTRUCTION


def test_build_prompt_set_keeps_raw_and_wrapped_prompt(tmp_path):
    index = tmp_path / "corpus.jsonl"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    row = {
        "problem_id": "p1",
        "segment": "synthetic.jsonl",
        "category": "bit_manipulation",
        "answer": "0101",
        "prompt": "What is NOT 1010?",
        "included": True,
    }
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    prompts, diagnostics = bit_rl.build_prompt_set(
        corpus_index=index,
        corpus_dir=corpus_dir,
        tokenizer=FakeChatTokenizer(),
    )
    assert diagnostics["total_prompts"] == 1
    assert prompts[0].raw_prompt == "What is NOT 1010?"
    assert prompts[0].user_content == "What is NOT 1010?" + bit_rl.COMPETITION_INSTRUCTION
    assert prompts[0].wrapped_prompt == (
        "<chat>What is NOT 1010?"
        + bit_rl.COMPETITION_INSTRUCTION
        + "<gen>"
    )
    assert prompts[0].prompt == prompts[0].wrapped_prompt


def test_reward_debug_payload_contains_evaluator_fields():
    record = bit_rl.RolloutRecord(
        problem_id="p1",
        raw_prompt="raw",
        user_content="user",
        wrapped_prompt="wrapped",
        answer="1010",
        completion=r"response \boxed{1010}",
        prompt_token_ids=[1, 2],
        completion_token_ids=[3, 4],
        reward=1.0,
        advantage=0.0,
        pred="1010",
        has_box=True,
        multiple_box=False,
        exact=True,
        no_box=False,
        invalid_bitstring=False,
        partial_reward=False,
        hamming_similarity=None,
        reward_debug={},
    )
    payload = bit_rl.reward_debug_payload(record=record, step=0, sample_index=0)
    assert payload["raw_prompt"] == "raw"
    assert payload["user_content"] == "user"
    assert payload["wrapped_prompt"] == "wrapped"
    assert payload["chat_prompt"] == "wrapped"
    assert payload["response"] == r"response \boxed{1010}"
    assert payload["extracted_box"] == "1010"
    assert payload["gold"] == "1010"
    assert payload["exact_correct"] is True
    assert payload["reward"] == 1.0
    assert payload["no_box"] is False


def test_exact_answer_reward_is_one():
    result = bit_rl.score_completion(r"final \boxed{1010}", "1010")
    assert result.reward == 1.0
    assert result.base_exact_reward == 1.0


def test_wrong_same_length_answer_gets_capped_partial_reward():
    result = score(
        r"final \boxed{1011}",
        valid_box_reward=0.20,
        same_length_reward=0.20,
        hamming_reward_coef=1.0,
    )
    assert result.hamming_similarity == 0.75
    assert result.total_reward_before_cap > bit_rl.WRONG_REWARD_CAP
    assert result.reward == bit_rl.WRONG_REWARD_CAP


def test_wrong_length_answer_gets_no_hamming_reward():
    result = score(r"final \boxed{101}", hamming_reward_coef=1.0)
    assert result.hamming_similarity is None
    assert result.hamming_reward == 0.0
    assert result.reward == 0.0


def test_no_box_gets_zero_even_with_format_reward():
    result = score("final answer is 1010", format_reward=0.25)
    assert result.no_box is True
    assert result.reward == 0.0


def test_no_box_gets_zero_even_with_intermediate_reward():
    result = bit_rl.score_completion(
        "NOT 1010 = 0101 but I forgot to box it",
        "0101",
        prompt="Compute NOT of 1010.",
        config=zero_config(intermediate_check_reward=0.10),
    )
    assert result.no_box is True
    assert result.intermediate_reward == 0.10
    assert result.reward == 0.0


def test_multiple_boxes_penalty_applies():
    result = score(
        r"try \boxed{0000} later \boxed{1111}",
        valid_box_reward=0.10,
        same_length_reward=0.10,
        multiple_box_penalty=0.05,
    )
    assert result.penalties["multiple_box_penalty"] == 0.05
    assert result.reward == pytest.approx(0.15)


def test_invalid_bitstring_penalty_applies():
    result = score(
        r"final \boxed{10A0}",
        format_reward=0.20,
        invalid_bitstring_penalty=0.10,
    )
    assert result.invalid_bitstring is True
    assert result.penalties["invalid_bitstring_penalty"] == 0.10
    assert result.reward == 0.0


def test_wrong_total_reward_is_capped_at_point_35():
    result = score(
        r"final \boxed{1011}",
        valid_box_reward=0.20,
        same_length_reward=0.20,
        hamming_reward_coef=2.0,
        intermediate_check_reward=0.20,
    )
    assert result.exact is False
    assert result.reward == 0.35


def test_exact_answer_is_not_capped_or_penalized_below_one():
    result = score(
        r"bad \boxed{0000} final \boxed{1010}",
        multiple_box_penalty=0.90,
        contradiction_penalty=0.90,
    )
    assert result.exact is True
    assert result.reward == 1.0


def test_self_correction_can_add_tiny_exact_bonus():
    result = score(
        r"first \boxed{0000} correction \boxed{1010}",
        self_correction_reward=0.05,
        multiple_box_penalty=0.0,
        contradiction_penalty=0.0,
    )
    assert result.exact is True
    assert result.reward == 1.05


def test_intermediate_check_rewards_known_deterministic_operation_only():
    result = bit_rl.score_completion(
        r"NOT 1010 = 0101, but final \boxed{0100}",
        "0101",
        prompt="Compute NOT of 1010.",
        config=zero_config(intermediate_check_reward=0.10),
    )
    assert result.exact is False
    assert result.operation_family == "not"
    assert result.intermediate_reward == 0.10
    assert result.reward == 0.10


def test_analyze_trace_files_reports_failure_rates(tmp_path):
    trace = tmp_path / "traces.jsonl"
    rows = [
        {"problem_id": "a", "prompt": "Compute NOT of 1010", "answer": "0101", "completion": r"\boxed{0101}"},
        {"problem_id": "b", "prompt": "Compute NOT of 1010", "answer": "0101", "completion": "no box"},
        {"problem_id": "c", "prompt": "Compute NOT of 1010", "answer": "0101", "completion": r"\boxed{010}"},
    ]
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = bit_rl.analyze_trace_files([trace], zero_config())
    assert report["total_rows"] == 3
    assert report["counts"]["exact"] == 1
    assert report["counts"]["no_box"] == 1
    assert report["counts"]["wrong_length"] == 1
