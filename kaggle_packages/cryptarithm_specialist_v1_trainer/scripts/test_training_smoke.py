#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path


def main() -> int:
    import json
    import torch
    import rl_common
    from rl_common import RolloutRecord
    from run_training_step import microbatches, prepare_train_example

    logits = torch.randn(1, 4, 7)
    labels = torch.tensor([[5, -100, 3, 1]])
    mask_bool = labels != -100
    safe_labels = labels.masked_fill(~mask_bool, 0)
    gathered = (
        torch.log_softmax(logits, dim=-1)
        .gather(2, safe_labels.unsqueeze(-1))
        .squeeze(-1)
    )
    assert gathered.shape == labels.shape
    assert torch.isfinite(gathered[mask_bool]).all()
    record = RolloutRecord(
        problem_id="p",
        category="cryptarithm_deduce",
        prompt="prompt",
        completion="completion",
        prompt_token_ids=[10, 11, 12, 13],
        completion_token_ids=[20, 21, 22],
        token_ids=[10, 11, 12, 13, 20, 21, 22],
        old_logps=[-0.1, -0.2, -0.3],
        answer="x",
        predicted="x",
        reward=1.0,
        advantage=0.5,
    )
    example, info = prepare_train_example(record, max_length=5)
    assert info["truncated"] is True
    assert info["dropped_prompt_tokens"] == 2
    assert example["input_ids"] == [12, 13, 20, 21, 22]
    assert example["labels"] == [-100, -100, 20, 21, 22]
    assert [len(b) for b in microbatches([{}, {}, {}], 1)] == [1, 1, 1]
    original_safetensors_keys = rl_common.safetensors_keys
    try:
        serialized = [
            "base_model.model.backbone.lm_head.lora_A.weight",
            "base_model.model.backbone.lm_head.lora_B.weight",
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
        ]
        loaded = [
            "base_model.model.lm_head.lora_A.default.weight",
            "base_model.model.lm_head.lora_B.default.weight",
            "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight",
        ]
        rl_common.safetensors_keys = lambda path: list(serialized)
        audit = rl_common.audit_loaded_lora_keys(
            Path("/tmp/fake_adapter"),
            loaded,
            ["The model has tied weights and ensure_weight_tying is false."],
        )
        assert audit["missing_lora_keys"] == 0
        assert audit["unexpected_lora_keys"] == 0
        assert audit["raw_missing_lora_keys_before_alias"] == 2
        assert audit["raw_unexpected_lora_keys_before_alias"] == 2
        assert audit["accepted_tied_lm_head_aliases"] == 2

        bad_loaded = loaded[:-1]
        try:
            rl_common.audit_loaded_lora_keys(
                Path("/tmp/fake_adapter"),
                bad_loaded,
                [],
            )
        except RuntimeError as exc:
            payload = json.loads(str(exc).split("; ", 1)[1])
            assert payload["missing_lora_keys"] == 1
            assert len(payload["sample_missing_lora_keys"]) == 1
        else:
            raise AssertionError("genuine missing LoRA key should fail audit")
    finally:
        rl_common.safetensors_keys = original_safetensors_keys
    print("OK training smoke: masked labels are replaced before gather")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
