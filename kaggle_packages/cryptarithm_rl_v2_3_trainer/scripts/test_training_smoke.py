#!/usr/bin/env python3
from __future__ import annotations


def main() -> int:
    import torch
    from rl_common import RolloutRecord
    from run_training_step import microbatches, prepare_train_example

    logits = torch.randn(1, 4, 7)
    labels = torch.tensor([[5, -100, 3, 1]])
    mask_bool = labels != -100
    safe_labels = labels.masked_fill(~mask_bool, 0)
    gathered = torch.log_softmax(logits, dim=-1).gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)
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
    print("OK training smoke: masked labels are replaced before gather")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
