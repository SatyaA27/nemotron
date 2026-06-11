#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

from rl_common import (
    RolloutRecord,
    add_common_args,
    adapter_checksum,
    gpu_memory,
    json_dump,
    read_jsonl,
    validate_adapter,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--rollouts-in", type=Path, required=True)
    p.add_argument("--output-adapter-dir", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--cispo-clip-low", type=float, default=0.8)
    p.add_argument("--cispo-clip-high", type=float, default=1.2)
    p.add_argument("--allow-zero-advantages", action="store_true")
    p.add_argument("--max-train-seqs", type=int, default=8)
    return p.parse_args()


def load_rollouts(path: Path) -> list[RolloutRecord]:
    return [RolloutRecord(**row) for row in read_jsonl(path)]


def main() -> int:
    args = parse_args()
    t0 = time.time()
    before_info = validate_adapter(args.adapter_dir, max_rank=args.max_lora_rank)
    before_checksum = adapter_checksum(args.adapter_dir)
    rollouts = load_rollouts(args.rollouts_in)[: args.max_train_seqs]
    nonzero_adv = sum(1 for r in rollouts if abs(r.advantage) > 1e-8)
    if nonzero_adv == 0 and not args.allow_zero_advantages:
        raise RuntimeError("No nonzero advantages in rollout file; refusing no-op train step")

    import torch
    from peft import PeftModel
    from torch.optim import AdamW
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.base_model),
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base = AutoModelForCausalLM.from_pretrained(
            str(args.base_model),
            quantization_config=quant,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
        )
    except Exception as exc:
        print(f"4-bit load failed ({exc}); falling back to bf16 auto map", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            str(args.base_model),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
            attn_implementation="eager",
        )
    base.config.use_cache = False
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable()

    model = PeftModel.from_pretrained(base, str(args.adapter_dir), is_trainable=True)
    model.config.use_cache = False
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable, lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-8)

    all_new: list[torch.Tensor] = []
    all_old: list[torch.Tensor] = []
    all_adv: list[torch.Tensor] = []
    all_mask: list[torch.Tensor] = []
    total_completion_tokens = 0

    for r in rollouts:
        if len(r.old_logps) != len(r.completion_token_ids):
            raise ValueError(
                f"old_logps length mismatch for {r.problem_id}: "
                f"{len(r.old_logps)} vs {len(r.completion_token_ids)}"
            )
        input_ids = list(r.token_ids)
        completion_len = len(r.completion_token_ids)
        if len(input_ids) > args.max_seq_length:
            input_ids = input_ids[-args.max_seq_length :]
        n_prompt = max(0, len(input_ids) - completion_len)
        labels = list(input_ids)
        for i in range(n_prompt):
            labels[i] = -100
        ids = torch.tensor([input_ids], device=model.device)
        lab = torch.tensor([labels], device=model.device)
        attn = torch.ones_like(ids)
        out = model(input_ids=ids, attention_mask=attn, labels=None)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = lab[:, 1:].contiguous()
        logp_all = torch.log_softmax(shift_logits.float(), dim=-1)
        mask_bool = shift_labels != -100
        safe_shift_labels = shift_labels.masked_fill(~mask_bool, 0)
        token_logp = logp_all.gather(2, safe_shift_labels.unsqueeze(-1)).squeeze(-1)
        mask = mask_bool.float()
        n_mask = int(mask.sum().item())
        if n_mask == 0:
            continue
        old_vals = torch.zeros_like(token_logp)
        old = torch.tensor(r.old_logps[-n_mask:], device=model.device, dtype=token_logp.dtype)
        old_vals[mask_bool] = old
        adv = torch.full_like(token_logp, float(r.advantage))
        all_new.append(token_logp)
        all_old.append(old_vals.detach())
        all_adv.append(adv)
        all_mask.append(mask)
        total_completion_tokens += n_mask

    if not all_new:
        raise RuntimeError("No trainable completion tokens in rollout file")

    new_logp = torch.cat(all_new, dim=1).squeeze(0)
    old_logp = torch.cat(all_old, dim=1).squeeze(0)
    adv = torch.cat(all_adv, dim=1).squeeze(0)
    mask = torch.cat(all_mask, dim=1).squeeze(0)
    log_ratio = (new_logp - old_logp).clamp(-20, 20)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, args.cispo_clip_low, args.cispo_clip_high)
    objective = torch.minimum(ratio * adv, clipped * adv)
    loss = -((objective * mask).sum() / mask.sum().clamp(min=1.0))

    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().item())
    opt.step()

    if args.output_adapter_dir.exists():
        shutil.rmtree(args.output_adapter_dir)
    args.output_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_adapter_dir), safe_serialization=True)
    after_checksum = adapter_checksum(args.output_adapter_dir)
    if before_checksum == after_checksum and nonzero_adv:
        raise RuntimeError("Adapter checksum did not change after nonzero-advantage update")

    rewards = [r.reward for r in rollouts]
    advantages = [r.advantage for r in rollouts]
    mean_adv = sum(advantages) / len(advantages) if advantages else 0.0
    std_adv = (
        math.sqrt(sum((x - mean_adv) ** 2 for x in advantages) / len(advantages))
        if advantages
        else 0.0
    )
    diagnostics = {
        "step": args.step,
        "elapsed_seconds": round(time.time() - t0, 3),
        "adapter_before": before_info,
        "adapter_checksum_before": before_checksum,
        "adapter_checksum_after": after_checksum,
        "python_executable": sys.executable,
        "n_rollouts": len(rollouts),
        "completion_tokens": total_completion_tokens,
        "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "n_correct": int(sum(rewards)),
        "advantage_min": min(advantages) if advantages else 0.0,
        "advantage_max": max(advantages) if advantages else 0.0,
        "advantage_mean": mean_adv,
        "advantage_std": std_adv,
        "nonzero_advantages": nonzero_adv,
        "loss": float(loss.detach().item()),
        "grad_norm": grad_norm,
        "gpu_memory": gpu_memory(),
    }
    json_dump(args.output_adapter_dir.parent / "training_diagnostics.json", diagnostics)
    print(json.dumps(diagnostics, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
