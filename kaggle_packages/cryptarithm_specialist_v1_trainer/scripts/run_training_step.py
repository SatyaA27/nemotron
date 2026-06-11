#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import warnings
from pathlib import Path

from rl_common import (
    RolloutRecord,
    add_common_args,
    audit_loaded_lora_keys,
    adapter_checksum,
    disk_usage,
    gpu_memory,
    json_dump,
    read_jsonl,
    require_free_disk,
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
    p.add_argument("--max-train-seqs", type=int, default=0)
    p.add_argument("--train-micro-batch-size", type=int, default=1)
    p.add_argument("--max-train-seq-length", type=int, default=0)
    return p.parse_args()


def load_rollouts(path: Path) -> list[RolloutRecord]:
    return [RolloutRecord(**row) for row in read_jsonl(path)]


def microbatches(items: list[dict], size: int) -> list[list[dict]]:
    if size < 1:
        raise ValueError("--train-micro-batch-size must be >= 1")
    return [items[i : i + size] for i in range(0, len(items), size)]


def prepare_train_example(r: RolloutRecord, *, max_length: int) -> tuple[dict, dict]:
    if len(r.old_logps) != len(r.completion_token_ids):
        raise ValueError(
            f"old_logps length mismatch for {r.problem_id}: "
            f"{len(r.old_logps)} vs {len(r.completion_token_ids)}"
        )
    prompt_ids = list(r.prompt_token_ids)
    completion_ids = list(r.completion_token_ids)
    old_logps = list(r.old_logps)
    original_len = len(prompt_ids) + len(completion_ids)
    truncated = False
    dropped_prompt_tokens = 0
    dropped_completion_tokens = 0

    if max_length > 0 and original_len > max_length:
        truncated = True
        if len(completion_ids) >= max_length:
            dropped_completion_tokens = len(completion_ids) - max_length
            prompt_ids = []
            completion_ids = completion_ids[-max_length:]
            old_logps = old_logps[-max_length:]
        else:
            keep_prompt = max_length - len(completion_ids)
            dropped_prompt_tokens = max(0, len(prompt_ids) - keep_prompt)
            prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt > 0 else []

    input_ids = prompt_ids + completion_ids
    labels = [-100] * len(prompt_ids) + completion_ids
    info = {
        "problem_id": r.problem_id,
        "original_tokens": original_len,
        "trained_tokens": len(input_ids),
        "completion_tokens": len(completion_ids),
        "truncated": truncated,
        "dropped_prompt_tokens": dropped_prompt_tokens,
        "dropped_completion_tokens": dropped_completion_tokens,
    }
    return {
        "record": r,
        "input_ids": input_ids,
        "labels": labels,
        "old_logps": old_logps,
    }, info


def main() -> int:
    args = parse_args()
    t0 = time.time()
    args.output_adapter_dir.parent.mkdir(parents=True, exist_ok=True)
    disk_before = require_free_disk(
        args.output_adapter_dir.parent, context="training step"
    )
    before_info = validate_adapter(args.adapter_dir, max_rank=args.max_lora_rank)
    before_checksum = adapter_checksum(args.adapter_dir)
    all_rollouts = load_rollouts(args.rollouts_in)
    rollouts = all_rollouts
    if args.max_train_seqs and args.max_train_seqs > 0:
        rollouts = all_rollouts[: args.max_train_seqs]
    nonzero_adv = sum(1 for r in rollouts if abs(r.advantage) > 1e-8)
    if nonzero_adv == 0 and not args.allow_zero_advantages:
        raise RuntimeError(
            "No nonzero advantages in rollout file; refusing no-op train step"
        )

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

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model = PeftModel.from_pretrained(
            base, str(args.adapter_dir), is_trainable=True
        )
    peft_warnings = [str(item.message) for item in caught_warnings]
    try:
        adapter_load_audit = audit_loaded_lora_keys(
            args.adapter_dir,
            list(model.state_dict().keys()),
            peft_warnings,
        )
    except RuntimeError as exc:
        message = str(exc)
        payload: dict
        if "; " in message:
            prefix, raw_payload = message.split("; ", 1)
            try:
                payload = json.loads(raw_payload)
                payload["error"] = prefix
            except Exception:
                payload = {"error": message[:1000]}
        else:
            payload = {"error": message[:1000]}
        print(
            json.dumps(
                {"event": "adapter_load_audit_failed", "summary": payload},
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
        raise RuntimeError(
            "Adapter load audit failed; see compact summary above"
        ) from None
    print(
        json.dumps(
            {"adapter_load_audit": adapter_load_audit}, indent=2, sort_keys=True
        ),
        flush=True,
    )
    model.config.use_cache = False
    for name, param in model.named_parameters():
        if "lora_" not in name:
            param.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(trainable, lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-8)

    max_train_len = (
        args.max_train_seq_length
        if args.max_train_seq_length > 0
        else args.max_seq_length
    )
    examples: list[dict] = []
    truncation_log: list[dict] = []
    for r in rollouts:
        example, info = prepare_train_example(r, max_length=max_train_len)
        if len(example["input_ids"]) < 2:
            info["skipped"] = True
            truncation_log.append(info)
            continue
        examples.append(example)
        if info["truncated"]:
            truncation_log.append(info)

    batches = microbatches(examples, args.train_micro_batch_size)
    if not batches:
        raise RuntimeError("No trainable completion tokens in rollout file")
    if truncation_log:
        print(
            json.dumps(
                {
                    "event": "truncation",
                    "max_train_seq_length": max_train_len,
                    "num_truncated_or_skipped": len(truncation_log),
                    "samples": truncation_log[:20],
                },
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )

    opt.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total_completion_tokens = 0
    microbatch_token_counts: list[int] = []
    microbatch_losses: list[float] = []

    for batch in batches:
        batch_objective = None
        batch_tokens = 0
        for ex in batch:
            r = ex["record"]
            ids = torch.tensor([ex["input_ids"]], device=model.device)
            lab = torch.tensor([ex["labels"]], device=model.device)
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
            old = torch.tensor(
                ex["old_logps"][-n_mask:], device=model.device, dtype=token_logp.dtype
            )
            old_vals[mask_bool] = old
            adv = torch.full_like(token_logp, float(r.advantage))
            log_ratio = (token_logp - old_vals.detach()).clamp(-20, 20)
            ratio = torch.exp(log_ratio)
            clipped = torch.clamp(ratio, args.cispo_clip_low, args.cispo_clip_high)
            objective = torch.minimum(ratio * adv, clipped * adv)
            token_objective = (objective * mask).sum()
            batch_objective = (
                token_objective
                if batch_objective is None
                else batch_objective + token_objective
            )
            batch_tokens += n_mask
        if batch_objective is None or batch_tokens == 0:
            microbatch_token_counts.append(0)
            microbatch_losses.append(0.0)
            continue
        micro_loss = -(
            batch_objective / torch.tensor(float(batch_tokens), device=model.device)
        )
        (micro_loss / len(batches)).backward()
        microbatch_token_counts.append(batch_tokens)
        microbatch_losses.append(float(micro_loss.detach().item()))
        total_completion_tokens += batch_tokens

    if total_completion_tokens == 0:
        raise RuntimeError("No trainable completion tokens in rollout file")

    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).detach().item())
    opt.step()
    peak_gpu_memory = gpu_memory()
    if torch.cuda.is_available():
        peak_gpu_memory["peak_allocated_gib"] = round(
            torch.cuda.max_memory_allocated() / 1024**3, 4
        )
        peak_gpu_memory["peak_reserved_gib"] = round(
            torch.cuda.max_memory_reserved() / 1024**3, 4
        )

    require_free_disk(args.output_adapter_dir.parent, context="saving adapter")
    tmp_adapter_dir = args.output_adapter_dir.with_name(
        args.output_adapter_dir.name + ".tmp"
    )
    if tmp_adapter_dir.exists():
        shutil.rmtree(tmp_adapter_dir)
    if args.output_adapter_dir.exists():
        shutil.rmtree(args.output_adapter_dir)
    tmp_adapter_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.save_pretrained(str(tmp_adapter_dir), safe_serialization=True)
        validate_adapter(tmp_adapter_dir, max_rank=args.max_lora_rank)
        after_checksum = adapter_checksum(tmp_adapter_dir)
        if before_checksum == after_checksum and nonzero_adv:
            raise RuntimeError(
                "Adapter checksum did not change after nonzero-advantage update"
            )
        tmp_adapter_dir.rename(args.output_adapter_dir)
    except Exception:
        if tmp_adapter_dir.exists():
            shutil.rmtree(tmp_adapter_dir)
        raise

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
        "adapter_load_audit": adapter_load_audit,
        "adapter_checksum_before": before_checksum,
        "adapter_checksum_after": after_checksum,
        "python_executable": sys.executable,
        "n_rollouts_total": len(all_rollouts),
        "n_rollouts": len(rollouts),
        "train_micro_batch_size": args.train_micro_batch_size,
        "accumulation_microbatches": len(batches),
        "microbatch_token_counts": microbatch_token_counts,
        "max_train_seq_length": max_train_len,
        "truncated_sequences": truncation_log,
        "completion_tokens": total_completion_tokens,
        "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "n_correct": int(sum(rewards)),
        "advantage_min": min(advantages) if advantages else 0.0,
        "advantage_max": max(advantages) if advantages else 0.0,
        "advantage_mean": mean_adv,
        "advantage_std": std_adv,
        "nonzero_advantages": nonzero_adv,
        "loss": sum(microbatch_losses) / len(microbatch_losses)
        if microbatch_losses
        else 0.0,
        "microbatch_losses": microbatch_losses,
        "grad_norm": grad_norm,
        "gpu_memory": peak_gpu_memory,
        "disk_before": disk_before,
        "disk_after_save": disk_usage(args.output_adapter_dir.parent),
    }
    json_dump(args.output_adapter_dir.parent / "training_diagnostics.json", diagnostics)
    print(json.dumps(diagnostics, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
