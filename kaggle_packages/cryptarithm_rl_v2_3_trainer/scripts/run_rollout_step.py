#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from rl_common import (
    RolloutRecord,
    add_common_args,
    adapter_checksum,
    build_prompt,
    env_summary,
    json_dump,
    load_corpus,
    sample_batch,
    score_and_advantage,
    validate_adapter,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--replay-fraction", type=float, default=0.25)
    p.add_argument("--max-tokens", type=int, default=7680)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--allow-zero-advantages", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_info = validate_adapter(args.adapter_dir, max_rank=args.max_lora_rank)

    entries = load_corpus(args.corpus_jsonl, args.problems_jsonl)
    batch = sample_batch(
        entries,
        categories=args.categories,
        batch_size=args.batch_size,
        replay_fraction=args.replay_fraction,
        seed=args.seed,
        step=args.step,
    )

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=str(args.base_model),
        tensor_parallel_size=1,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="auto",
        max_model_len=args.max_seq_length,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=args.max_lora_rank,
        max_loras=1,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    tokenizer = llm.get_tokenizer()
    prompts: list[str] = []
    for entry in batch:
        content = build_prompt(entry.problem_text)
        prompts.append(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        logprobs=1,
    )
    outputs = llm.generate(
        prompts,
        sampling_params=sampling,
        lora_request=LoRARequest("cryptarithm_rl", 1, str(args.adapter_dir)),
    )

    records: list[RolloutRecord] = []
    for entry, prompt, out in zip(batch, prompts, outputs):
        gen = out.outputs[0]
        completion_token_ids = list(gen.token_ids)
        old_logps: list[float] = []
        if gen.logprobs is None:
            raise RuntimeError("vLLM did not return per-token logprobs")
        for tok_id, tok_lp in zip(completion_token_ids, gen.logprobs):
            if not tok_lp:
                raise RuntimeError("Missing token logprob from vLLM output")
            obj = tok_lp.get(tok_id) or next(iter(tok_lp.values()))
            old_logps.append(float(obj.logprob))
        prompt_token_ids = list(out.prompt_token_ids or [])
        records.append(
            RolloutRecord(
                problem_id=entry.problem_id,
                category=entry.category,
                prompt=prompt,
                completion=gen.text,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                token_ids=prompt_token_ids + completion_token_ids,
                old_logps=old_logps,
                answer=entry.answer,
                predicted="",
                reward=0.0,
                advantage=0.0,
            )
        )

    metrics = score_and_advantage(records, fail_on_zero=not args.allow_zero_advantages)
    write_jsonl(args.output_dir / "rollouts.jsonl", [asdict(r) for r in records])
    json_dump(
        args.output_dir / "rollout_diagnostics.json",
        {
            "step": args.step,
            "elapsed_seconds": round(time.time() - t0, 3),
            "adapter": adapter_info,
            "adapter_checksum": adapter_checksum(args.adapter_dir),
            "env": env_summary(),
            "python_executable": sys.executable,
            "metrics": metrics,
        },
    )
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
