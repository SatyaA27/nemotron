#!/usr/bin/env python3
"""Compatibility entrypoint for the rebuilt cryptarithm RL trainer.

The original prototype kept vLLM rollouts and HF/PEFT training in one process.
This wrapper preserves the historical ``scripts/train_rl.py`` command name but
delegates to the split subprocess architecture:

* rollout-only mode calls ``run_rollout_step.py`` after normalizing the adapter;
* training mode calls ``run_rl_loop.py`` and writes ``/kaggle/working/submission.zip``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from rl_common import normalize_adapter_source, require_free_disk, validate_adapter


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_MODEL = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-adapter", type=Path, required=True)
    p.add_argument(
        "--output-dir", type=Path, default=Path("/kaggle/working/cryptarithm_rl")
    )
    p.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    p.add_argument("--corpus-jsonl", type=Path, default=Path("corpus.jsonl"))
    p.add_argument("--problems-jsonl", type=Path, default=Path("train.csv"))
    p.add_argument(
        "--categories", nargs="+", default=["cryptarithm_deduce", "cryptarithm_guess"]
    )
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--replay-fraction", type=float, default=0.25)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--max-train-seq-length", type=int, default=2048)
    p.add_argument("--max-tokens", type=int, default=7680)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--train-micro-batch-size", type=int, default=1)
    p.add_argument("--max-zero-advantage-retries", type=int, default=5)
    p.add_argument("--keep-last-adapters", type=int, default=1)
    p.add_argument("--seed", type=int, default=20260607)
    p.add_argument("--max-lora-rank", type=int, default=32)
    p.add_argument(
        "--submission-zip", type=Path, default=Path("/kaggle/working/submission.zip")
    )
    p.add_argument("--keep-rollouts", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-zero-advantages", action="store_true")
    p.add_argument("--strict-adapter-validation", action="store_true")
    p.add_argument("--vllm-only", action="store_true")
    p.add_argument("--rollouts-out", type=Path)
    return p.parse_args()


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def rollout_only(args: argparse.Namespace) -> int:
    require_free_disk(args.output_dir, context="rollout-only adapter normalization")
    adapter_dir = normalize_adapter_source(
        args.baseline_adapter, args.output_dir / "normalized_adapter"
    )
    validate_adapter(adapter_dir, max_rank=args.max_lora_rank)
    rollout_dir = args.output_dir / "rollout"
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "run_rollout_step.py"),
        "--base-model",
        str(args.base_model),
        "--adapter-dir",
        str(adapter_dir),
        "--corpus-jsonl",
        str(args.corpus_jsonl),
        "--problems-jsonl",
        str(args.problems_jsonl),
        "--categories",
        *args.categories,
        "--output-dir",
        str(rollout_dir),
        "--step",
        "0",
        "--batch-size",
        str(args.batch_size),
        "--replay-fraction",
        str(args.replay_fraction),
        "--seed",
        str(args.seed),
        "--max-seq-length",
        str(args.max_seq_length),
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-zero-advantage-retries",
        str(args.max_zero_advantage_retries),
        "--max-lora-rank",
        str(args.max_lora_rank),
    ]
    if args.allow_zero_advantages:
        cmd.append("--allow-zero-advantages")
    run(cmd)
    if args.rollouts_out:
        args.rollouts_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rollout_dir / "rollouts.jsonl", args.rollouts_out)
    return 0


def train_loop(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "run_rl_loop.py"),
        "--base-model",
        str(args.base_model),
        "--baseline-adapter",
        str(args.baseline_adapter),
        "--run-dir",
        str(args.output_dir),
        "--corpus-jsonl",
        str(args.corpus_jsonl),
        "--problems-jsonl",
        str(args.problems_jsonl),
        "--categories",
        *args.categories,
        "--steps",
        str(args.steps),
        "--batch-size",
        str(args.batch_size),
        "--replay-fraction",
        str(args.replay_fraction),
        "--learning-rate",
        str(args.learning_rate),
        "--max-seq-length",
        str(args.max_seq_length),
        "--max-train-seq-length",
        str(args.max_train_seq_length),
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--train-micro-batch-size",
        str(args.train_micro_batch_size),
        "--max-zero-advantage-retries",
        str(args.max_zero_advantage_retries),
        "--keep-last-adapters",
        str(args.keep_last_adapters),
        "--seed",
        str(args.seed),
        "--max-lora-rank",
        str(args.max_lora_rank),
        "--submission-zip",
        str(args.submission_zip),
    ]
    if args.keep_rollouts:
        cmd.append("--keep-rollouts")
    if args.resume:
        cmd.append("--resume")
    if args.force:
        cmd.append("--force")
    if args.allow_zero_advantages:
        cmd.append("--allow-zero-advantages")
    run(cmd)
    return 0


def main() -> int:
    args = parse_args()
    if args.vllm_only:
        return rollout_only(args)
    return train_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
