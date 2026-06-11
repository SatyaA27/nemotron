#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path


def version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return getattr(mod, "__version__", "unknown")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--trainer-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--wheelhouse", type=Path, default=Path("/kaggle/input/datasets/satyasrinivasanandh/nemotron-vllm-wheelhouse/vllm_wheelhouse"))
    p.add_argument("--base-model", type=Path)
    p.add_argument("--baseline-adapter", type=Path)
    p.add_argument("--skip-imports", action="store_true")
    return p.parse_args()


def require(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def main() -> int:
    args = parse_args()
    required = [
        "scripts/bootstrap_kaggle_env.sh",
        "scripts/preflight_kaggle.py",
        "scripts/apply_kaggle_compat_patches.py",
        "scripts/run_rollout_step.py",
        "scripts/run_training_step.py",
        "scripts/run_rl_loop.py",
        "scripts/build_submission.py",
        "scripts/test_packaging_smoke.py",
        "scripts/test_rollout_smoke.py",
        "scripts/test_training_smoke.py",
        "requirements-kaggle-offline.txt",
        "README_KAGGLE.md",
        "corpus.jsonl",
        "problems.jsonl",
    ]
    for rel in required:
        require(args.trainer_root / rel, rel)
    if args.base_model:
        require(args.base_model, "base model")
    if args.baseline_adapter:
        require(args.baseline_adapter, "baseline adapter")
    require(args.wheelhouse, "offline vLLM wheelhouse")

    env = {
        "python": sys.version.split()[0],
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "LD_LIBRARY_PATH_has_nvidia": "nvidia" in os.environ.get("LD_LIBRARY_PATH", ""),
    }
    packages = {}
    if not args.skip_imports:
        for name in ["torch", "transformers", "peft", "bitsandbytes", "vllm", "safetensors"]:
            packages[name] = version(name)
    print(json.dumps({"env": env, "packages": packages}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
