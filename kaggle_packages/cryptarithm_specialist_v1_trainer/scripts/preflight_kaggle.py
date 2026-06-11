#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from rl_common import disk_usage, find_adapter_dir


def version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return getattr(mod, "__version__", "unknown")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--trainer-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    p.add_argument(
        "--wheelhouse",
        type=Path,
        default=Path(
            "/kaggle/input/datasets/satyasrinivasanandh/nemotron-vllm-mamba-wheelhouse/vllm_wheelhouse"
        ),
    )
    p.add_argument("--base-model", type=Path)
    p.add_argument("--baseline-adapter", type=Path)
    p.add_argument("--skip-imports", action="store_true")
    return p.parse_args()


def require(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")


def validate_adapter_source(path: Path) -> dict:
    require(path, "baseline adapter")
    if path.is_dir():
        adapter = find_adapter_dir(path)
        return {"kind": "directory", "adapter_dir": str(adapter)}
    if path.is_file() and path.suffix.lower() == ".zip":
        members = set()
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                if name.endswith("/"):
                    continue
                members.add(Path(name).name)
        missing = {"adapter_config.json", "adapter_model.safetensors"} - members
        if missing:
            raise FileNotFoundError(
                f"Baseline adapter zip is missing required files: {sorted(missing)}"
            )
        return {"kind": "zip", "path": str(path)}
    raise FileNotFoundError(f"Baseline adapter must be a directory or zip: {path}")


def gpu_preflight() -> dict:
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            f"Could not import torch during GPU preflight: {exc!r}"
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Kaggle GPU is not attached: torch.cuda.is_available() is false. "
            "Attach an RTX GPU accelerator before running this trainer."
        )
    count = torch.cuda.device_count()
    if count < 1:
        raise RuntimeError(
            "Kaggle GPU is not attached: torch.cuda.device_count() < 1. "
            "Attach an RTX GPU accelerator before running this trainer."
        )
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "device_count": count,
        "gpu_name": props.name,
        "cuda_runtime": torch.version.cuda,
        "vram_gib": round(props.total_memory / 1024**3, 3),
        "torch": getattr(torch, "__version__", "unknown"),
    }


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
        "scripts/subprocess_import_preflight.py",
        "scripts/validate_offline_requirements.py",
        "requirements-kaggle-offline.txt",
        "README_KAGGLE.md",
        "corpus.jsonl",
        "problems.jsonl",
        "train.csv",
        "manifest.json",
    ]
    for rel in required:
        require(args.trainer_root / rel, rel)
    if args.base_model:
        require(args.base_model, "base model")
    else:
        raise FileNotFoundError("--base-model is required for Kaggle preflight")
    if args.baseline_adapter:
        adapter_source = validate_adapter_source(args.baseline_adapter)
    else:
        raise FileNotFoundError("--baseline-adapter is required for Kaggle preflight")
    require(args.wheelhouse, "offline vLLM wheelhouse")
    subprocess.run(
        [
            sys.executable,
            str(args.trainer_root / "scripts" / "validate_offline_requirements.py"),
            "--wheelhouse",
            str(args.wheelhouse),
            "--requirements",
            str(args.trainer_root / "requirements-kaggle-offline.txt"),
        ],
        check=True,
    )

    gpu = None
    if not args.skip_imports:
        gpu = gpu_preflight()
    env = {
        "executable": sys.executable,
        "python": sys.version.split()[0],
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "HF_DATASETS_OFFLINE": os.environ.get("HF_DATASETS_OFFLINE"),
        "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "LD_LIBRARY_PATH_has_nvidia": "nvidia" in os.environ.get("LD_LIBRARY_PATH", ""),
        "free_disk": disk_usage(
            Path("/kaggle/working")
            if Path("/kaggle/working").exists()
            else args.trainer_root
        ),
        "python_executable": sys.executable,
        "which_python3": shutil.which("python3"),
    }
    packages = {}
    if not args.skip_imports:
        for name in [
            "torch",
            "transformers",
            "peft",
            "bitsandbytes",
            "vllm",
            "safetensors",
            "mamba_ssm",
            "causal_conv1d",
        ]:
            packages[name] = version(name)
        subprocess.run(
            [
                sys.executable,
                str(args.trainer_root / "scripts" / "subprocess_import_preflight.py"),
            ],
            check=True,
        )
    print(
        json.dumps(
            {
                "env": env,
                "gpu": gpu,
                "packages": packages,
                "paths": {
                    "trainer_root": str(args.trainer_root),
                    "wheelhouse": str(args.wheelhouse),
                    "base_model": str(args.base_model),
                    "baseline_adapter": str(args.baseline_adapter),
                    "baseline_adapter_source": adapter_source,
                },
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
