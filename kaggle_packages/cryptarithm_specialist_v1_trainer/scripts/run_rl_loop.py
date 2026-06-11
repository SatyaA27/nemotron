#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from rl_common import (
    adapter_checksum,
    disk_usage,
    find_adapter_dir,
    json_dump,
    normalize_adapter_source,
    now_ts,
    require_free_disk,
    validate_adapter,
)


SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", type=Path, required=True)
    p.add_argument("--baseline-adapter", type=Path, required=True)
    p.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/kaggle/working/cryptarithm_specialist_v1_rl"),
    )
    p.add_argument("--corpus-jsonl", type=Path, required=True)
    p.add_argument("--problems-jsonl", type=Path, required=True)
    p.add_argument(
        "--categories", nargs="+", default=["cryptarithm_deduce", "cryptarithm_guess"]
    )
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--replay-fraction", type=float, default=0.25)
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=7680)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--max-zero-advantage-retries", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--cispo-clip-low", type=float, default=0.8)
    p.add_argument("--cispo-clip-high", type=float, default=1.2)
    p.add_argument("--train-micro-batch-size", type=int, default=1)
    p.add_argument("--max-train-seq-length", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260607)
    p.add_argument("--max-lora-rank", type=int, default=32)
    p.add_argument(
        "--submission-zip", type=Path, default=Path("/kaggle/working/submission.zip")
    )
    p.add_argument("--keep-last-adapters", type=int, default=1)
    p.add_argument("--keep-rollouts", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-zero-advantages", action="store_true")
    p.add_argument("--skip-submission", action="store_true")
    return p.parse_args()


def run_cmd(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(" ".join(cmd), flush=True)
    print(f"subprocess_python={cmd[0]}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        raise RuntimeError(
            f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}\n"
            f"Log: {log_path}\n" + "\n".join(tail)
        )


def write_state(path: Path, payload: dict) -> None:
    payload = dict(payload)
    payload["updated_at"] = now_ts()
    tmp = path.with_suffix(path.suffix + ".tmp")
    json_dump(tmp, payload)
    tmp.replace(path)


def load_state(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_required_inputs(args: argparse.Namespace) -> None:
    for path, label in (
        (args.base_model, "base model"),
        (args.baseline_adapter, "baseline adapter"),
        (args.corpus_jsonl, "corpus JSONL"),
        (args.problems_jsonl, "prompt source"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")


def assert_learning_signal(step_dir: Path, *, allow_zero_advantages: bool) -> dict:
    rollout_diag = load_json(step_dir / "rollout" / "rollout_diagnostics.json")
    train_diag = load_json(step_dir / "train" / "training_diagnostics.json")
    metrics = rollout_diag.get("metrics", {})
    checks = {
        "n_correct": metrics.get("n_correct", 0),
        "nonzero_advantages": metrics.get("nonzero_advantages", 0),
        "grad_norm": train_diag.get("grad_norm", 0.0),
        "adapter_checksum_before": train_diag.get("adapter_checksum_before"),
        "adapter_checksum_after": train_diag.get("adapter_checksum_after"),
    }
    if allow_zero_advantages:
        return checks
    failures: list[str] = []
    if int(checks["n_correct"]) <= 0:
        failures.append("n_correct <= 0")
    if int(checks["nonzero_advantages"]) <= 0:
        failures.append("nonzero_advantages <= 0")
    if float(checks["grad_norm"]) <= 0:
        failures.append("grad_norm <= 0")
    if checks["adapter_checksum_before"] == checks["adapter_checksum_after"]:
        failures.append("adapter checksum did not change")
    if failures:
        raise RuntimeError(
            "Learning-signal check failed for "
            f"{step_dir}: {', '.join(failures)}; checks={json.dumps(checks, sort_keys=True)}"
        )
    return checks


def cleanup_after_step(
    args: argparse.Namespace, state: dict, step: int, rollout_dir: Path
) -> list[dict]:
    logs: list[dict] = []
    before = disk_usage(args.run_dir)
    logs.append({"event": "cleanup_before", "step": step, "disk": before})
    if not args.keep_rollouts:
        rollout_jsonl = rollout_dir / "rollouts.jsonl"
        if rollout_jsonl.exists():
            rollout_jsonl.unlink()
            logs.append(
                {"event": "deleted_rollouts", "step": step, "path": str(rollout_jsonl)}
            )

    initial_adapter = args.run_dir / "adapters" / "initial" / "adapter"
    if step >= 0 and initial_adapter.exists():
        shutil.rmtree(initial_adapter)
        logs.append(
            {
                "event": "deleted_initial_adapter",
                "step": step,
                "path": str(initial_adapter),
            }
        )

    keep = max(0, args.keep_last_adapters)
    retained = {
        str(Path(item["adapter_dir"]))
        for item in state.get("steps_detail", [])[-keep:]
        if item.get("adapter_dir")
    }
    if state.get("current_adapter_dir"):
        retained.add(str(Path(state["current_adapter_dir"])))
    for item in state.get("steps_detail", [])[: -keep or None]:
        adapter = Path(item.get("adapter_dir", ""))
        if adapter and str(adapter) not in retained and adapter.exists():
            shutil.rmtree(adapter)
            logs.append(
                {"event": "deleted_old_adapter", "step": step, "path": str(adapter)}
            )

    after = disk_usage(args.run_dir)
    logs.append({"event": "cleanup_after", "step": step, "disk": after})
    for row in logs:
        print(json.dumps(row, sort_keys=True), flush=True)
    return logs


def prepare_initial_adapter(
    args: argparse.Namespace, state_path: Path
) -> tuple[Path, int, dict]:
    if state_path.exists() and args.resume:
        state = load_state(state_path)
        adapter = Path(state["current_adapter_dir"])
        validate_adapter(adapter, max_rank=args.max_lora_rank)
        return adapter, int(state["completed_steps"]), state

    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.force:
        raise FileExistsError(
            f"{args.run_dir} already exists. Use --resume or --force."
        )
    if args.run_dir.exists() and args.force:
        shutil.rmtree(args.run_dir)

    require_free_disk(args.run_dir, context="copying initial adapter")
    initial = normalize_adapter_source(
        args.baseline_adapter, args.run_dir / "adapters" / "initial"
    )
    validate_adapter(initial, max_rank=args.max_lora_rank)
    state = {
        "created_at": now_ts(),
        "python_executable": sys.executable,
        "completed_steps": 0,
        "current_adapter_dir": str(initial),
        "current_adapter_checksum": adapter_checksum(initial),
        "base_model": str(args.base_model),
        "baseline_adapter": str(args.baseline_adapter),
        "corpus_jsonl": str(args.corpus_jsonl),
        "problems_jsonl": str(args.problems_jsonl),
        "categories": args.categories,
        "hyperparameters": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "replay_fraction": args.replay_fraction,
            "max_seq_length": args.max_seq_length,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_num_seqs": args.max_num_seqs,
            "max_zero_advantage_retries": args.max_zero_advantage_retries,
            "learning_rate": args.learning_rate,
            "cispo_clip_low": args.cispo_clip_low,
            "cispo_clip_high": args.cispo_clip_high,
            "train_micro_batch_size": args.train_micro_batch_size,
            "max_train_seq_length": args.max_train_seq_length,
            "seed": args.seed,
            "max_lora_rank": args.max_lora_rank,
            "keep_last_adapters": args.keep_last_adapters,
            "keep_rollouts": args.keep_rollouts,
        },
        "steps_detail": [],
    }
    write_state(state_path, state)
    return initial, 0, state


def common_args(args: argparse.Namespace) -> list[str]:
    return [
        "--base-model",
        str(args.base_model),
        "--corpus-jsonl",
        str(args.corpus_jsonl),
        "--problems-jsonl",
        str(args.problems_jsonl),
        "--categories",
        *args.categories,
        "--seed",
        str(args.seed),
        "--max-seq-length",
        str(args.max_seq_length),
        "--max-lora-rank",
        str(args.max_lora_rank),
    ]


def main() -> int:
    args = parse_args()
    validate_required_inputs(args)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.run_dir / "state.json"
    current_adapter, completed, state = prepare_initial_adapter(args, state_path)
    run_cmd(
        [sys.executable, str(SCRIPT_DIR / "subprocess_import_preflight.py")],
        args.run_dir / "subprocess_import_preflight.log",
    )

    for step in range(completed, args.steps):
        step_dir = args.run_dir / "steps" / f"step_{step:03d}"
        rollout_dir = step_dir / "rollout"
        train_dir = step_dir / "train"
        train_adapter = train_dir / "adapter"

        require_free_disk(args.run_dir, context=f"step {step} rollout")
        rollout_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "run_rollout_step.py"),
            *common_args(args),
            "--adapter-dir",
            str(current_adapter),
            "--output-dir",
            str(rollout_dir),
            "--step",
            str(step),
            "--batch-size",
            str(args.batch_size),
            "--replay-fraction",
            str(args.replay_fraction),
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
        ]
        if args.allow_zero_advantages:
            rollout_cmd.append("--allow-zero-advantages")
        run_cmd(rollout_cmd, step_dir / "rollout.log")

        require_free_disk(args.run_dir, context=f"step {step} training")
        train_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "run_training_step.py"),
            *common_args(args),
            "--adapter-dir",
            str(current_adapter),
            "--rollouts-in",
            str(rollout_dir / "rollouts.jsonl"),
            "--output-adapter-dir",
            str(train_adapter),
            "--step",
            str(step),
            "--learning-rate",
            str(args.learning_rate),
            "--cispo-clip-low",
            str(args.cispo_clip_low),
            "--cispo-clip-high",
            str(args.cispo_clip_high),
            "--max-train-seqs",
            str(args.batch_size),
            "--train-micro-batch-size",
            str(args.train_micro_batch_size),
        ]
        if args.max_train_seq_length > 0:
            train_cmd.extend(["--max-train-seq-length", str(args.max_train_seq_length)])
        if args.allow_zero_advantages:
            train_cmd.append("--allow-zero-advantages")
        run_cmd(train_cmd, step_dir / "training.log")

        validate_adapter(train_adapter, max_rank=args.max_lora_rank)
        current_adapter = find_adapter_dir(train_adapter)
        learning_signal = assert_learning_signal(
            step_dir,
            allow_zero_advantages=args.allow_zero_advantages,
        )
        step_detail = {
            "step": step,
            "rollouts": str(rollout_dir / "rollouts.jsonl"),
            "rollout_diagnostics": str(rollout_dir / "rollout_diagnostics.json"),
            "training_diagnostics": str(train_dir / "training_diagnostics.json"),
            "adapter_dir": str(current_adapter),
            "adapter_checksum": adapter_checksum(current_adapter),
            "learning_signal": learning_signal,
        }
        state.setdefault("steps_detail", []).append(step_detail)
        state["completed_steps"] = step + 1
        state["current_adapter_dir"] = str(current_adapter)
        state["current_adapter_checksum"] = step_detail["adapter_checksum"]
        write_state(state_path, state)
        cleanup_logs = cleanup_after_step(args, state, step, rollout_dir)
        step_detail["cleanup"] = cleanup_logs
        write_state(state_path, state)
        print(json.dumps(step_detail, indent=2, sort_keys=True), flush=True)

    if not args.skip_submission:
        run_cmd(
            [
                sys.executable,
                str(SCRIPT_DIR / "build_submission.py"),
                "--adapter-dir",
                str(current_adapter),
                "--output-zip",
                str(args.submission_zip),
            ],
            args.run_dir / "build_submission.log",
        )
        state["submission_zip"] = str(args.submission_zip)
        write_state(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
