#!/usr/bin/env python3
"""Run Kaggle vLLM inference for a Nemotron LoRA submission archive.

This script intentionally imports vLLM only when inference starts. Local
``--validate-only`` runs can therefore inspect an archive and benchmark without
installing GPU dependencies or loading the base model.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import importlib
import json
import os
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
DEFAULT_MODEL_PATH = Path(
    "/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1"
)
DEFAULT_OUTPUT_PATH = Path("/kaggle/working/predictions.jsonl")
DEFAULT_METRIC_RUNTIME_SOURCE = Path(
    "/kaggle/usr/lib/notebooks/metric/nvidia_metric_utility_script"
)
DEFAULT_METRIC_RUNTIME_TARGET = Path("/tmp")
DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 300.0
ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
_ACTIVE_SUBPROCESSES: set[subprocess.Popen[Any]] = set()
_CLEANUP_REGISTERED = False


def log(message: str) -> None:
    """Print progress immediately so Kaggle cell output identifies stalls."""
    print(f"[kaggle_inference] {message}", flush=True)


def _read_child_pids(parent_pid: int) -> list[int]:
    """Read Linux descendant metadata when available."""
    children_path = Path(f"/proc/{parent_pid}/task/{parent_pid}/children")
    try:
        return [int(pid) for pid in children_path.read_text().split()]
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return []


def _descendant_pids(parent_pid: int) -> list[int]:
    descendants: list[int] = []
    pending = _read_child_pids(parent_pid)
    while pending:
        child_pid = pending.pop()
        descendants.append(child_pid)
        pending.extend(_read_child_pids(child_pid))
    return descendants


def _signal_pids(pids: Sequence[int], signal_number: int) -> None:
    for pid in reversed(pids):
        try:
            os.kill(pid, signal_number)
        except (PermissionError, ProcessLookupError):
            pass


def _terminate_process_group(process: subprocess.Popen[Any]) -> None:
    """Terminate one explicitly started subprocess and its process group."""
    if process.poll() is not None:
        return

    log(f"START child cleanup: terminate process group {process.pid}")
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (PermissionError, ProcessLookupError):
        pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        log(f"START child cleanup: kill process group {process.pid}")
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (PermissionError, ProcessLookupError):
            pass
        process.wait(timeout=5)
        log(f"DONE child cleanup: kill process group {process.pid}")
    log(f"DONE child cleanup: terminate process group {process.pid}")


def cleanup_child_processes() -> None:
    """Best-effort cleanup for runtime helpers and vLLM worker descendants."""
    for process in list(_ACTIVE_SUBPROCESSES):
        _terminate_process_group(process)
        _ACTIVE_SUBPROCESSES.discard(process)

    descendants = _descendant_pids(os.getpid())
    if not descendants:
        return

    log(f"START child cleanup: terminate descendant pids {descendants}")
    _signal_pids(descendants, signal.SIGTERM)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        remaining = _descendant_pids(os.getpid())
        if not remaining:
            log("DONE child cleanup: all descendants terminated")
            return
        time.sleep(0.1)

    remaining = _descendant_pids(os.getpid())
    log(f"START child cleanup: kill descendant pids {remaining}")
    _signal_pids(remaining, signal.SIGKILL)
    log("DONE child cleanup: kill signal sent")


def _handle_interrupt(signal_number: int, _frame: Any) -> None:
    log(f"INTERRUPT received signal {signal_number}; cleaning up child processes")
    cleanup_child_processes()
    raise KeyboardInterrupt


def install_interrupt_cleanup() -> None:
    """Install notebook-friendly cleanup for Ctrl-C and parent-shell death."""
    global _CLEANUP_REGISTERED

    if _CLEANUP_REGISTERED:
        return
    _CLEANUP_REGISTERED = True
    atexit.register(cleanup_child_processes)
    signal.signal(signal.SIGINT, _handle_interrupt)
    signal.signal(signal.SIGTERM, _handle_interrupt)

    if sys.platform.startswith("linux"):
        # Ask Linux to signal this runner if a notebook-launched parent shell dies.
        pr_set_pdeathsig = 1
        try:
            ctypes.CDLL(None).prctl(pr_set_pdeathsig, signal.SIGTERM)
        except (AttributeError, OSError):
            pass


def run_subprocess(
    command: Sequence[str],
    *,
    description: str,
    timeout_seconds: float,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> int:
    """Run a visible, time-bounded subprocess and clean it up on interruption."""
    command_text = shlex.join(command)
    log(f"START subprocess ({description}): {command_text}")
    try:
        process = subprocess.Popen(
            command,
            env=env,
            start_new_session=True,
        )
    except Exception:
        log(
            f"FAILED subprocess ({description}) before launch completed: {command_text}"
        )
        raise
    _ACTIVE_SUBPROCESSES.add(process)
    try:
        return_code = process.wait(timeout=timeout_seconds)
    except KeyboardInterrupt:
        log(f"INTERRUPT subprocess ({description}): {command_text}")
        _terminate_process_group(process)
        raise
    except subprocess.TimeoutExpired as exc:
        log(
            f"TIMEOUT subprocess ({description}) after {timeout_seconds:.1f}s: "
            f"{command_text}"
        )
        _terminate_process_group(process)
        raise TimeoutError(
            f"Timed out after {timeout_seconds:.1f}s: {command_text}"
        ) from exc
    finally:
        _ACTIVE_SUBPROCESSES.discard(process)

    log(f"DONE subprocess ({description}) exit={return_code}: {command_text}")
    if check and return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    return return_code


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file and reject malformed rows."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            rows.append(row)
    return rows


def load_benchmark(path: Path, categories: Sequence[str]) -> list[dict[str, Any]]:
    """Load benchmark prompts, optionally filtering to exact categories."""
    rows = load_jsonl(path)
    requested_categories = set(categories)
    seen_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    for row in rows:
        missing = [key for key in ("id", "category", "prompt") if key not in row]
        if missing:
            raise ValueError(
                f"Benchmark row is missing required fields {missing}: {row}"
            )

        problem_id = str(row["id"])
        if problem_id in seen_ids:
            raise ValueError(f"Duplicate benchmark id: {problem_id}")
        seen_ids.add(problem_id)

        category = str(row["category"])
        if not requested_categories or category in requested_categories:
            selected.append(row)

    if requested_categories:
        available_categories = {str(row["category"]) for row in rows}
        unknown = sorted(requested_categories - available_categories)
        if unknown:
            raise ValueError(
                f"Requested categories are absent from the benchmark: {unknown}"
            )

    if not selected:
        raise ValueError("No benchmark rows selected")
    return selected


def _validate_archive_member(info: zipfile.ZipInfo) -> None:
    """Reject archive members that could escape the extraction directory."""
    normalized_name = info.filename.replace("\\", "/")
    path = PurePosixPath(normalized_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe path in submission archive: {info.filename}")

    file_type = (info.external_attr >> 16) & 0o170000
    if file_type == stat.S_IFLNK:
        raise ValueError(
            f"Symlink is not allowed in submission archive: {info.filename}"
        )


def extract_submission_zip(submission_zip: Path, destination: Path) -> None:
    """Safely extract a LoRA submission archive."""
    if not submission_zip.is_file():
        raise FileNotFoundError(f"Submission archive not found: {submission_zip}")

    destination.mkdir(parents=True, exist_ok=True)
    log(f"START copy: extract adapter archive {submission_zip} -> {destination}")
    try:
        with zipfile.ZipFile(submission_zip) as archive:
            for info in archive.infolist():
                _validate_archive_member(info)
            archive.extractall(destination)
    except Exception:
        log(f"FAILED copy: extract adapter archive {submission_zip} -> {destination}")
        raise
    log(f"DONE copy: extract adapter archive {submission_zip} -> {destination}")


def find_adapter_dir(extracted_root: Path) -> Path:
    """Find the single extracted directory containing a PEFT LoRA adapter."""
    candidates: list[Path] = []
    for config_path in extracted_root.rglob("adapter_config.json"):
        adapter_dir = config_path.parent
        if any((adapter_dir / filename).is_file() for filename in ADAPTER_WEIGHT_FILES):
            candidates.append(adapter_dir)

    if not candidates:
        raise ValueError(
            "No LoRA adapter found. Expected adapter_config.json and one of "
            f"{ADAPTER_WEIGHT_FILES} in the same extracted directory."
        )
    if len(candidates) > 1:
        relative_candidates = [
            str(path.relative_to(extracted_root)) for path in candidates
        ]
        raise ValueError(
            f"Multiple LoRA adapters found in submission: {relative_candidates}"
        )
    return candidates[0]


def validate_adapter_config(adapter_dir: Path, max_lora_rank: int) -> dict[str, Any]:
    """Load adapter_config.json and enforce the configured vLLM rank limit."""
    config_path = adapter_dir / "adapter_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}") from exc

    try:
        rank = int(config["r"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{config_path} must contain a positive integer LoRA rank 'r'"
        ) from exc

    if rank <= 0:
        raise ValueError(f"{config_path} must contain a positive integer LoRA rank 'r'")
    if rank > max_lora_rank:
        raise ValueError(
            f"Adapter rank {rank} exceeds --max-lora-rank {max_lora_rank}. "
            "Increase the argument only if the Kaggle runtime permits that rank."
        )
    return config


@contextmanager
def extracted_adapter(
    submission_zip: Path, extract_root: Path | None, max_lora_rank: int
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Extract and validate an adapter for the lifetime of an inference run."""
    if extract_root is not None:
        extract_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="nemotron_adapter_", dir=extract_root
    ) as temp_dir:
        extracted_root = Path(temp_dir)
        extract_submission_zip(submission_zip, extracted_root)
        adapter_dir = find_adapter_dir(extracted_root)
        config = validate_adapter_config(adapter_dir, max_lora_rank)
        yield adapter_dir, config


def build_user_content(prompt: str) -> str:
    """Append the same boxed-answer instruction used by the competition metric."""
    return prompt + PROMPT_SUFFIX


def format_prompt(tokenizer: Any, prompt: str) -> str:
    """Apply Nemotron's chat template, falling back to plain text if unavailable."""
    user_content = build_user_content(prompt)
    try:
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": user_content}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
    except Exception as exc:
        print(f"Warning: chat template failed; using plain prompt text: {exc}")
        return user_content


def write_predictions(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write predictions in the JSONL schema accepted by score_outputs.py."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def metric_runtime_paths(target: Path) -> tuple[Path, Path]:
    """Return the packaged Triton binaries required by the official runtime."""
    triton_bin = target / "triton/backends/nvidia/bin"
    return triton_bin / "ptxas", triton_bin / "ptxas-blackwell"


def metric_runtime_env(target: Path) -> dict[str, str]:
    """Build an environment that imports the packaged runtime before site packages."""
    env = os.environ.copy()
    python_path_parts = [str(target)]
    if env.get("PYTHONPATH"):
        python_path_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path_parts)
    env["TRITON_PTXAS_PATH"] = str(metric_runtime_paths(target)[0])
    env.setdefault("TRANSFORMERS_NO_TF", "1")
    env.setdefault("TRANSFORMERS_NO_FLAX", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    return env


def activate_metric_runtime(target: Path) -> None:
    """Activate a previously prepared runtime in the current process."""
    target_str = str(target)
    if target_str not in sys.path:
        log(f"START import path activation: prepend {target_str}")
        sys.path.insert(0, target_str)
        log(f"DONE import path activation: prepend {target_str}")
    os.environ.update(metric_runtime_env(target))


def check_metric_runtime(
    target: Path = DEFAULT_METRIC_RUNTIME_TARGET,
    *,
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
) -> bool:
    """Check packaged paths and imports without loading the model."""
    paths_ready = True
    for path in metric_runtime_paths(target):
        log(f"START required path check: {path}")
        path_ready = path.is_file() and os.access(path, os.X_OK)
        log(f"DONE required path check: {path} ready={path_ready}")
        paths_ready = paths_ready and path_ready

    import_check = "\n".join(
        [
            "import importlib",
            "def logged_import(name):",
            "    print(f'[metric_runtime_check] START import: {name}', flush=True)",
            "    try:",
            "        module = importlib.import_module(name)",
            "    except Exception as exc:",
            "        print(f'[metric_runtime_check] FAILED import: {name}: {exc}', flush=True)",
            "        raise",
            "    print(f'[metric_runtime_check] DONE import: {name}', flush=True)",
            "    return module",
            "logged_import('torch')",
            "vllm = logged_import('vllm')",
            "if not hasattr(vllm, 'LLM') or not hasattr(vllm, 'SamplingParams'):",
            "    raise RuntimeError('vllm is missing LLM or SamplingParams')",
            "lora_request = logged_import('vllm.lora.request')",
            "if not hasattr(lora_request, 'LoRARequest'):",
            "    raise RuntimeError('vllm.lora.request is missing LoRARequest')",
        ]
    )

    imports_ready = False
    try:
        return_code = run_subprocess(
            [sys.executable, "-c", import_check],
            description="check metric runtime imports",
            timeout_seconds=timeout_seconds,
            check=False,
            env=metric_runtime_env(target),
        )
        imports_ready = return_code == 0
    except TimeoutError:
        imports_ready = False

    ready = paths_ready and imports_ready
    log(f"METRIC RUNTIME ready={ready}")
    return ready


def prepare_metric_runtime(
    source: Path,
    target: Path = DEFAULT_METRIC_RUNTIME_TARGET,
    *,
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
) -> None:
    """Run the official metric-runtime setup sequence with visible boundaries."""
    log("START metric runtime readiness check before preparation")
    if check_metric_runtime(target, timeout_seconds=timeout_seconds):
        log("DONE metric runtime readiness check: already ready; skipping preparation")
        return
    log("DONE metric runtime readiness check: preparation required")

    if not source.is_dir():
        raise FileNotFoundError(
            f"Metric runtime source not found: {source}. "
            "Use --check-metric-runtime to inspect an existing runtime."
        )

    log("START uninstall: torch torchvision torchaudio")
    try:
        run_subprocess(
            ["uv", "pip", "uninstall", "torch", "torchvision", "torchaudio"],
            description="uninstall torch torchvision torchaudio",
            timeout_seconds=timeout_seconds,
        )
    except Exception:
        log("FAILED uninstall: torch torchvision torchaudio")
        raise
    log("DONE uninstall: torch torchvision torchaudio")

    target.mkdir(parents=True, exist_ok=True)
    copy_pipeline = (
        f"tar -cf - -C {shlex.quote(str(source))} . "
        f"| tar -xf - -C {shlex.quote(str(target))}"
    )
    log(f"START copy: metric runtime {source} -> {target}")
    try:
        run_subprocess(
            ["bash", "-o", "pipefail", "-c", copy_pipeline],
            description="copy metric runtime into target",
            timeout_seconds=timeout_seconds,
        )
    except Exception:
        log(f"FAILED copy: metric runtime {source} -> {target}")
        raise
    log(f"DONE copy: metric runtime {source} -> {target}")

    for binary in metric_runtime_paths(target):
        log(f"START subprocess chmod: chmod +x {binary}")
        try:
            run_subprocess(
                ["chmod", "+x", str(binary)],
                description=f"chmod executable {binary.name}",
                timeout_seconds=timeout_seconds,
            )
        except Exception:
            log(f"FAILED subprocess chmod: chmod +x {binary}")
            raise
        log(f"DONE subprocess chmod: chmod +x {binary}")

    log("START metric runtime readiness check after preparation")
    if not check_metric_runtime(target, timeout_seconds=timeout_seconds):
        raise RuntimeError(
            "Metric runtime preparation completed but readiness check failed"
        )
    log("DONE metric runtime readiness check after preparation")


def logged_import(module_name: str) -> Any:
    """Import one runtime module with visible progress boundaries."""
    log(f"START import: {module_name}")
    try:
        module = importlib.import_module(module_name)
    except Exception:
        log(f"FAILED import: {module_name}")
        raise
    log(f"DONE import: {module_name}")
    return module


def shutdown_llm(llm: Any) -> None:
    """Best-effort vLLM shutdown before process-level descendant cleanup."""
    for owner_name, owner in (
        ("LLM", llm),
        ("LLM engine", getattr(llm, "llm_engine", None)),
    ):
        shutdown = getattr(owner, "shutdown", None)
        if not callable(shutdown):
            continue
        log(f"START cleanup: {owner_name}.shutdown()")
        try:
            shutdown()
        finally:
            log(f"DONE cleanup: {owner_name}.shutdown()")
        return


def run_inference(
    *,
    benchmark_rows: Sequence[dict[str, Any]],
    adapter_dir: Path,
    model_path: Path,
    output_path: Path,
    max_lora_rank: int,
    max_tokens: int,
    top_p: float,
    temperature: float,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    tensor_parallel_size: int,
    metric_runtime_target: Path,
    subprocess_timeout_seconds: float,
) -> None:
    """Load vLLM, attach the LoRA adapter, and export raw model responses."""
    log("START metric runtime readiness check before inference")
    if not check_metric_runtime(
        metric_runtime_target, timeout_seconds=subprocess_timeout_seconds
    ):
        raise RuntimeError(
            "Metric runtime is not ready. Run --prepare-metric-runtime-only, "
            "then --check-metric-runtime before starting inference."
        )
    log("DONE metric runtime readiness check before inference")

    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Base model directory not found: {model_path}. "
            "Attach the NVIDIA base model as a Kaggle input or pass --model."
        )

    activate_metric_runtime(metric_runtime_target)

    try:
        vllm = logged_import("vllm")
        lora_request = logged_import("vllm.lora.request")
        LLM = vllm.LLM
        SamplingParams = vllm.SamplingParams
        LoRARequest = lora_request.LoRARequest
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is not importable. Run --prepare-metric-runtime-only, then "
            "--check-metric-runtime before starting inference."
        ) from exc

    llm = None
    try:
        log(f"START model load: {model_path}")
        llm = LLM(
            model=str(model_path),
            tensor_parallel_size=tensor_parallel_size,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype="auto",
            max_model_len=max_model_len,
            trust_remote_code=True,
            enable_lora=True,
            max_lora_rank=max_lora_rank,
            max_loras=1,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
        )
        log(f"DONE model load: {model_path}")
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        tokenizer = llm.get_tokenizer()
        prompts = [
            format_prompt(tokenizer, str(row["prompt"])) for row in benchmark_rows
        ]

        log(f"START GPU inference: {len(prompts)} prompts")
        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            lora_request=LoRARequest("submission", 1, str(adapter_dir)),
        )
        log(f"DONE GPU inference: {len(prompts)} prompts")
        if len(outputs) != len(benchmark_rows):
            raise RuntimeError(
                f"vLLM returned {len(outputs)} outputs for {len(benchmark_rows)} prompts"
            )

        predictions: list[dict[str, Any]] = []
        for row, output in zip(benchmark_rows, outputs, strict=True):
            predictions.append(
                {
                    "id": str(row["id"]),
                    "category": str(row["category"]),
                    "family": str(row.get("family", row["category"])),
                    "output": output.outputs[0].text,
                }
            )
        write_predictions(output_path, predictions)
        log(f"Wrote {len(predictions)} predictions to {output_path}")
    finally:
        if llm is not None:
            shutdown_llm(llm)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, help="LoRA submission.zip")
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        help="Evaluate one exact category. Repeat to select multiple categories.",
    )
    parser.add_argument(
        "--limit", type=int, help="Evaluate only the first N selected rows"
    )
    parser.add_argument("--extract-root", type=Path)
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=7680)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--validate-only", action="store_true")
    runtime_action = parser.add_mutually_exclusive_group()
    runtime_action.add_argument(
        "--prepare-metric-runtime-only",
        "--prepare-metric-runtime",
        dest="prepare_metric_runtime_only",
        action="store_true",
        help=(
            "Prepare the packaged Kaggle metric runtime and exit. "
            "--prepare-metric-runtime is retained as a preparation-only alias."
        ),
    )
    runtime_action.add_argument(
        "--check-metric-runtime",
        action="store_true",
        help="Check packaged runtime paths and imports without loading the model.",
    )
    parser.add_argument(
        "--metric-runtime-source",
        type=Path,
        default=DEFAULT_METRIC_RUNTIME_SOURCE,
    )
    parser.add_argument(
        "--metric-runtime-target",
        type=Path,
        default=DEFAULT_METRIC_RUNTIME_TARGET,
    )
    parser.add_argument(
        "--subprocess-timeout-seconds",
        type=float,
        default=DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    install_interrupt_cleanup()
    args = parse_args(argv)
    if args.subprocess_timeout_seconds <= 0:
        raise ValueError("--subprocess-timeout-seconds must be positive")

    if args.check_metric_runtime:
        ready = check_metric_runtime(
            args.metric_runtime_target,
            timeout_seconds=args.subprocess_timeout_seconds,
        )
        return 0 if ready else 1

    if args.prepare_metric_runtime_only:
        prepare_metric_runtime(
            args.metric_runtime_source,
            args.metric_runtime_target,
            timeout_seconds=args.subprocess_timeout_seconds,
        )
        return 0

    if args.submission is None or args.benchmark is None:
        raise ValueError(
            "Inference requires --submission and --benchmark. Runtime preparation "
            "and readiness checks are separate commands."
        )

    benchmark_rows = load_benchmark(args.benchmark, args.category)
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        benchmark_rows = benchmark_rows[: args.limit]

    counts = Counter(str(row["category"]) for row in benchmark_rows)
    log(f"Selected {len(benchmark_rows)} benchmark rows")
    for category, count in sorted(counts.items()):
        log(f"  {category}: {count}")

    with extracted_adapter(args.submission, args.extract_root, args.max_lora_rank) as (
        adapter_dir,
        adapter_config,
    ):
        log(f"Validated LoRA adapter at {adapter_dir}")
        log(f"  rank: {adapter_config['r']}")
        if args.validate_only:
            log("Validation only: skipped vLLM import and model loading")
            return 0

        run_inference(
            benchmark_rows=benchmark_rows,
            adapter_dir=adapter_dir,
            model_path=args.model,
            output_path=args.output,
            max_lora_rank=args.max_lora_rank,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            temperature=args.temperature,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            tensor_parallel_size=args.tensor_parallel_size,
            metric_runtime_target=args.metric_runtime_target,
            subprocess_timeout_seconds=args.subprocess_timeout_seconds,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("INTERRUPT exiting after child-process cleanup")
        cleanup_child_processes()
        raise SystemExit(130) from None
