from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import stat
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
ADAPTER_WARNING_PATTERNS = (
    "missing",
    "unexpected",
    "mismatch",
    "skip",
    "not found",
    "not initialized",
)
LM_HEAD_BACKBONE_PREFIXES = (
    "base_model.model.backbone.lm_head.",
    "model.backbone.lm_head.",
    "backbone.lm_head.",
)
LM_HEAD_CANONICAL_REPLACEMENTS = (
    "base_model.model.lm_head.",
    "model.lm_head.",
    "lm_head.",
)
AUDIT_SAMPLE_LIMIT = 5
REFERENCE_TARGET_MODULES = [
    "down_proj",
    "in_proj",
    "k_proj",
    "lm_head",
    "o_proj",
    "out_proj",
    "q_proj",
    "up_proj",
    "v_proj",
]
PROMPT_SUFFIX = (
    "\nPlease put your final answer inside `\\boxed{}`. "
    "For example: `\\boxed{your answer}`"
)
MIN_FREE_DISK_GIB = 4.0


@dataclass
class CorpusEntry:
    problem_id: str
    segment: str
    category: str
    answer: str
    problem_text: str


@dataclass
class RolloutRecord:
    problem_id: str
    category: str
    prompt: str
    completion: str
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    token_ids: list[int]
    old_logps: list[float]
    answer: str
    predicted: str
    reward: float
    advantage: float


def now_ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def disk_usage(path: Path) -> dict[str, float | str]:
    path = Path(path)
    probe = (
        path
        if path.exists()
        else next((p for p in [path, *path.parents] if p.exists()), Path("."))
    )
    usage = shutil.disk_usage(probe)
    return {
        "path": str(path),
        "total_gib": round(usage.total / 1024**3, 3),
        "used_gib": round(usage.used / 1024**3, 3),
        "free_gib": round(usage.free / 1024**3, 3),
    }


def require_free_disk(
    path: Path, *, min_free_gib: float = MIN_FREE_DISK_GIB, context: str
) -> dict[str, float | str]:
    info = disk_usage(path)
    if float(info["free_gib"]) < min_free_gib:
        raise RuntimeError(
            f"Insufficient free disk before {context}: {info['free_gib']} GiB free "
            f"at {path}, need at least {min_free_gib} GiB"
        )
    return info


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_problem_texts(path: Path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt source not found: {path}")
    texts: dict[str, str] = {}
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = row.get("id") or row.get("problem_id")
                prompt = row.get("prompt") or row.get("problem") or row.get("question")
                if pid and prompt:
                    texts[str(pid)] = str(prompt)
    else:
        for row in read_jsonl(path):
            pid = row.get("id") or row.get("problem_id")
            prompt = row.get("prompt") or row.get("problem") or row.get("question")
            if pid and prompt:
                texts[str(pid)] = str(prompt)
    if not texts:
        raise ValueError(f"No prompt rows loaded from {path}")
    return texts


def load_corpus(corpus_jsonl: Path, prompt_source: Path) -> list[CorpusEntry]:
    corpus_jsonl = Path(corpus_jsonl)
    prompt_source = Path(prompt_source)
    prompts = load_problem_texts(prompt_source)
    entries: list[CorpusEntry] = []
    for row in read_jsonl(corpus_jsonl):
        if not row.get("included", True):
            continue
        pid = str(row["problem_id"])
        prompt = prompts.get(pid)
        if not prompt:
            raise ValueError(f"Missing prompt text for corpus row {pid}")
        entries.append(
            CorpusEntry(
                problem_id=pid,
                segment=str(row["segment"]),
                category=str(row["category"]),
                answer=str(row.get("answer", "")),
                problem_text=prompt,
            )
        )
    if not entries:
        raise ValueError(f"No included rows loaded from {corpus_jsonl}")
    return entries


def largest_remainder(counts: dict[str, int], total: int) -> dict[str, int]:
    present = {k: v for k, v in counts.items() if v > 0}
    if total <= 0 or not present:
        return {k: 0 for k in counts}
    denom = sum(present.values())
    raw = {k: total * v / denom for k, v in present.items()}
    alloc = {k: int(math.floor(v)) for k, v in raw.items()}
    remaining = total - sum(alloc.values())
    order = sorted(present, key=lambda k: (raw[k] - alloc[k], present[k]), reverse=True)
    for i in range(remaining):
        alloc[order[i % len(order)]] += 1
    return {k: alloc.get(k, 0) for k in counts}


def sample_batch(
    entries: list[CorpusEntry],
    *,
    categories: list[str],
    batch_size: int,
    replay_fraction: float,
    seed: int,
    step: int,
) -> list[CorpusEntry]:
    rng = random.Random(seed + step * 1009)
    target = [e for e in entries if e.category in categories]
    replay = [e for e in entries if e.category not in categories]
    if not target:
        raise ValueError(f"No target entries for categories={categories}")
    n_replay = int(round(batch_size * replay_fraction))
    n_target = max(1, batch_size - n_replay)

    by_target_cat: dict[str, list[CorpusEntry]] = {c: [] for c in categories}
    for e in target:
        by_target_cat.setdefault(e.category, []).append(e)
    target_alloc = largest_remainder(
        {c: len(v) for c, v in by_target_cat.items()}, n_target
    )
    chosen: list[CorpusEntry] = []
    for cat, count in target_alloc.items():
        pool = by_target_cat.get(cat, [])
        if count and pool:
            chosen.extend(rng.sample(pool, min(count, len(pool))))
    if n_replay and replay:
        chosen.extend(rng.sample(replay, min(n_replay, len(replay))))
    rng.shuffle(chosen)
    return chosen


def build_prompt(text: str) -> str:
    return text + PROMPT_SUFFIX


def extract_answer(text: str) -> str:
    import re

    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", text)
    non_empty = [m.strip() for m in matches if m.strip()]
    if non_empty:
        return non_empty[-1]
    return matches[-1].strip() if matches else ""


def compare_answer(expected: str, predicted: str) -> bool:
    import re

    expected = expected.strip()
    predicted = predicted.strip()
    if re.fullmatch(r"[01]+", expected):
        return predicted.lower() == expected.lower()
    try:
        return math.isclose(
            float(expected), float(predicted), rel_tol=1e-2, abs_tol=1e-5
        )
    except Exception:
        return predicted.lower() == expected.lower()


def score_and_advantage(
    records: list[RolloutRecord], *, fail_on_zero: bool
) -> dict[str, Any]:
    for r in records:
        r.predicted = extract_answer(r.completion)
        r.reward = 1.0 if compare_answer(r.answer, r.predicted) else 0.0

    by_cat: dict[str, list[RolloutRecord]] = {}
    for r in records:
        by_cat.setdefault(r.category, []).append(r)

    global_baseline = sum(r.reward for r in records) / max(1, len(records))
    for group in by_cat.values():
        baseline = (
            sum(r.reward for r in group) / len(group)
            if len(group) > 1
            else global_baseline
        )
        for r in group:
            r.advantage = r.reward - baseline

    adv = [r.advantage for r in records]
    rewards = [r.reward for r in records]
    nonzero = sum(1 for x in adv if abs(x) > 1e-8)
    if fail_on_zero and records and nonzero == 0:
        raise RuntimeError(
            "All advantages are zero. Increase batch size, use more varied prompts, "
            "or pass --allow-zero-advantages for diagnostics only."
        )
    mean_adv = sum(adv) / len(adv) if adv else 0.0
    var_adv = sum((x - mean_adv) ** 2 for x in adv) / len(adv) if adv else 0.0
    return {
        "n": len(records),
        "category_counts": dict(Counter(r.category for r in records)),
        "reward_mean": sum(rewards) / len(rewards) if rewards else 0.0,
        "n_correct": int(sum(rewards)),
        "advantage_min": min(adv) if adv else 0.0,
        "advantage_max": max(adv) if adv else 0.0,
        "advantage_mean": mean_adv,
        "advantage_std": math.sqrt(var_adv),
        "nonzero_advantages": nonzero,
    }


def _validate_archive_member(info: zipfile.ZipInfo) -> None:
    name = info.filename.replace("\\", "/")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe adapter archive member: {info.filename}")
    if ((info.external_attr >> 16) & 0o170000) == stat.S_IFLNK:
        raise ValueError(f"Symlink is not allowed in adapter archive: {info.filename}")


def find_adapter_dir(root: Path) -> Path:
    candidates: list[Path] = []
    for cfg in root.rglob("adapter_config.json"):
        d = cfg.parent
        if all((d / name).is_file() for name in ADAPTER_FILES):
            candidates.append(d)
    if root.joinpath("adapter_config.json").is_file() and all(
        root.joinpath(name).is_file() for name in ADAPTER_FILES
    ):
        candidates.append(root)
    candidates = sorted(set(candidates))
    if not candidates:
        raise ValueError(f"No adapter found under {root}; expected {ADAPTER_FILES}")
    if len(candidates) > 1:
        raise ValueError(
            "Multiple adapters found: " + ", ".join(str(c) for c in candidates)
        )
    return candidates[0]


def normalize_adapter_source(source: Path, dest: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        adapter = find_adapter_dir(source)
        shutil.copytree(adapter, dest / "adapter")
        return dest / "adapter"
    if source.is_file() and source.suffix.lower() == ".zip":
        extract_dir = dest / "extract"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as zf:
            for info in zf.infolist():
                _validate_archive_member(info)
            zf.extractall(extract_dir)
        adapter = find_adapter_dir(extract_dir)
        shutil.copytree(adapter, dest / "adapter")
        return dest / "adapter"
    raise FileNotFoundError(f"Adapter source must be a directory or zip: {source}")


def validate_adapter(adapter_dir: Path, *, max_rank: int = 32) -> dict[str, Any]:
    for name in ADAPTER_FILES:
        if not (adapter_dir / name).is_file():
            raise FileNotFoundError(f"Missing adapter file: {adapter_dir / name}")
    config = json.loads(
        (adapter_dir / "adapter_config.json").read_text(encoding="utf-8")
    )
    rank = config.get("r", config.get("rank"))
    if not isinstance(rank, int):
        raise ValueError(f"Adapter rank must be an int, got {rank!r}")
    if rank > max_rank:
        raise ValueError(f"Adapter rank {rank} exceeds max rank {max_rank}")
    targets = config.get("target_modules") or []
    missing_targets = [m for m in REFERENCE_TARGET_MODULES if m not in set(targets)]
    key_info = safetensors_key_info(adapter_dir / "adapter_model.safetensors")
    return {
        "path": str(adapter_dir),
        "rank": rank,
        "target_modules": targets,
        "missing_reference_target_modules": missing_targets,
        **key_info,
        "checksum": adapter_checksum(adapter_dir),
    }


def safetensors_keys(path: Path) -> list[str]:
    try:
        from safetensors import safe_open
    except Exception as exc:
        raise RuntimeError(
            f"Could not import safetensors to inspect {path}: {exc!r}"
        ) from exc
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return list(f.keys())


def _is_lora_key(key: str) -> bool:
    return "lora_A" in key or "lora_B" in key


def normalize_lora_key(key: str) -> str:
    key = key.replace(".lora_A.default.weight", ".lora_A.weight")
    key = key.replace(".lora_B.default.weight", ".lora_B.weight")
    key = key.replace(".lora_embedding_A.default", ".lora_embedding_A")
    key = key.replace(".lora_embedding_B.default", ".lora_embedding_B")
    for old, new in zip(
        LM_HEAD_BACKBONE_PREFIXES, LM_HEAD_CANONICAL_REPLACEMENTS, strict=True
    ):
        if key.startswith(old):
            return new + key.removeprefix(old)
    return key


def normalize_lora_key_without_alias(key: str) -> str:
    key = key.replace(".lora_A.default.weight", ".lora_A.weight")
    key = key.replace(".lora_B.default.weight", ".lora_B.weight")
    key = key.replace(".lora_embedding_A.default", ".lora_embedding_A")
    key = key.replace(".lora_embedding_B.default", ".lora_embedding_B")
    return key


def _accepted_lm_head_aliases(
    expected_raw: set[str], loaded_raw: set[str]
) -> list[dict[str, str]]:
    expected_by_canonical: dict[str, str] = {
        normalize_lora_key(key): key for key in expected_raw
    }
    loaded_by_canonical: dict[str, str] = {
        normalize_lora_key(key): key for key in loaded_raw
    }
    aliases: list[dict[str, str]] = []
    for canonical in sorted(set(expected_by_canonical) & set(loaded_by_canonical)):
        expected_key = expected_by_canonical[canonical]
        loaded_key = loaded_by_canonical[canonical]
        if expected_key != loaded_key and "lm_head" in canonical:
            aliases.append(
                {
                    "serialized_key": expected_key,
                    "loaded_key": loaded_key,
                    "canonical_key": canonical,
                }
            )
    return aliases


def safetensors_key_info(path: Path) -> dict[str, Any]:
    try:
        keys = safetensors_keys(path)
    except Exception as exc:
        return {"safetensors_import_error": repr(exc), "total_tensor_keys": None}
    return {
        "total_tensor_keys": len(keys),
        "lora_A_keys": sum(".lora_A." in k or "lora_A.weight" in k for k in keys),
        "lora_B_keys": sum(".lora_B." in k or "lora_B.weight" in k for k in keys),
        "other_keys": sum(("lora_A" not in k and "lora_B" not in k) for k in keys),
        "sample_keys": keys[:10],
    }


def audit_loaded_lora_keys(
    adapter_dir: Path,
    model_state_keys: list[str],
    peft_warnings: list[str],
) -> dict[str, Any]:
    serialized_keys = [
        k
        for k in safetensors_keys(adapter_dir / "adapter_model.safetensors")
        if _is_lora_key(k)
    ]
    expected_without_alias = {
        normalize_lora_key_without_alias(k) for k in serialized_keys
    }
    expected = {normalize_lora_key(k) for k in serialized_keys}
    loaded_keys = [k for k in model_state_keys if _is_lora_key(k)]
    loaded_without_alias = {normalize_lora_key_without_alias(k) for k in loaded_keys}
    loaded = {normalize_lora_key(k) for k in loaded_keys}
    missing_without_alias = sorted(expected_without_alias - loaded_without_alias)
    unexpected_without_alias = sorted(loaded_without_alias - expected_without_alias)
    missing = sorted(expected - loaded)
    unexpected = sorted(loaded - expected)
    accepted_aliases = _accepted_lm_head_aliases(
        expected_without_alias, loaded_without_alias
    )
    suspicious_warnings = [
        warning
        for warning in peft_warnings
        if any(pattern in warning.lower() for pattern in ADAPTER_WARNING_PATTERNS)
    ]
    audit = {
        "serialized_lora_keys": len(serialized_keys),
        "expected_lora_keys": len(expected),
        "loaded_lora_keys": len(loaded),
        "missing_lora_keys": len(missing),
        "unexpected_lora_keys": len(unexpected),
        "raw_missing_lora_keys_before_alias": len(missing_without_alias),
        "raw_unexpected_lora_keys_before_alias": len(unexpected_without_alias),
        "accepted_tied_lm_head_aliases": len(accepted_aliases),
        "sample_accepted_tied_lm_head_aliases": accepted_aliases[:AUDIT_SAMPLE_LIMIT],
        "sample_missing_lora_keys": missing[:AUDIT_SAMPLE_LIMIT],
        "sample_unexpected_lora_keys": unexpected[:AUDIT_SAMPLE_LIMIT],
        "sample_raw_missing_lora_keys_before_alias": missing_without_alias[
            :AUDIT_SAMPLE_LIMIT
        ],
        "sample_raw_unexpected_lora_keys_before_alias": unexpected_without_alias[
            :AUDIT_SAMPLE_LIMIT
        ],
        "peft_warning_count": len(peft_warnings),
        "sample_peft_warnings": peft_warnings[:AUDIT_SAMPLE_LIMIT],
        "suspicious_peft_warning_count": len(suspicious_warnings),
        "sample_suspicious_peft_warnings": suspicious_warnings[:AUDIT_SAMPLE_LIMIT],
    }
    if not serialized_keys:
        raise RuntimeError(
            f"No serialized LoRA keys found in {adapter_dir / 'adapter_model.safetensors'}"
        )
    if missing:
        raise RuntimeError(
            "PEFT did not expose all serialized LoRA weights after load; "
            + json.dumps(audit, sort_keys=True)
        )
    if suspicious_warnings:
        raise RuntimeError(
            "PEFT emitted adapter-loading warnings that need investigation; "
            + json.dumps(audit, sort_keys=True)
        )
    return audit


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_checksum(adapter_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ADAPTER_FILES:
        path = adapter_dir / name
        h.update(name.encode())
        h.update(sha256_file(path).encode())
    return h.hexdigest()


def gpu_memory() -> dict[str, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"allocated_gib": 0.0, "reserved_gib": 0.0}
        return {
            "allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 4),
            "reserved_gib": round(torch.cuda.memory_reserved() / 1024**3, 4),
        }
    except Exception:
        return {"allocated_gib": -1.0, "reserved_gib": -1.0}


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--corpus-jsonl", type=Path, required=True)
    parser.add_argument("--problems-jsonl", type=Path, required=True)
    parser.add_argument(
        "--categories", nargs="+", default=["cryptarithm_deduce", "cryptarithm_guess"]
    )
    parser.add_argument("--seed", type=int, default=20260607)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--max-lora-rank", type=int, default=32)


def env_summary() -> dict[str, str | None]:
    return {
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
