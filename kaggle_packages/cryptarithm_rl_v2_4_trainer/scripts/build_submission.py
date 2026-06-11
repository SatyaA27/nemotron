"""Repack a LoRA adapter directory as submission.zip for the Nemotron contest.

This script does the same thing as the trailing cells of
`notebook_tinker.py`: it reads the trained adapter, validates that
`adapter_config.json` matches the reference (sorted target_modules, same
key set, sane rank), and writes a zip with the exact files the contest
evaluator expects at the top level.

Reference shape (from notebook_tinker.py and the official metric
evaluator):
    submission.zip
        adapter_config.json
        adapter_model.safetensors

The reference adapter_config.json has `target_modules` in this order:
    k_proj, o_proj, in_proj, q_proj, up_proj, v_proj, down_proj,
    out_proj, lm_head
(same set, sorted by Python's default string sort).

If you trained with a *different* target_modules list (e.g. just
attention), this script will warn and refuse unless --force is passed.
The contest evaluator reads the safetensors directly, so the
target_modules in the config is informational — but the key set in the
safetensors must match the union of reference target_modules, otherwise
vLLM will silently drop the mismatched layers.

Usage (Kaggle notebook cell)::

    !python /kaggle/input/nemotron-rl-trainer/scripts/build_submission.py \\
        --adapter-dir /kaggle/working/rl_v1 \\
        --output-zip /kaggle/working/submission.zip

Usage (local smoke test)::

    python build_submission.py \\
        --adapter-dir ./fake_adapter \\
        --output-zip ./fake_submission.zip
"""

from __future__ import annotations

import argparse
import json
import logging
import zipfile
from pathlib import Path

# These must match the reference adapter_config.json in notebook_tinker.py.
REFERENCE_TARGET_MODULES: list[str] = [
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
# (sorted; notebook_tinker.py sorts to: k_proj, o_proj, in_proj, q_proj,
#  up_proj, v_proj, down_proj, out_proj, lm_head. The Python sorted order
#  is alphabetical, which yields the order above. The set is what
#  matters; order is cosmetic.)

REFERENCE_RANK_MAX: int = 32
REFERENCE_FILES: tuple[str, ...] = ("adapter_config.json", "adapter_model.safetensors")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--adapter-dir",
        type=str,
        required=True,
        help="Directory with adapter_config.json + adapter_model.safetensors.",
    )
    p.add_argument(
        "--output-zip",
        type=str,
        required=True,
        help="Path to write the submission zip.",
    )
    p.add_argument(
        "--max-rank",
        type=int,
        default=REFERENCE_RANK_MAX,
        help="Sanity check: refuse to zip an adapter with rank > this.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Skip strict validation (use only when you know what you're doing).",
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="INFO",
    )
    return p.parse_args(argv)


def setup_logging(level: str) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger("build_submission")


def validate_config(config_path: Path, max_rank: int, force: bool) -> dict:
    """Validate the adapter_config.json. Returns the config dict.

    Checks:
        - File exists and parses as JSON.
        - Has 'r' (or 'rank') and 'target_modules'.
        - rank <= max_rank.
        - target_modules is a superset of the reference (when not forced).
    """
    if not config_path.exists():
        raise FileNotFoundError(f"No adapter_config.json at {config_path}")
    with open(config_path) as f:
        config = json.load(f)

    rank = config.get("r")
    if rank is None:
        rank = config.get("rank")
    if rank is None:
        raise ValueError("adapter_config.json missing r/rank field")
    if not isinstance(rank, int):
        raise ValueError(f"adapter_config.json r/rank is not an int: {rank!r}")
    if rank > max_rank:
        raise ValueError(f"rank {rank} > max_rank {max_rank}")

    target_modules = config.get("target_modules")
    if not target_modules:
        raise ValueError("adapter_config.json missing target_modules")
    if not isinstance(target_modules, list):
        raise ValueError(f"target_modules is not a list: {type(target_modules)}")
    if not all(isinstance(m, str) for m in target_modules):
        raise ValueError("target_modules contains non-string entries")

    target_set = set(target_modules)
    missing = [m for m in REFERENCE_TARGET_MODULES if m not in target_set]
    if missing and not force:
        raise ValueError(
            f"target_modules is missing reference modules: {missing}. "
            "Pass --force to override (not recommended)."
        )

    return config


def align_target_modules(config: dict) -> dict:
    """Return a copy of the config with target_modules sorted (matches
    reference ordering convention from notebook_tinker.py)."""
    new_config = dict(config)
    new_config["target_modules"] = sorted(config["target_modules"])
    return new_config


def check_safetensors_keys(adapter_dir: Path) -> int:
    """Best-effort: try to open the safetensors and count keys. Returns
    the number of tensors. Doesn't fail if safetensors is missing —
    that's reported elsewhere."""
    try:
        from safetensors import safe_open
    except ImportError:
        logging.warning("safetensors not installed; skipping key check")
        return -1
    path = adapter_dir / "adapter_model.safetensors"
    if not path.exists():
        return 0
    n = 0
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for _ in f.keys():
            n += 1
    return n


def build_submission(args: argparse.Namespace) -> None:
    logger = setup_logging(args.log_level)
    adapter_dir = Path(args.adapter_dir).resolve()
    output_zip = Path(args.output_zip).resolve()
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter dir does not exist: {adapter_dir}")
    if not adapter_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {adapter_dir}")

    config_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    for p in (config_path, weights_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    logger.info(f"Validating {config_path}")
    config = validate_config(config_path, args.max_rank, args.force)
    logger.info(
        f"Config OK: rank={config.get('r') or config.get('rank')}, "
        f"target_modules={config.get('target_modules')}"
    )

    n_keys = check_safetensors_keys(adapter_dir)
    if n_keys == 0:
        raise RuntimeError(f"No tensors in {weights_path}")
    if n_keys > 0:
        logger.info(f"adapter_model.safetensors has {n_keys} tensors")

    # Align target_modules order (cosmetic; reference is sorted).
    aligned = align_target_modules(config)
    if aligned["target_modules"] != config["target_modules"]:
        logger.info(
            f"Reordering target_modules: {config['target_modules']} -> "
            f"{aligned['target_modules']}"
        )

    # Write the aligned config to a temp path so the zip has the right shape.
    import tempfile

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        with open(tmp / "adapter_config.json", "w") as f:
            json.dump(aligned, f, indent=2)
        # Copy the safetensors over (move would be unsafe).
        import shutil

        shutil.copy(weights_path, tmp / "adapter_model.safetensors")
        # Also copy any other files the user might want (tokenizer, etc.).
        # But the contest evaluator only needs the two files above.
        with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in ("adapter_config.json", "adapter_model.safetensors"):
                zf.write(tmp / fname, arcname=fname)
    logger.info(f"Wrote {output_zip} ({output_zip.stat().st_size:,} bytes)")


def main() -> None:
    args = parse_args()
    build_submission(args)


if __name__ == "__main__":
    main()
