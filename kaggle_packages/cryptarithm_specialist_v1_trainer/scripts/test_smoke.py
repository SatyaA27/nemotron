"""Smoke test for the RL pipeline: build a tiny fake adapter, run
build_submission.py on it, verify the output zip.

This is a CPU-only test that doesn't require torch / vllm / peft. It
exercises the parts of the pipeline that don't need a GPU:
    - build_submission.py validates the config and packs a zip
    - The fake adapter mimics the shape of a real Nemotron LoRA
    - The test asserts both the validation pass and the zip contents

Run with::

    python scripts/test_smoke.py

or under pytest::

    pytest scripts/test_smoke.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

# Make the scripts/ dir importable so we can call build_submission as a
# module (avoids re-implementing the validation here).
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_submission  # noqa: E402


REFERENCE_TARGET_MODULES = build_submission.REFERENCE_TARGET_MODULES


def _make_fake_adapter(
    dest: Path,
    rank: int = 8,
    target_modules: list[str] | None = None,
    include_lm_head: bool = True,
) -> None:
    """Create a tiny LoRA at `dest` with random-shaped tensors.

    The shapes are nonsense — we don't need real weights, just a valid
    safetensors file with the expected keys.
    """
    try:
        from safetensors.torch import save_file
    except ImportError:
        raise SystemExit(
            "safetensors is required to run this test. "
            "Install with: uv add --dev safetensors"
        )

    import torch

    if target_modules is None:
        target_modules = list(REFERENCE_TARGET_MODULES)
        if not include_lm_head:
            target_modules = [m for m in target_modules if m != "lm_head"]

    dest.mkdir(parents=True, exist_ok=True)

    # Fake "layer" — one layer per module, just to have a key set.
    tensors: dict[str, torch.Tensor] = {}
    hidden = 64
    intermediate = 128
    for mod in target_modules:
        # Pick a plausible in/out per module type.
        if mod in ("q_proj", "k_proj", "v_proj", "o_proj"):
            in_dim, out_dim = hidden, hidden
        elif mod in ("up_proj", "down_proj", "gate_proj", "out_proj"):
            in_dim, out_dim = hidden, intermediate
        elif mod == "in_proj":
            in_dim, out_dim = hidden, 2 * hidden
        elif mod == "lm_head":
            in_dim, out_dim = hidden, 1024  # vocab-ish
        else:
            in_dim, out_dim = hidden, hidden
        # PEFT layout: base_name.lora_A.weight: (r, in), .lora_B.weight: (out, r).
        # We just make up a base name like "fake.model.layer.0.{mod}".
        base = f"fake.model.layer.0.{mod}"
        tensors[f"{base}.lora_A.weight"] = torch.zeros(rank, in_dim)
        tensors[f"{base}.lora_B.weight"] = torch.zeros(out_dim, rank)
    save_file(tensors, str(dest / "adapter_model.safetensors"))

    # Reference config shape.
    config = {
        "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "revision": "main",
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
    with open(dest / "adapter_config.json", "w") as f:
        json.dump(config, f, indent=2)


def test_fake_adapter_to_submission(tmp_path: Path) -> None:
    """End-to-end: fake adapter dir -> build_submission.py -> zip."""
    adapter_dir = tmp_path / "fake_adapter"
    output_zip = tmp_path / "submission.zip"
    _make_fake_adapter(adapter_dir, rank=8)

    # Drive build_submission programmatically.
    args = build_submission.parse_args(
        [
            "--adapter-dir",
            str(adapter_dir),
            "--output-zip",
            str(output_zip),
        ]
    )
    build_submission.build_submission(args)

    assert output_zip.exists(), "Output zip was not created"
    assert output_zip.stat().st_size > 0, "Output zip is empty"

    with zipfile.ZipFile(output_zip, "r") as zf:
        names = set(zf.namelist())
        assert "adapter_config.json" in names, f"Missing config in zip: {names}"
        assert "adapter_model.safetensors" in names, f"Missing weights in zip: {names}"
        # No stray files.
        assert names <= {"adapter_config.json", "adapter_model.safetensors"}, (
            f"Unexpected files in zip: {names - {'adapter_config.json', 'adapter_model.safetensors'}}"
        )
        with zf.open("adapter_config.json") as cf:
            config = json.load(cf)
            assert config["r"] == 8
            assert set(config["target_modules"]) == set(REFERENCE_TARGET_MODULES), (
                f"target_modules mismatch: {config['target_modules']}"
            )
            # Sorted (matches the reference order convention).
            assert config["target_modules"] == sorted(config["target_modules"]), (
                f"target_modules not sorted: {config['target_modules']}"
            )


def test_rejects_missing_lm_head(tmp_path: Path) -> None:
    """If the user forgot lm_head, build_submission should raise (without --force)."""
    adapter_dir = tmp_path / "fake_adapter_no_lm"
    output_zip = tmp_path / "submission.zip"
    _make_fake_adapter(adapter_dir, rank=8, include_lm_head=False)

    args = build_submission.parse_args(
        [
            "--adapter-dir",
            str(adapter_dir),
            "--output-zip",
            str(output_zip),
        ]
    )
    raised = False
    try:
        build_submission.build_submission(args)
    except ValueError as exc:
        raised = True
        assert "lm_head" in str(exc) or "missing" in str(exc).lower(), (
            f"Unexpected error message: {exc}"
        )
    assert raised, "build_submission should have raised ValueError"
    assert not output_zip.exists(), "Output zip should not have been created"


def test_force_overrides_missing_module(tmp_path: Path) -> None:
    """With --force, missing target_modules should be allowed (still produces a zip)."""
    adapter_dir = tmp_path / "fake_adapter_force"
    output_zip = tmp_path / "submission.zip"
    _make_fake_adapter(adapter_dir, rank=8, include_lm_head=False)

    args = build_submission.parse_args(
        [
            "--adapter-dir",
            str(adapter_dir),
            "--output-zip",
            str(output_zip),
            "--force",
        ]
    )
    build_submission.build_submission(args)
    assert output_zip.exists()
    with zipfile.ZipFile(output_zip, "r") as zf:
        with zf.open("adapter_config.json") as cf:
            config = json.load(cf)
            # lm_head is absent but the build succeeded.
            assert "lm_head" not in config["target_modules"]


def test_rejects_rank_too_high(tmp_path: Path) -> None:
    """A rank > max_rank should be rejected."""
    adapter_dir = tmp_path / "fake_adapter_big"
    output_zip = tmp_path / "submission.zip"
    _make_fake_adapter(adapter_dir, rank=64)

    args = build_submission.parse_args(
        [
            "--adapter-dir",
            str(adapter_dir),
            "--output-zip",
            str(output_zip),
            "--max-rank",
            "32",
        ]
    )
    raised = False
    try:
        build_submission.build_submission(args)
    except ValueError as exc:
        raised = True
        assert "rank" in str(exc).lower(), f"Unexpected error: {exc}"
    assert raised, "build_submission should have rejected high rank"


def test_in_process_runner(tmp_path: Path) -> None:
    """Run the test fixtures in one go so the file works under `python -m`."""
    test_fake_adapter_to_submission(tmp_path / "t1")
    test_rejects_missing_lm_head(tmp_path / "t2")
    test_force_overrides_missing_module(tmp_path / "t3")
    test_rejects_rank_too_high(tmp_path / "t4")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_path = Path(tmpd)
        test_in_process_runner(tmp_path)
    print("OK: all smoke tests passed.")


if __name__ == "__main__":
    main()
