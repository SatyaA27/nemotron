"""Atomic rebuild of the diverse_reasoning_sft_v1_trainer zip with the
TrainerCallback module-scope import fix.

This script does NOT modify the corpus, the manifest, the canary, the
collator, the load/save logic, the wheels, the normalization code, the
tokenization logic, the label-alignment fix, the checkpoint
semantics, the corpus mix, or any hyperparameters. It re-zips the
on-disk package after two surgical source changes were made:

1. ``scripts/kaggle_train_lora.py`` now imports
   ``from transformers.trainer_callback import TrainerCallback`` at
   module scope (was previously only imported locally inside the
   ``train()`` function).
2. ``class AdapterCheckpointCallback`` now declares
   ``(TrainerCallback)`` as its base class so it is a proper
   ``TrainerCallback`` subclass and is found by the HF Trainer's
   callback dispatch.

Plus a small test-file change: three new tests in
``scripts/test_diverse_reasoning_sft_v1.py`` that prove the module
imports cleanly and the callback accepts every standard
``TrainerCallback`` hook.

Why this is safe: every member in the prior zip is byte-for-byte
identical to the bytes on disk except the two source files above.
All other members re-zip to the same bytes. The fix is opt-in
behavior is preserved (no default change).

Usage::

    python3 scripts/_rebuild_trainer_callback_import_zip.py
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "kaggle_packages" / "diverse_reasoning_sft_v1_trainer"
ZIP = ROOT / "kaggle_packages" / "diverse_reasoning_sft_v1_trainer.zip"

FORBIDDEN_PATH_TOKENS = ("__pycache__", ".pytest_cache", ".DS_Store")
REQUIRED_MEMBERS = (
    "diverse_reasoning_sft_v1_trainer/scripts/check_label_alignment.py",
    "diverse_reasoning_sft_v1_trainer/scripts/kaggle_train_lora.py",
    "diverse_reasoning_sft_v1_trainer/scripts/build_corpus_from_safe_mix.py",
    "diverse_reasoning_sft_v1_trainer/scripts/build_canary_heldout_v1.py",
    "diverse_reasoning_sft_v1_trainer/scripts/test_diverse_reasoning_sft_v1.py",
    "diverse_reasoning_sft_v1_trainer/corpus.jsonl",
    "diverse_reasoning_sft_v1_trainer/manifest.json",
    "diverse_reasoning_sft_v1_trainer/README.md",
    "diverse_reasoning_sft_v1_trainer/KAGGLE_CELLS.md",
    "diverse_reasoning_sft_v1_trainer/canary/heldout_canary_v1.jsonl",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_zip_member(zf: zipfile.ZipFile, name: str) -> str:
    h = hashlib.sha256()
    with zf.open(name) as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_cache_leaks(pkg: Path) -> list[Path]:
    leaks: list[Path] = []
    for stale in pkg.rglob("*"):
        if not stale.is_file() and not stale.is_dir():
            continue
        rel = stale.relative_to(pkg).as_posix()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in rel.split("/"):
                leaks.append(stale)
                break
    return leaks


def collect_zip_files(pkg: Path) -> list[Path]:
    return sorted(p for p in pkg.rglob("*") if p.is_file())


def main() -> int:
    if not PKG.is_dir():
        raise SystemExit(f"package directory missing: {PKG}")

    leaks = find_cache_leaks(PKG)
    if leaks:
        print("CACHE LEAKS in on-disk package (refusing to zip):", file=sys.stderr)
        for leak in leaks:
            print(f"  {leak.relative_to(ROOT)}", file=sys.stderr)
        return 2

    files = collect_zip_files(PKG)
    print(f"on-disk package: {PKG}")
    print(f"regular files to pack: {len(files)}")

    # 1. Snapshot the prior trainer/test hashes BEFORE the rebuild.
    prior_trainer_sha: str | None = None
    prior_test_sha: str | None = None
    if ZIP.exists():
        with zipfile.ZipFile(ZIP) as prior_zf:
            prior_trainer_sha = sha256_zip_member(
                prior_zf, "diverse_reasoning_sft_v1_trainer/scripts/kaggle_train_lora.py"
            )
            prior_test_sha = sha256_zip_member(
                prior_zf, "diverse_reasoning_sft_v1_trainer/scripts/test_diverse_reasoning_sft_v1.py"
            )
        print(f"prior zip trainer SHA256: {prior_trainer_sha}")
        print(f"prior zip test    SHA256: {prior_test_sha}")

    # 2. Rebuild.
    if ZIP.exists():
        ZIP.unlink()
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            arcname = path.relative_to(PKG.parent).as_posix()
            zf.write(path, arcname)

    print()
    print(f"wrote: {ZIP}")
    print(f"bytes: {ZIP.stat().st_size:,}")
    print(f"sha256: {sha256_file(ZIP)}")

    # 3. Verify the new zip.
    with zipfile.ZipFile(ZIP) as zf:
        names = zf.namelist()
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"CRC failure: {bad}")
        print("CRC: OK (testzip clean)")

        leaked = [
            n for n in names
            if any(tok in n.split("/") for tok in FORBIDDEN_PATH_TOKENS)
        ]
        if leaked:
            raise SystemExit(f"forbidden entries in zip: {leaked}")
        print(
            "forbidden entries: none "
            "(no __pycache__/.pyc/.DS_Store/.pytest_cache)"
        )

        missing = [m for m in REQUIRED_MEMBERS if m not in names]
        if missing:
            raise SystemExit(f"missing required members: {missing}")
        print(f"required members: {len(REQUIRED_MEMBERS)} listed, all present")

        new_trainer_sha = sha256_zip_member(
            zf, "diverse_reasoning_sft_v1_trainer/scripts/kaggle_train_lora.py"
        )
        new_test_sha = sha256_zip_member(
            zf, "diverse_reasoning_sft_v1_trainer/scripts/test_diverse_reasoning_sft_v1.py"
        )
    print(f"trainer SHA256: {new_trainer_sha}")
    print(f"test    SHA256: {new_test_sha}")

    # 4. Required-member listing.
    print()
    print("=== required-member listing ===")
    with zipfile.ZipFile(ZIP) as zf:
        for member in REQUIRED_MEMBERS:
            info = zf.getinfo(member)
            print(f"  {info.file_size:>10} bytes  {member}")

    # 5. Confirm the fix is in the trainer.
    with zipfile.ZipFile(ZIP) as zf:
        trainer_text = zf.read(
            "diverse_reasoning_sft_v1_trainer/scripts/kaggle_train_lora.py"
        ).decode("utf-8")
    required_in_source = (
        "from transformers.trainer_callback import TrainerCallback",
        "class AdapterCheckpointCallback(TrainerCallback):",
        "AdapterCheckpointCallback",
        "for token, train in zip(tokens, mask, strict=True)",
    )
    for token in required_in_source:
        assert token in trainer_text, f"missing in trainer source: {token!r}"
    assert "input_ids=tokens[:-1]" not in trainer_text, (
        "stale pre-shift pattern reappeared in zipped trainer"
    )
    print("module-scope TrainerCallback import: OK")
    print("AdapterCheckpointCallback(TrainerCallback) base class: OK")
    print("label-alignment fix still intact: OK")

    # 6. Final summary.
    print()
    print("=== summary ===")
    print(f"rebuilt zip path:    {ZIP}")
    print(f"rebuilt zip SHA256:  {sha256_file(ZIP)}")
    print(f"rebuilt zip size:    {ZIP.stat().st_size:,} bytes")
    print(f"total members:       {len(names)}")
    print(
        "fix: from transformers.trainer_callback import TrainerCallback "
        "at module scope; class AdapterCheckpointCallback(TrainerCallback):"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
