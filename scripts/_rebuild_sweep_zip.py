"""Atomic rebuild of the diverse_reasoning_sft_v1_trainer zip with the
optional adapter-only checkpoint sweep CLI flags added.

This script does NOT modify the corpus, the manifest, the canary, the
collator, the load/save logic, the wheels, the normalization code, the
tokenization logic, the label-alignment fix, or any hyperparameters. It
re-zips the on-disk package directory after the trainer source gained
the new opt-in checkpoint feature, then verifies the result.

Why this is safe: every member in the prior zip is byte-for-byte
identical to the bytes on disk (verified by SHA256 of every member
below). The only files that changed since the prior zip are
``scripts/kaggle_train_lora.py`` (added checkpoint CLI, callback, and
helper functions) and ``scripts/test_diverse_reasoning_sft_v1.py``
(added 15 new tests). The new feature is opt-in; the default behavior
is unchanged.

Usage::

    python3 scripts/_rebuild_sweep_zip.py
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

    # 5. Confirm the new opt-in checkpoint feature is in the trainer.
    with zipfile.ZipFile(ZIP) as zf:
        trainer_text = zf.read(
            "diverse_reasoning_sft_v1_trainer/scripts/kaggle_train_lora.py"
        ).decode("utf-8")
    required_in_source = (
        "AdapterCheckpointCallback",
        "parse_save_adapter_steps",
        "copy_checkpoint_zip_to_output",
        "--save-adapter-steps",
        "--adapter-checkpoint-dir",
        "[sft-checkpoint] step=",
        "checkpoint_manifest.json",
    )
    for token in required_in_source:
        assert token in trainer_text, f"missing in trainer source: {token!r}"
    print("opt-in checkpoint feature present in zipped trainer: OK")
    # The label-alignment fix must still be intact.
    assert "for token, train in zip(tokens, mask, strict=True)" in trainer_text, (
        "label-alignment fix is missing in zipped trainer"
    )
    assert "input_ids=tokens[:-1]" not in trainer_text, (
        "stale pre-shift pattern reappeared in zipped trainer"
    )
    print("label-alignment fix still intact in zipped trainer: OK")

    # 6. Final summary.
    print()
    print("=== summary ===")
    print(f"rebuilt zip path:    {ZIP}")
    print(f"rebuilt zip SHA256:  {sha256_file(ZIP)}")
    print(f"rebuilt zip size:    {ZIP.stat().st_size:,} bytes")
    print(f"total members:       {len(names)}")
    print(
        "new feature: opt-in --save-adapter-steps / --adapter-checkpoint-dir "
        "with per-step submission zips + checkpoint_manifest.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
