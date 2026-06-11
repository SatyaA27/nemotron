"""Atomic rebuild of the SFT trainer zip after script-level patches.

Does NOT regenerate the corpus, replay mix, or training rows. It only
re-zips the existing on-disk package contents so the zip stays in sync
with the source-of-truth directory.

Usage::

    python3 scripts/_rebuild_specialist_zip.py
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "kaggle_packages" / "cryptarithm_specialist_v1_trainer"
ZIP = ROOT / "kaggle_packages" / "cryptarithm_specialist_v1_trainer.zip"


def main() -> int:
    for stale in PKG.rglob("__pycache__"):
        raise SystemExit(f"__pycache__ present in package: {stale}")
    for stale in PKG.rglob(".pytest_cache"):
        raise SystemExit(f".pytest_cache present in package: {stale}")
    if ZIP.exists():
        ZIP.unlink()
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PKG.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(PKG.parent).as_posix())
    with zipfile.ZipFile(ZIP) as zf:
        bad = [n for n in zf.namelist() if "__pycache__" in n or ".pytest_cache" in n]
        if bad:
            raise SystemExit(f"cache entries in zip: {bad}")
        names = zf.namelist()
    h = hashlib.sha256()
    with ZIP.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    print(f"zip: {ZIP}")
    print(f"bytes: {ZIP.stat().st_size:,}")
    print(f"sha256: {h.hexdigest()}")
    print(f"entries: {len(names)}")
    print(f"first 5: {names[:5]}")
    print(f"last 5: {names[-5:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
