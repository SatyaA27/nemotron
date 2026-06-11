#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_pinned_requirements(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "==" not in line:
            raise ValueError(f"Requirement must be pinned with ==: {raw}")
        name, version = line.split("==", 1)
        rows.append((normalize(name.strip()), version.strip()))
    return rows


def wheel_index(wheelhouse: Path) -> dict[str, set[str]]:
    wheels = list(wheelhouse.rglob("*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No wheels found under {wheelhouse}")
    index: dict[str, set[str]] = {}
    for wheel in wheels:
        stem = wheel.name[:-4]
        parts = stem.split("-")
        if len(parts) < 2:
            continue
        name = normalize(parts[0])
        version = parts[1]
        index.setdefault(name, set()).add(version)
    return index


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--wheelhouse", type=Path, required=True)
    p.add_argument("--requirements", type=Path, required=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    reqs = parse_pinned_requirements(args.requirements)
    idx = wheel_index(args.wheelhouse)
    missing: list[str] = []
    for name, version in reqs:
        if version not in idx.get(name, set()):
            missing.append(f"{name}=={version}")
    if missing:
        raise RuntimeError(
            "Pinned requirements missing from wheelhouse: " + ", ".join(missing)
        )
    print(f"OK offline requirements: {len(reqs)} pinned wheels found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
