"""Generate rule-induction augmentation datasets and reports."""

from __future__ import annotations

import argparse
import ast
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from augmenters.rule_induction import DEFAULT_CONFIG, generate_dataset, write_dataset


def _coerce_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return ast.literal_eval(value)
    except Exception:
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return dict(DEFAULT_CONFIG)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(path.read_text()) or {}
        return loaded
    except ModuleNotFoundError:
        pass

    # Tiny YAML subset parser for this repository's simple config shape.
    config: dict[str, Any] = {}
    current_map: dict[str, Any] | None = None
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line:
            continue
        if not raw_line.startswith(" ") and line.endswith(":"):
            key = line[:-1].strip()
            current_map = {}
            config[key] = current_map
            continue
        if not raw_line.startswith(" "):
            key, value = line.split(":", 1)
            config[key.strip()] = _coerce_scalar(value)
            current_map = None
            continue
        if current_map is not None:
            key, value = line.strip().split(":", 1)
            current_map[key.strip()] = _coerce_scalar(value)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/rule_induction.yaml")
    )
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--validation-count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train_count = (
        args.train_count
        if args.train_count is not None
        else int(config.get("train_count", DEFAULT_CONFIG["train_count"]))
    )
    validation_count = (
        args.validation_count
        if args.validation_count is not None
        else int(config.get("validation_count", DEFAULT_CONFIG["validation_count"]))
    )
    seed = (
        args.seed
        if args.seed is not None
        else int(config.get("seed", DEFAULT_CONFIG["seed"]))
    )

    result = generate_dataset(
        train_count=train_count,
        validation_count=validation_count,
        seed=seed,
        config=config,
    )
    write_dataset(result)

    family_counts = Counter(
        e.metadata["rule_family"] for e in result.train + result.validation
    )
    difficulty_counts = Counter(
        e.metadata["difficulty"] for e in result.train + result.validation
    )

    print(
        f"Generated {len(result.train)} train and {len(result.validation)} validation rule-induction examples"
    )
    print("Rule-family counts:")
    for family, count in sorted(family_counts.items()):
        print(f"  {family}: {count}")
    print("Difficulty counts:")
    for difficulty, count in sorted(difficulty_counts.items()):
        print(f"  {difficulty}: {count}")
    print(f"Reports written to {Path('reports')}")


if __name__ == "__main__":
    main()
