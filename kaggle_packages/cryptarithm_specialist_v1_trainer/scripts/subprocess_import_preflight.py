#!/usr/bin/env python3
from __future__ import annotations

import importlib
import json
import sys


REQUIRED = ["torch", "vllm", "peft", "bitsandbytes", "mamba_ssm", "causal_conv1d"]


def main() -> int:
    result = {"python": sys.executable, "packages": {}}
    missing: list[str] = []
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
        except Exception as exc:
            missing.append(f"{name}: {exc!r}")
            continue
        result["packages"][name] = getattr(mod, "__version__", "unknown")
    try:
        from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
    except Exception as exc:
        missing.append(f"mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn: {exc!r}")
    else:
        _ = rmsnorm_fn
        result["packages"]["rmsnorm_fn"] = "OK"
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if missing:
        raise RuntimeError(
            "Subprocess interpreter cannot import required Kaggle packages with "
            f"{sys.executable}: " + "; ".join(missing)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
