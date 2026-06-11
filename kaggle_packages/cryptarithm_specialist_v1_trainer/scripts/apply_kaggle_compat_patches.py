#!/usr/bin/env python3
from __future__ import annotations

import importlib
import inspect
import json
import py_compile
import re
from pathlib import Path


def _module_version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:
        return None
    return getattr(mod, "__version__", "unknown")


def _find_weight_converter():
    candidates = [
        "transformers.modeling_utils",
        "transformers.integrations.tensor_parallel",
        "transformers.integrations.sdpa_attention",
    ]
    for module_name in candidates:
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            continue
        obj = getattr(mod, "WeightConverter", None)
        if obj is not None:
            return module_name, obj
    return None, None


def patch_weight_converter_source() -> dict:
    module_name, cls = _find_weight_converter()
    if cls is None:
        return {"status": "not_found"}
    sig = inspect.signature(cls.__init__)
    if "distributed_operation" in sig.parameters:
        return {
            "status": "already_supported",
            "module": module_name,
            "signature": str(sig),
        }
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return {
            "status": "already_accepts_kwargs",
            "module": module_name,
            "signature": str(sig),
        }

    src = Path(inspect.getsourcefile(cls) or "")
    if not src.exists():
        raise RuntimeError(
            f"Could not find source file for {module_name}.WeightConverter"
        )
    text = src.read_text(encoding="utf-8")
    marker = "class WeightConverter"
    idx = text.find(marker)
    if idx < 0:
        raise RuntimeError(f"Could not locate class WeightConverter in {src}")
    tail = text[idx:]
    match = re.search(r"def __init__\(([^)]*)\):", tail)
    if not match:
        raise RuntimeError(f"Could not locate WeightConverter.__init__ in {src}")
    params = match.group(1)
    if "distributed_operation" in params:
        return {
            "status": "already_patched_text",
            "module": module_name,
            "file": str(src),
        }
    new_params = params.rstrip()
    if new_params.endswith(","):
        new_params += " distributed_operation=None"
    else:
        new_params += ", distributed_operation=None"
    patched_tail = (
        tail[: match.start()] + f"def __init__({new_params}):" + tail[match.end() :]
    )
    src.write_text(text[:idx] + patched_tail, encoding="utf-8")
    return {
        "status": "patched",
        "module": module_name,
        "file": str(src),
        "old_signature": str(sig),
    }


def patch_peft_transformers_weight_conversion() -> dict:
    try:
        mod = importlib.import_module("peft.utils.transformers_weight_conversion")
    except Exception as exc:
        return {"status": "import_failed", "error": repr(exc)}
    path = Path(mod.__file__ or "")
    if not path.exists():
        return {"status": "source_not_found"}
    text = path.read_text(encoding="utf-8")
    markers = [
        "new_conversion.distributed_operation = orig_conversion.distributed_operation",
        "new_conversion.quantization_operation = orig_conversion.quantization_operation",
    ]
    if all(marker in text for marker in markers):
        return {"status": "already_patched", "file": str(path)}

    pattern = re.compile(
        r"(?P<indent>[ \t]*)new_conversion = orig_conversion\.__class__\(\n"
        r"(?P=indent)    source_patterns=new_source_patterns,\n"
        r"(?P=indent)    target_patterns=new_target_patterns,\n"
        r"(?P=indent)    distributed_operation=orig_conversion\.distributed_operation,\n"
        r"(?P=indent)    quantization_operation=orig_conversion\.quantization_operation,\n"
        r"(?P=indent)    operations=peft_weight_operations,\n"
        r"(?P=indent)\)"
    )

    def replace(match: re.Match[str]) -> str:
        indent = match.group("indent")
        return (
            f"{indent}new_conversion = orig_conversion.__class__(\n"
            f"{indent}    source_patterns=new_source_patterns,\n"
            f"{indent}    target_patterns=new_target_patterns,\n"
            f"{indent}    operations=peft_weight_operations,\n"
            f"{indent})\n"
            f"{indent}new_conversion.distributed_operation = "
            f"orig_conversion.distributed_operation\n"
            f"{indent}new_conversion.quantization_operation = "
            f"orig_conversion.quantization_operation"
        )

    patched, count = pattern.subn(replace, text)
    if count == 0:
        return {
            "status": "pattern_not_found",
            "file": str(path),
            "message": "PEFT source is neither already patched nor in the expected original form.",
        }
    path.write_text(patched, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return {"status": "patched", "file": str(path), "count": count}


def main() -> int:
    peft_patch = patch_peft_transformers_weight_conversion()
    if peft_patch.get("status") == "pattern_not_found":
        raise RuntimeError(peft_patch["message"] + f" File: {peft_patch['file']}")
    result = {
        "transformers": _module_version("transformers"),
        "peft": _module_version("peft"),
        "peft_transformers_weight_conversion": peft_patch,
        "transformers_weight_converter": patch_weight_converter_source(),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
