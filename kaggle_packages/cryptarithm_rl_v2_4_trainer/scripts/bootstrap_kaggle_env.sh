#!/usr/bin/env bash
set -euo pipefail

TRAINER_ROOT="${TRAINER_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WHEELHOUSE="${WHEELHOUSE:-/kaggle/input/datasets/satyasrinivasanandh/nemotron-vllm-mamba-wheelhouse/vllm_wheelhouse}"
REQ_FILE="${TRAINER_ROOT}/requirements-kaggle-offline.txt"
PYTHON_BIN="${PYTHON:-python}"

echo "Using Python interpreter: $("${PYTHON_BIN}" -c 'import sys; print(sys.executable)')"

export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

NVIDIA_LIBS="$("${PYTHON_BIN}" - <<'PY'
from pathlib import Path
roots = [
    Path("/usr/local/lib/python3.12/dist-packages/nvidia"),
    Path("/usr/lib/python3/dist-packages/nvidia"),
]
libs = []
for root in roots:
    if root.exists():
        libs.extend(str(p) for p in root.glob("**/lib") if p.is_dir())
print(":".join(dict.fromkeys(libs)))
PY
)"
if [[ -n "${NVIDIA_LIBS}" ]]; then
  export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH:-}"
fi

if [[ "${1:-}" != "--no-install" ]]; then
  if [[ ! -d "${WHEELHOUSE}" ]]; then
    echo "Missing offline wheelhouse: ${WHEELHOUSE}" >&2
    exit 2
  fi
  "${PYTHON_BIN}" -m pip uninstall -y torchao || true
  "${PYTHON_BIN}" "${TRAINER_ROOT}/scripts/validate_offline_requirements.py" --wheelhouse "${WHEELHOUSE}" --requirements "${REQ_FILE}"
  "${PYTHON_BIN}" -m pip install --no-index --find-links "${WHEELHOUSE}" -r "${REQ_FILE}"
fi

"${PYTHON_BIN}" "${TRAINER_ROOT}/scripts/apply_kaggle_compat_patches.py"
"${PYTHON_BIN}" "${TRAINER_ROOT}/scripts/preflight_kaggle.py" --trainer-root "${TRAINER_ROOT}" --wheelhouse "${WHEELHOUSE}"
