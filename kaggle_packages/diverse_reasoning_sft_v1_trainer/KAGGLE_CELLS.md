# diverse_reasoning_sft_v1 — Kaggle notebook cells

Modeled directly on the proven bit-specialist notebook
(`reference/working_bit_specialist_notebook.ipynb`). Upload this package as the
Kaggle dataset **`diverse-sft-v1`** before running.

Inputs expected on Kaggle:

- `/kaggle/input/datasets/satyasrinivasanandh/nemotron-mamba-offline-wheels` — proven offline wheels
- `/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1` — this trainer package
- `/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086` — baseline adapter
- `/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1` — base model (trainer default)

Run the cells in order. Cell 3 is a one-step smoke; only run Cell 5 (the full
40-step training) after Cell 3 and Cell 4 succeed.

## Cell 1 — install the proven offline wheels

```bash
%%bash
set -euo pipefail

WHEEL_ROOT=/kaggle/input/datasets/satyasrinivasanandh/nemotron-mamba-offline-wheels

python3 -m pip install \
  --no-deps \
  --force-reinstall \
  $(find "$WHEEL_ROOT" -type f -name "*.whl" | sort)

python3 - <<'PY'
import torch
import causal_conv1d
import mamba_ssm

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("causal_conv1d:", causal_conv1d.__version__)
print("mamba_ssm:", mamba_ssm.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Dependency check passed.")
PY
```

## Cell 2 — clean old trainer outputs

```bash
%%bash
set -euo pipefail

rm -rf /kaggle/working/normalized_adapter_*
rm -rf /kaggle/working/*_adapter
rm -rf /kaggle/working/kaggle_lora_trainer_state

rm -f /kaggle/working/submission.zip
rm -f /kaggle/working/diverse_sft_v1_smoke.zip
rm -f /kaggle/working/diverse_sft_v1_smoke_diagnostics.json
rm -f /kaggle/working/diverse_sft_v1_diagnostics.json

echo "Disk space:"
df -h /kaggle/working
```

## Cell 3 — one-step SFT smoke

```bash
%%bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1
ADAPTER_DIR=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086

TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)

if [ -z "$TRAINER_SCRIPT" ]; then
  echo "ERROR: Could not find scripts/kaggle_train_lora.py"
  exit 1
fi

TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")

rm -rf /kaggle/working/normalized_adapter_*
rm -rf /kaggle/working/diverse_sft_v1_smoke_adapter
rm -f /kaggle/working/diverse_sft_v1_smoke.zip
rm -f /kaggle/working/diverse_sft_v1_smoke_diagnostics.json

cd "$TRAINER_ROOT"

python3 -u scripts/kaggle_train_lora.py \
  --preset diverse_reasoning_sft_v1 \
  --adapter-zip "$ADAPTER_DIR" \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 1 \
  --learning-rate 5e-6 \
  --max-steps 1 \
  --replay-length-policy fit_only \
  --replay-quota-mode public_proportional \
  --selection-seed 20260611 \
  --strict-adapter-validation \
  --output-dir /kaggle/working/diverse_sft_v1_smoke_adapter \
  --output-zip /kaggle/working/diverse_sft_v1_smoke.zip \
  --diagnostics-json /kaggle/working/diverse_sft_v1_smoke_diagnostics.json

rm -rf /kaggle/working/diverse_sft_v1_smoke_adapter
rm -rf /kaggle/working/normalized_adapter_*

echo
echo "Smoke output:"
ls -la /kaggle/working/diverse_sft_v1_smoke.zip
```

## Cell 4 — validate the smoke output zip

```bash
%%bash
set -euo pipefail

python3 - <<'PY'
import zipfile

path = "/kaggle/working/diverse_sft_v1_smoke.zip"
with zipfile.ZipFile(path) as archive:
    names = sorted(archive.namelist())
    assert archive.testzip() is None, "corrupt member in zip"
    assert names == ["adapter_config.json", "adapter_model.safetensors"], names
    for info in archive.infolist():
        print(f"{info.filename}: {info.file_size} bytes (CRC ok)")
print("Smoke zip validation passed:", path)
PY
```

## Cell 5 — full 40-step SFT training (run only after Cells 3–4 succeed)

```bash
%%bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1
ADAPTER_DIR=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086

TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)

if [ -z "$TRAINER_SCRIPT" ]; then
  echo "ERROR: Could not find scripts/kaggle_train_lora.py"
  exit 1
fi

TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")

rm -rf /kaggle/working/normalized_adapter_*
rm -rf /kaggle/working/diverse_sft_v1_adapter
rm -f /kaggle/working/submission.zip
rm -f /kaggle/working/diverse_sft_v1_diagnostics.json

cd "$TRAINER_ROOT"

python3 -u scripts/kaggle_train_lora.py \
  --preset diverse_reasoning_sft_v1 \
  --adapter-zip "$ADAPTER_DIR" \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 1 \
  --learning-rate 5e-6 \
  --max-steps 40 \
  --replay-length-policy fit_only \
  --replay-quota-mode public_proportional \
  --selection-seed 20260611 \
  --strict-adapter-validation \
  --output-dir /kaggle/working/diverse_sft_v1_adapter \
  --output-zip /kaggle/working/submission.zip \
  --diagnostics-json /kaggle/working/diverse_sft_v1_diagnostics.json

rm -rf /kaggle/working/diverse_sft_v1_adapter
rm -rf /kaggle/working/normalized_adapter_*

python3 - <<'PY'
import zipfile

path = "/kaggle/working/submission.zip"
with zipfile.ZipFile(path) as archive:
    names = sorted(archive.namelist())
    assert archive.testzip() is None, "corrupt member in zip"
    assert names == ["adapter_config.json", "adapter_model.safetensors"], names
    for info in archive.infolist():
        print(f"{info.filename}: {info.file_size} bytes (CRC ok)")
print("Final submission validation passed:", path)
PY

echo
echo "Saved output:"
ls -la /kaggle/working/submission.zip
```
