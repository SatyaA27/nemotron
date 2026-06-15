# cryptarithm_replay_30_70_v1 - Kaggle restart cells

Upload this directory as the private Kaggle dataset
`crypt-replay-30-70-v1`.

Expected inputs:

- `/kaggle/input/datasets/satyasrinivasanandh/nemotron-mamba-offline-wheels`
- `/kaggle/input/datasets/satyasrinivasanandh/crypt-replay-30-70-v1`
- `/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086`
- `/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1`

## Cell 1 - wheel install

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

## Cell 2 - callback patch check

The package already includes the proven import-time callback fix. This cell
does not patch unless the package is wrong; in that case it fails loudly.

```bash
%%bash
set -euo pipefail

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/crypt-replay-30-70-v1
TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)

python3 - "$TRAINER_SCRIPT" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text()
required = [
    "from transformers.trainer_callback import TrainerCallback",
    "class AdapterCheckpointCallback(TrainerCallback):",
]
missing = [needle for needle in required if needle not in text]
if missing:
    raise SystemExit(f"callback patch still required; missing: {missing}")
print("Callback patch not required:", path)
PY
```

## Cell 3 - dry-run gate

This validates paths, deterministic selection, token counts, supervised-token
counts, and checkpoint-prefix composition without loading the model.

```bash
%%bash
set -euo pipefail

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/crypt-replay-30-70-v1
BASE_MODEL=/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1
TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)
TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")
LOG=/kaggle/working/crypt30_replay70_dry_run.log

cd "$TRAINER_ROOT"

python3 -u scripts/kaggle_train_lora.py \
  --preset cryptarithm_replay_30_70_v1 \
  --dry-run \
  --base-model "$BASE_MODEL" \
  --corpus-index corpus.jsonl \
  --corpus-dir corpus \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 \
  --max-steps 60 \
  --selection-seed 20260612 \
  2>&1 | tee "$LOG"

grep -F "Selected rows: 1600" "$LOG"
grep -F "Selected cryptarithm rows: 480" "$LOG"
grep -F "Selected replay rows: 1120" "$LOG"
grep -F "step 10: rows=80, cryptarithm=24, replay=56" "$LOG"
grep -F "step 60: rows=480, cryptarithm=144, replay=336" "$LOG"

echo "Dry-run gate passed."
```

## Cell 4 - short 60-step training sweep

Does not delete earlier checkpoint directories. If a previous directory exists,
it is moved aside with a timestamp before the new run starts.

```bash
%%bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/crypt-replay-30-70-v1
ADAPTER_DIR=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086
TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)
TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")
CHECKPOINT_DIR=/kaggle/working/crypt30_replay70_checkpoints

rm -rf /kaggle/working/normalized_adapter_*
rm -rf /kaggle/working/crypt30_replay70_adapter
rm -f /kaggle/working/submission.zip
rm -f /kaggle/working/crypt30_replay70_diagnostics.json
rm -f /kaggle/working/crypt30_replay70_train.log

if [ -d "$CHECKPOINT_DIR" ]; then
  mv "$CHECKPOINT_DIR" "${CHECKPOINT_DIR}_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$CHECKPOINT_DIR"

cd "$TRAINER_ROOT"

python3 -u scripts/kaggle_train_lora.py \
  --preset cryptarithm_replay_30_70_v1 \
  --adapter-zip "$ADAPTER_DIR" \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 \
  --max-steps 60 \
  --replay-length-policy fit_only \
  --replay-quota-mode available_proportional \
  --selection-seed 20260612 \
  --save-adapter-steps 10,20,30,40,50,60 \
  --adapter-checkpoint-dir "$CHECKPOINT_DIR" \
  --strict-adapter-validation \
  --output-dir /kaggle/working/crypt30_replay70_adapter \
  --output-zip /kaggle/working/submission.zip \
  --diagnostics-json /kaggle/working/crypt30_replay70_diagnostics.json \
  2>&1 | tee /kaggle/working/crypt30_replay70_train.log

rm -rf /kaggle/working/crypt30_replay70_adapter
rm -rf /kaggle/working/normalized_adapter_*

ls -lh "$CHECKPOINT_DIR"
ls -lh /kaggle/working/submission.zip
```

## Cell 5 - checkpoint validation

```bash
%%bash
set -euo pipefail

CHECKPOINT_DIR=/kaggle/working/crypt30_replay70_checkpoints

python3 - <<'PY'
from pathlib import Path
import json
import zipfile

checkpoint_dir = Path("/kaggle/working/crypt30_replay70_checkpoints")
expected = [
    "step_0010_submission.zip",
    "step_0020_submission.zip",
    "step_0030_submission.zip",
    "step_0040_submission.zip",
    "step_0050_submission.zip",
    "step_0060_submission.zip",
]
actual = sorted(path.name for path in checkpoint_dir.glob("step_*_submission.zip"))
assert actual == expected, actual
assert not list(checkpoint_dir.glob(".tmp_step_*")), "temporary adapter dirs remain"

for name in expected:
    path = checkpoint_dir / name
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None, f"corrupt zip: {path}"
        members = sorted(archive.namelist())
        assert members == ["adapter_config.json", "adapter_model.safetensors"], members
        print(name, [(info.filename, info.file_size) for info in archive.infolist()])

manifest = json.loads((checkpoint_dir / "checkpoint_manifest.json").read_text())
assert [entry["step"] for entry in manifest["checkpoints"]] == [10, 20, 30, 40, 50, 60]
assert [entry["rows_consumed"] for entry in manifest["checkpoints"]] == [80, 160, 240, 320, 400, 480]
print("Checkpoint validation passed.")
PY
```
