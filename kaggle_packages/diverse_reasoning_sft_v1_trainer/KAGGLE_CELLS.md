# diverse_reasoning_sft_v1 — Kaggle notebook cells

Modeled directly on the proven bit-specialist notebook
(`reference/working_bit_specialist_notebook.ipynb`). Upload this package as the
Kaggle dataset **`diverse-sft-v1-sweep`** before running.

Inputs expected on Kaggle:

- `/kaggle/input/datasets/satyasrinivasanandh/nemotron-mamba-offline-wheels` — proven offline wheels
- `/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1-sweep` — this trainer package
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

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1-sweep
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

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1-sweep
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
rm -f /kaggle/working/diverse_sft_v1_train.log
rm -f /kaggle/working/diverse_sft_v1_canary_results.json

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
  --diagnostics-json /kaggle/working/diverse_sft_v1_diagnostics.json \
  --run-canary-eval \
  --canary-steps "0,5,10,20,40" \
  --canary-max-new-tokens 512 \
  --canary-results-json /kaggle/working/diverse_sft_v1_canary_results.json \
  2>&1 | tee /kaggle/working/diverse_sft_v1_train.log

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
ls -la /kaggle/working/diverse_sft_v1_canary_results.json
```

The `[canary]` lines in the training log report held-out accuracy on the 32
committed canary prompts (`canary/heldout_canary_v1.jsonl`) at steps
0/5/10/20/40. They are read-only diagnostics: greedy decoding on the
already-loaded model, no second model load, no effect on training. A
`[canary-warning]` line flags a catastrophic drop (accuracy < 0.5 × baseline
or ≤ baseline − 0.35) but never stops training unless `--canary-fail-fast`
is passed.

## Optional — tiny canary-only smoke (one step, 2 new tokens)

Validates the canary code path cheaply (~3–4 min of generation on top of the
one-step smoke). Run instead of Cell 3 only if you want to exercise the
canary machinery before the full run; the proven Cell 3 smoke is unchanged.

```bash
%%bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1-sweep
ADAPTER_DIR=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086

TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)
TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")

rm -rf /kaggle/working/normalized_adapter_*
rm -rf /kaggle/working/diverse_sft_v1_smoke_adapter
rm -f /kaggle/working/diverse_sft_v1_smoke.zip
rm -f /kaggle/working/diverse_sft_v1_smoke_diagnostics.json
rm -f /kaggle/working/diverse_sft_v1_canary_smoke.json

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
  --diagnostics-json /kaggle/working/diverse_sft_v1_smoke_diagnostics.json \
  --run-canary-eval \
  --canary-steps "0,1" \
  --canary-max-new-tokens 2 \
  --canary-results-json /kaggle/working/diverse_sft_v1_canary_smoke.json

rm -rf /kaggle/working/diverse_sft_v1_smoke_adapter
rm -rf /kaggle/working/normalized_adapter_*

echo
echo "Canary smoke results:"
python3 -c "import json; d=json.load(open('/kaggle/working/diverse_sft_v1_canary_smoke.json')); print([ (r['step'], r['overall_correct'], r['overall_total'], round(r['runtime_seconds'],1)) for r in d['results'] ])"
```

With `--canary-max-new-tokens 2` every answer extraction fails (expected:
`format_failures=32`, accuracy 0); the point is to confirm both `[canary]`
blocks print, the JSON is written, and training/saving still succeed.

## Cell 6 — Full-Epoch Checkpoint Sweep — run only after label-fixed smoke gate

**Do not run this cell until the label-fixed one-step Kaggle score is sane.** The
sweep consumes a full pass over the packaged 1,600 rows (8 micro-batches per
optimizer step × 200 optimizer steps) and writes four adapter-only submission
zips under `/kaggle/working/diverse_sft_v1_checkpoints/`. The step-200 zip is
copied byte-identically to `/kaggle/working/submission.zip`.

Coverage map (assuming `per_device_train_batch_size=1` and
`gradient_accumulation_steps=8`, so 8 rows per optimizer step):

```text
step  50  →   400 rows consumed →  25% of corpus
step 100  →   800 rows consumed →  50% of corpus
step 150  → 1,200 rows consumed →  75% of corpus
step 200  → 1,600 rows consumed → 100% of corpus
```

This cell **does not** enable the canary evaluator — it is gated on
`--save-adapter-steps` only, so the optional diagnostic is never a blocker for
the sweep.

```bash
%%bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/diverse-sft-v1-sweep
ADAPTER_DIR=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086

TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/kaggle_train_lora.py" -print -quit)

if [ -z "$TRAINER_SCRIPT" ]; then
  echo "ERROR: Could not find scripts/kaggle_train_lora.py"
  exit 1
fi

TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")

rm -rf /kaggle/working/normalized_adapter_*
rm -rf /kaggle/working/diverse_sft_v1_adapter
rm -rf /kaggle/working/diverse_sft_v1_checkpoints

rm -f /kaggle/working/submission.zip
rm -f /kaggle/working/diverse_sft_v1_diagnostics.json
rm -f /kaggle/working/diverse_sft_v1_train.log

cd "$TRAINER_ROOT"

python3 -u scripts/kaggle_train_lora.py \
  --preset diverse_reasoning_sft_v1 \
  --adapter-zip "$ADAPTER_DIR" \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 \
  --max-steps 200 \
  --replay-length-policy fit_only \
  --replay-quota-mode public_proportional \
  --selection-seed 20260611 \
  --strict-adapter-validation \
  --save-adapter-steps "50,100,150,200" \
  --adapter-checkpoint-dir /kaggle/working/diverse_sft_v1_checkpoints \
  --output-dir /kaggle/working/diverse_sft_v1_adapter \
  --output-zip /kaggle/working/submission.zip \
  --diagnostics-json /kaggle/working/diverse_sft_v1_diagnostics.json \
  2>&1 | tee /kaggle/working/diverse_sft_v1_train.log

echo
echo "========== CHECKPOINT FILES =========="

ls -lh /kaggle/working/diverse_sft_v1_checkpoints

echo
echo "========== CHECKPOINT MANIFEST =========="

cat /kaggle/working/diverse_sft_v1_checkpoints/checkpoint_manifest.json

echo
echo "========== FINAL FILE =========="

ls -lh /kaggle/working/submission.zip
```

What to look for in the log:

- One `[sft-step] step=N loss=…` line per optimizer step (the existing compact
  per-step log, unchanged).
- One `[sft-checkpoint] step=50 rows=400 coverage=0.2500 zip=… sha256=…` line
  for each of the four save steps.
- Free-space report before and after every checkpoint save. The pre-save
  `free_bytes` line should be at least 5 GiB; if the cell aborts with
  `Insufficient disk space`, free `/kaggle/working` and retry.
- The final `/kaggle/working/submission.zip` SHA256 must equal the
  `step_0200_submission.zip` SHA256 in the manifest.

DO NOT LAUNCH THE SWEEP UNTIL THE LABEL-FIXED 1-STEP KAGGLE SCORE IS SANE.
