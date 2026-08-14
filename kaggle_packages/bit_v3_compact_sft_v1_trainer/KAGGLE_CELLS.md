# Kaggle Restart Cells

Use Kaggle dataset name `bit-v3-compact-sft-v1`.

## Cell 1: install proven offline wheels

```bash
set -euo pipefail
cd /kaggle/working
rm -rf bit_v3_compact_sft_v1_trainer
cp -R /kaggle/input/bit-v3-compact-sft-v1/bit_v3_compact_sft_v1_trainer .
cd bit_v3_compact_sft_v1_trainer

python3 -m pip install --no-index --find-links /kaggle/input/nemotron-vllm-mamba-wheelhouse/wheelhouse \
  -r requirements-kaggle-offline.txt
```

## Cell 2: verify callback inheritance and import-time help

```bash
set -euo pipefail
cd /kaggle/working/bit_v3_compact_sft_v1_trainer
python3 - <<'PY'
from scripts.kaggle_train_lora import AdapterCheckpointCallback, TrainerCallback
assert issubclass(AdapterCheckpointCallback, TrainerCallback)
print("OK AdapterCheckpointCallback inherits TrainerCallback")
PY
python3 scripts/kaggle_train_lora.py --help
```

## Cell 3: run dry-run gate

```bash
set -euo pipefail
cd /kaggle/working/bit_v3_compact_sft_v1_trainer
python3 scripts/kaggle_train_lora.py \
  --preset bit_v3_compact_sft_v1 \
  --dry-run \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --corpus-index corpus.jsonl \
  --corpus-dir corpus \
  --diagnostics-json /kaggle/working/bit_v3_compact_dry_run.json
```

This cell must print:

- `Selected rows: 1600`
- `Selected bit v3 compact rows: 800`
- `Selected replay rows: 800`
- `Legacy bit rows in replay: 0`
- `Gravity replay rows: >=80`
- `Selected rows over 4096 tokens: 0`
- `Truncated rows: 0`
- `Bit supervised-token share` between `0.20` and `0.25`
- prefix composition for steps `12,24,36,48,60`
- `step 12` prefix rows: `96`
- `step 24` prefix rows: `192`
- `step 36` prefix rows: `288`
- `step 48` prefix rows: `384`
- `step 60` prefix rows: `480`

Do not run the full training cell if this dry-run gate fails.

## Cell 4: run one-step smoke

```bash
set -euo pipefail
cd /kaggle/working/bit_v3_compact_sft_v1_trainer
rm -rf /kaggle/working/bit_v3_compact_smoke_adapter /kaggle/working/bit_v3_compact_smoke_checkpoints
python3 scripts/kaggle_train_lora.py \
  --preset bit_v3_compact_sft_v1 \
  --adapter-zip /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --corpus-index corpus.jsonl \
  --corpus-dir corpus \
  --max-steps 1 \
  --output-dir /kaggle/working/bit_v3_compact_smoke_adapter \
  --output-zip /kaggle/working/bit_v3_compact_smoke_submission.zip \
  --checkpoint-dir /kaggle/working/bit_v3_compact_smoke_checkpoints \
  --diagnostics-json /kaggle/working/bit_v3_compact_smoke_diagnostics.json \
  --strict-adapter-validation
```

## Cell 5: validate one-step smoke

```bash
set -euo pipefail
python3 - <<'PY'
import json, zipfile
from pathlib import Path

zip_path = Path("/kaggle/working/bit_v3_compact_smoke_submission.zip")
assert zip_path.is_file(), zip_path
with zipfile.ZipFile(zip_path) as zf:
    names = sorted(zf.namelist())
assert names == ["adapter_config.json", "adapter_model.safetensors"], names

report = json.loads(Path("/kaggle/working/bit_v3_compact_smoke_diagnostics.json").read_text())
assert not report["compatibility"]["errors"], report["compatibility"]["errors"]
print("OK one-step smoke zip and strict diagnostics")
PY
```

## Cell 6: run 60-step dense-checkpoint sweep

```bash
set -euo pipefail
cd /kaggle/working/bit_v3_compact_sft_v1_trainer
rm -rf /kaggle/working/bit_v3_compact_adapter /kaggle/working/bit_v3_compact_checkpoints
rm -f /kaggle/working/submission.zip /kaggle/working/bit_v3_compact_diagnostics.json

python3 scripts/kaggle_train_lora.py \
  --preset bit_v3_compact_sft_v1 \
  --adapter-zip /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --corpus-index corpus.jsonl \
  --corpus-dir corpus \
  --output-dir /kaggle/working/bit_v3_compact_adapter \
  --output-zip /kaggle/working/submission.zip \
  --checkpoint-dir /kaggle/working/bit_v3_compact_checkpoints \
  --diagnostics-json /kaggle/working/bit_v3_compact_diagnostics.json \
  --strict-adapter-validation
```

## Cell 7: validate all artifacts

```bash
set -euo pipefail
python3 - <<'PY'
import zipfile
from pathlib import Path

expected = [
    Path("/kaggle/working/bit_v3_compact_checkpoints/step_0012_submission.zip"),
    Path("/kaggle/working/bit_v3_compact_checkpoints/step_0024_submission.zip"),
    Path("/kaggle/working/bit_v3_compact_checkpoints/step_0036_submission.zip"),
    Path("/kaggle/working/bit_v3_compact_checkpoints/step_0048_submission.zip"),
    Path("/kaggle/working/submission.zip"),
]
for path in expected:
    assert path.is_file(), path
    with zipfile.ZipFile(path) as zf:
        names = sorted(zf.namelist())
    assert names == ["adapter_config.json", "adapter_model.safetensors"], (path, names)

assert not Path("/kaggle/working/bit_v3_compact_checkpoints/step_0060_submission.zip").exists()
assert not list(Path("/kaggle/working/bit_v3_compact_checkpoints").glob(".tmp_*"))
print("OK checkpoint and final artifact layout")
PY
```

## Cell 8: frozen-canary evaluation and checkpoint selection

Do not run this cell until `eval/manifest.json` has been updated to `"status":
"frozen"` with the package-local canary hash, record count, immutable source
provenance, and a hash of the prompt/rule overlap report. The evaluator refuses
to run otherwise.

```bash
set -euo pipefail
cd /kaggle/working/bit_v3_compact_sft_v1_trainer

python3 eval/kaggle_multi_adapter_inference.py \
  --package-root /kaggle/working/bit_v3_compact_sft_v1_trainer \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --compute-base-model-sha256 \
  --adapters \
    baseline_086=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip \
    step12=/kaggle/working/bit_v3_compact_checkpoints/step_0012_submission.zip \
    step24=/kaggle/working/bit_v3_compact_checkpoints/step_0024_submission.zip \
    step36=/kaggle/working/bit_v3_compact_checkpoints/step_0036_submission.zip \
    step48=/kaggle/working/bit_v3_compact_checkpoints/step_0048_submission.zip \
    step60=/kaggle/working/submission.zip \
  --output /kaggle/working/bit_v3_compact_local_eval.jsonl

python3 eval/score_outputs.py \
  --input /kaggle/working/bit_v3_compact_local_eval.jsonl \
  --output /kaggle/working/bit_v3_compact_local_eval_report.json
```
