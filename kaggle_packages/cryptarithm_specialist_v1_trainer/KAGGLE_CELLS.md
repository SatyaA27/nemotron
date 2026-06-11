# Kaggle Cells

Run these cells from top to bottom in a Kaggle RTX notebook with Internet
disabled. Paths are discovered dynamically from `/kaggle/input`; override any
variable before running a cell if your mount layout differs.

## 1. Offline Install

```bash
%%bash
set -euo pipefail

find_first_file() { find /kaggle/input -type f -path "$1" -print -quit; }
find_first_dir() { find /kaggle/input -type d -path "$1" -print -quit; }

TRAINER_SCRIPT=${TRAINER_SCRIPT:-$(find_first_file "*/scripts/kaggle_train_lora.py")}
if [ -z "$TRAINER_SCRIPT" ]; then
  echo "ERROR: could not find scripts/kaggle_train_lora.py under /kaggle/input"
  exit 1
fi
export TRAINER_ROOT=${TRAINER_ROOT:-$(dirname "$(dirname "$TRAINER_SCRIPT")")}
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh"
```

## 2. Preflight

```bash
%%bash
set -euo pipefail

find_first_file() { find /kaggle/input -type f -path "$1" -print -quit; }
find_first_dir() { find /kaggle/input -type d -path "$1" -print -quit; }

TRAINER_SCRIPT=${TRAINER_SCRIPT:-$(find_first_file "*/scripts/kaggle_train_lora.py")}
export TRAINER_ROOT=${TRAINER_ROOT:-$(dirname "$(dirname "$TRAINER_SCRIPT")")}
BASE_MODEL=${BASE_MODEL:-$(find_first_dir "*/nemotron-3-nano-30b-a3b-bf16/transformers/default/1")}
WHEELHOUSE=${WHEELHOUSE:-$(find_first_dir "*/vllm_wheelhouse")}
BASELINE_ADAPTER=${BASELINE_ADAPTER:-$(find_first_file "*/baseline_086.zip")}
if [ -z "$BASELINE_ADAPTER" ]; then
  BASELINE_ADAPTER=$(find_first_dir "*/baseline_086")
fi

source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

python "$TRAINER_ROOT/scripts/preflight_kaggle.py" \
  --trainer-root "$TRAINER_ROOT" \
  --wheelhouse "$WHEELHOUSE" \
  --base-model "$BASE_MODEL" \
  --baseline-adapter "$BASELINE_ADAPTER"
```

## 3. SFT Smoke

```bash
%%bash
set -euo pipefail

find_first_file() { find /kaggle/input -type f -path "$1" -print -quit; }
find_first_dir() { find /kaggle/input -type d -path "$1" -print -quit; }

TRAINER_SCRIPT=${TRAINER_SCRIPT:-$(find_first_file "*/scripts/kaggle_train_lora.py")}
export TRAINER_ROOT=${TRAINER_ROOT:-$(dirname "$(dirname "$TRAINER_SCRIPT")")}
BASE_MODEL=${BASE_MODEL:-$(find_first_dir "*/nemotron-3-nano-30b-a3b-bf16/transformers/default/1")}
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

python3 -u "$TRAINER_ROOT/scripts/kaggle_train_lora.py" \
  --preset cryptarithm_specialist_v1 \
  --dry-run \
  --base-model "$BASE_MODEL" \
  --corpus-index "$TRAINER_ROOT/corpus.jsonl" \
  --corpus-dir "$TRAINER_ROOT/corpus" \
  --target-count 800 \
  --replay-count 640 \
  --max-seq-length 8192 \
  --replay-length-policy fit_only \
  --replay-quota-mode public_proportional \
  --selection-seed 20260610 \
  --strict-adapter-validation
```

## 4. SFT Train (40-step safe run, 800 cryptarithm + 640 replay)

The default safe run uses a 55.6/44.4 target/replay ratio:

* 800 cryptarithm rows (400 deduce + 400 guess) selected with
  `--target-count 800`
* All 640 packaged replay rows retained with `--replay-count 640`
* 40 optimizer steps with `--max-steps 40`
* `--learning-rate 5e-6`
* The final zip is written to `/kaggle/working/submission.zip` so the
  downstream contest metric cell picks it up without renaming.

```bash
%%bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

find_first_file() { find /kaggle/input -type f -path "$1" -print -quit; }
find_first_dir() { find /kaggle/input -type d -path "$1" -print -quit; }

TRAINER_SCRIPT=${TRAINER_SCRIPT:-$(find_first_file "*/scripts/kaggle_train_lora.py")}
export TRAINER_ROOT=${TRAINER_ROOT:-$(dirname "$(dirname "$TRAINER_SCRIPT")")}
BASE_MODEL=${BASE_MODEL:-$(find_first_dir "*/nemotron-3-nano-30b-a3b-bf16/transformers/default/1")}
BASELINE_ADAPTER=${BASELINE_ADAPTER:-$(find_first_file "*/baseline_086.zip")}
if [ -z "$BASELINE_ADAPTER" ]; then
  BASELINE_ADAPTER=$(find_first_dir "*/baseline_086")
fi

# Default safe outputs. Override with SFT_DIR / SFT_ZIP / SFT_DIAGNOSTICS
# if you want them to land somewhere else; the contest metric cell reads
# /kaggle/working/submission.zip by default so the canonical zip path
# is the default.
SFT_DIR=${SFT_DIR:-/kaggle/working/cryptarithm_specialist_v1_sft_adapter}
SFT_ZIP=${SFT_ZIP:-/kaggle/working/submission.zip}
SFT_DIAGNOSTICS=${SFT_DIAGNOSTICS:-/kaggle/working/cryptarithm_specialist_v1_sft_diagnostics.json}

source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

rm -rf "$SFT_DIR" /kaggle/working/normalized_adapter_*
rm -f "$SFT_ZIP" "$SFT_DIAGNOSTICS"

python3 -u "$TRAINER_ROOT/scripts/kaggle_train_lora.py" \
  --preset cryptarithm_specialist_v1 \
  --adapter-zip "$BASELINE_ADAPTER" \
  --base-model "$BASE_MODEL" \
  --corpus-index "$TRAINER_ROOT/corpus.jsonl" \
  --corpus-dir "$TRAINER_ROOT/corpus" \
  --target-count 800 \
  --replay-count 640 \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 1 \
  --learning-rate 5e-6 \
  --max-steps 40 \
  --replay-length-policy fit_only \
  --replay-quota-mode public_proportional \
  --selection-seed 20260610 \
  --strict-adapter-validation \
  --output-dir "$SFT_DIR" \
  --output-zip "$SFT_ZIP" \
  --diagnostics-json "$SFT_DIAGNOSTICS"

ls -lh "$SFT_ZIP" "$SFT_DIAGNOSTICS"
```

> Optional safer configurations. The packaged corpus already contains
> enough unique replay rows (8,037 more in the source corpus are not in
> the package) to safely package more if a future run needs them. The
> default safe run above does not need any of this. These are documented
> for the next iteration.
>
> * **More conservative 50/50 split** (requires at least 800 unique
>   replay rows in the package, which is the current state):
>   `--target-count 800 --replay-count 800 --max-steps 50`.
> * **Retention-heavy split** (requires at least 1,024 unique replay
>   rows, achievable by repackaging): `--target-count 800
>   --replay-count 1024 --max-steps 50`.
>
> Both require packaging more replay rows first; the current shipped
> corpus caps at 640 unique replay rows and so the script will refuse
> `--replay-count 800` unless `--allow-replay-oversampling` is also
> passed (which is intentionally opt-in).

## 5. Validate SFT Zip

```bash
%%bash
set -euo pipefail

SFT_ZIP=${SFT_ZIP:-/kaggle/working/submission.zip}

python3 - "$SFT_ZIP" <<'PY'
import hashlib
import json
import sys
import zipfile
from pathlib import Path

zip_path = Path(sys.argv[1])
if not zip_path.is_file():
    raise SystemExit(f"missing: {zip_path}")

with zipfile.ZipFile(zip_path) as zf:
    names = sorted(n for n in zf.namelist() if not n.endswith("/"))
    assert names == ["adapter_config.json", "adapter_model.safetensors"], names
    config = json.loads(zf.read("adapter_config.json"))
    rank = config.get("r") or config.get("rank")
    assert isinstance(rank, int) and 0 < rank <= 32, rank
    targets = set(config.get("target_modules") or [])
    expected = {
        "down_proj", "in_proj", "k_proj", "lm_head",
        "o_proj", "out_proj", "q_proj", "up_proj", "v_proj",
    }
    assert expected.issubset(targets), expected - targets

sha = hashlib.sha256()
with zip_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        sha.update(chunk)

print(f"path:    {zip_path}")
print(f"size:    {zip_path.stat().st_size:,} bytes")
print(f"sha256:  {sha.hexdigest()}")
print(f"rank:    {rank}")
print(f"keys:    {names}")
print("OK submission zip is well-formed")
PY
```

## 6. RL Rollout Smoke From SFT

```bash
%%bash
set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH=/tmp/triton/backends/nvidia/bin/ptxas

find_first_file() { find /kaggle/input -type f -path "$1" -print -quit; }
find_first_dir() { find /kaggle/input -type d -path "$1" -print -quit; }

TRAINER_SCRIPT=${TRAINER_SCRIPT:-$(find_first_file "*/scripts/train_rl.py")}
export TRAINER_ROOT=${TRAINER_ROOT:-$(dirname "$(dirname "$TRAINER_SCRIPT")")}
BASE_MODEL=${BASE_MODEL:-$(find_first_dir "*/nemotron-3-nano-30b-a3b-bf16/transformers/default/1")}
SFT_BASELINE_ADAPTER=${SFT_BASELINE_ADAPTER:-/kaggle/working/cryptarithm_specialist_v1_sft_submission.zip}

source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

rm -rf /kaggle/working/cryptarithm_specialist_v1_rl_smoke
python3 -u "$TRAINER_ROOT/scripts/train_rl.py" \
  --baseline-adapter "$SFT_BASELINE_ADAPTER" \
  --base-model "$BASE_MODEL" \
  --output-dir /kaggle/working/cryptarithm_specialist_v1_rl_smoke \
  --corpus-jsonl "$TRAINER_ROOT/corpus.jsonl" \
  --problems-jsonl "$TRAINER_ROOT/train.csv" \
  --steps 1 \
  --batch-size 8 \
  --replay-fraction 0.25 \
  --max-seq-length 8192 \
  --max-tokens 7680 \
  --temperature 0.0 \
  --max-zero-advantage-retries 5 \
  --categories cryptarithm_deduce cryptarithm_guess \
  --strict-adapter-validation \
  --vllm-only \
  --rollouts-out /kaggle/working/cryptarithm_specialist_v1_rl_smoke_rollouts.jsonl

ls -lh /kaggle/working/cryptarithm_specialist_v1_rl_smoke*
```

## 7. RL Train From SFT

```bash
%%bash
set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH=/tmp/triton/backends/nvidia/bin/ptxas

find_first_file() { find /kaggle/input -type f -path "$1" -print -quit; }
find_first_dir() { find /kaggle/input -type d -path "$1" -print -quit; }

TRAINER_SCRIPT=${TRAINER_SCRIPT:-$(find_first_file "*/scripts/train_rl.py")}
export TRAINER_ROOT=${TRAINER_ROOT:-$(dirname "$(dirname "$TRAINER_SCRIPT")")}
BASE_MODEL=${BASE_MODEL:-$(find_first_dir "*/nemotron-3-nano-30b-a3b-bf16/transformers/default/1")}
SFT_BASELINE_ADAPTER=${SFT_BASELINE_ADAPTER:-/kaggle/working/cryptarithm_specialist_v1_sft_submission.zip}
RL_SUBMISSION_ZIP=${RL_SUBMISSION_ZIP:-/kaggle/working/submission.zip}

source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

rm -rf /kaggle/working/cryptarithm_specialist_v1_rl
rm -f "$RL_SUBMISSION_ZIP"
python3 -u "$TRAINER_ROOT/scripts/train_rl.py" \
  --baseline-adapter "$SFT_BASELINE_ADAPTER" \
  --base-model "$BASE_MODEL" \
  --output-dir /kaggle/working/cryptarithm_specialist_v1_rl \
  --corpus-jsonl "$TRAINER_ROOT/corpus.jsonl" \
  --problems-jsonl "$TRAINER_ROOT/train.csv" \
  --steps 12 \
  --batch-size 8 \
  --learning-rate 5e-6 \
  --replay-fraction 0.25 \
  --max-seq-length 8192 \
  --max-train-seq-length 2048 \
  --max-tokens 7680 \
  --temperature 0.0 \
  --max-zero-advantage-retries 5 \
  --train-micro-batch-size 1 \
  --keep-last-adapters 1 \
  --submission-zip "$RL_SUBMISSION_ZIP" \
  --categories cryptarithm_deduce cryptarithm_guess \
  --strict-adapter-validation

ls -lh "$RL_SUBMISSION_ZIP"
```

To resume after a notebook interruption, rerun the RL training cell with
`--resume` added and without deleting `/kaggle/working/cryptarithm_specialist_v1_rl`.
