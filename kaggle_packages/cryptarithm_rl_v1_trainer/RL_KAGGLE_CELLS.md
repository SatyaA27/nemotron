# RL Kaggle Cells

Keep your old notebook's offline wheel install cell. Use this cleanup cell and
then run the smoke cell before the full RL train.

## Cleanup

```bash
%%bash
set -euo pipefail

rm -rf /kaggle/working/cryptarithm_rl_v1*
rm -rf /kaggle/working/normalized_adapter_*

df -h /kaggle/working
```

## RL Smoke

```bash
%%bash
set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH=/tmp/triton/backends/nvidia/bin/ptxas

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/nemotron-cryptarithm-rl-v1-trainer
BASELINE_ZIP=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip

TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/train_rl.py" -print -quit)
if [ -z "$TRAINER_SCRIPT" ]; then
  echo "ERROR: Could not find scripts/train_rl.py"
  exit 1
fi
TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")
cd "$TRAINER_ROOT"

python3 -u scripts/train_rl.py \
  --baseline-adapter "$BASELINE_ZIP" \
  --output-dir /kaggle/working/cryptarithm_rl_v1_smoke \
  --corpus-jsonl corpus.jsonl \
  --problems-jsonl train.csv \
  --steps 1 \
  --batch-size 8 \
  --replay-fraction 0.25 \
  --max-seq-length 8192 \
  --max-tokens 7680 \
  --temperature 0.0 \
  --categories cryptarithm_deduce cryptarithm_guess \
  --strict-adapter-validation \
  --vllm-only \
  --rollouts-out /kaggle/working/cryptarithm_rl_v1_smoke_rollouts.jsonl

ls -lh /kaggle/working/cryptarithm_rl_v1_smoke*
```

## RL Train

```bash
%%bash
set -euo pipefail

export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export TRITON_PTXAS_PATH=/tmp/triton/backends/nvidia/bin/ptxas

TRAINER_DATASET=/kaggle/input/datasets/satyasrinivasanandh/nemotron-cryptarithm-rl-v1-trainer
BASELINE_ZIP=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip

TRAINER_SCRIPT=$(find "$TRAINER_DATASET" -type f -path "*/scripts/train_rl.py" -print -quit)
if [ -z "$TRAINER_SCRIPT" ]; then
  echo "ERROR: Could not find scripts/train_rl.py"
  exit 1
fi
TRAINER_ROOT=$(dirname "$(dirname "$TRAINER_SCRIPT")")
cd "$TRAINER_ROOT"

python3 -u scripts/train_rl.py \
  --baseline-adapter "$BASELINE_ZIP" \
  --output-dir /kaggle/working/cryptarithm_rl_v1 \
  --corpus-jsonl corpus.jsonl \
  --problems-jsonl train.csv \
  --steps 60 \
  --batch-size 16 \
  --learning-rate 5e-6 \
  --replay-fraction 0.25 \
  --max-seq-length 8192 \
  --max-tokens 7680 \
  --temperature 0.0 \
  --categories cryptarithm_deduce cryptarithm_guess \
  --strict-adapter-validation

python3 scripts/build_submission.py \
  --adapter-dir /kaggle/working/cryptarithm_rl_v1 \
  --output-zip /kaggle/working/cryptarithm_rl_v1_submission.zip

ls -lh /kaggle/working/cryptarithm_rl_v1_submission.zip
```
