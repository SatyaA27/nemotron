# Cryptarithm RL v2.5 Kaggle Trainer

This package is RL-only. It accepts the baseline LoRA adapter as either a directory or a zip, performs vLLM rollouts and HF+PEFT training in separate subprocesses, writes resumable step state to `/kaggle/working/cryptarithm_rl_v2_5/state.json`, and builds:

```text
/kaggle/working/submission.zip
```

The submission zip contains exactly:

```text
adapter_config.json
adapter_model.safetensors
```

## Kaggle Cells

Run these cells from top to bottom in a fresh Kaggle RTX notebook with Internet disabled.

### 1. Offline Dependency Install

```bash
%%bash
set -euo pipefail

export TRAINER_ROOT=/kaggle/input/datasets/satyasrinivasanandh/cryptarithm-rl-v2-5-trainer/cryptarithm_rl_v2_5_trainer
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh"
```

### 2. Preflight

```bash
%%bash
set -euo pipefail

export TRAINER_ROOT=/kaggle/input/datasets/satyasrinivasanandh/cryptarithm-rl-v2-5-trainer/cryptarithm_rl_v2_5_trainer
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

python "$TRAINER_ROOT/scripts/preflight_kaggle.py" \
  --trainer-root "$TRAINER_ROOT" \
  --wheelhouse /kaggle/input/datasets/satyasrinivasanandh/nemotron-vllm-mamba-wheelhouse/vllm_wheelhouse \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --baseline-adapter /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086
```

### 3. Rollout-Only Smoke

```bash
%%bash
set -euo pipefail

export TRAINER_ROOT=/kaggle/input/datasets/satyasrinivasanandh/cryptarithm-rl-v2-5-trainer/cryptarithm_rl_v2_5_trainer
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

rm -rf /kaggle/working/cryptarithm_rl_v2_5_smoke
python "$TRAINER_ROOT/scripts/run_rollout_step.py" \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --adapter-dir /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086 \
  --corpus-jsonl "$TRAINER_ROOT/corpus.jsonl" \
  --problems-jsonl "$TRAINER_ROOT/problems.jsonl" \
  --categories cryptarithm_deduce cryptarithm_guess \
  --output-dir /kaggle/working/cryptarithm_rl_v2_5_smoke/rollout \
  --step 0 \
  --batch-size 4 \
  --max-num-seqs 2 \
  --max-tokens 512 \
  --gpu-memory-utilization 0.70 \
  --max-zero-advantage-retries 5 \
  --allow-zero-advantages
```

### 4. Training-Only Smoke

```bash
%%bash
set -euo pipefail

export TRAINER_ROOT=/kaggle/input/datasets/satyasrinivasanandh/cryptarithm-rl-v2-5-trainer/cryptarithm_rl_v2_5_trainer
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

python "$TRAINER_ROOT/scripts/run_training_step.py" \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --adapter-dir /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086 \
  --corpus-jsonl "$TRAINER_ROOT/corpus.jsonl" \
  --problems-jsonl "$TRAINER_ROOT/problems.jsonl" \
  --rollouts-in /kaggle/working/cryptarithm_rl_v2_5_smoke/rollout/rollouts.jsonl \
  --output-adapter-dir /kaggle/working/cryptarithm_rl_v2_5_smoke/train/adapter \
  --step 0 \
  --max-train-seqs 4 \
  --train-micro-batch-size 1 \
  --max-train-seq-length 8192 \
  --allow-zero-advantages
```

### 5. Tiny Sequential End-to-End

```bash
%%bash
set -euo pipefail

export TRAINER_ROOT=/kaggle/input/datasets/satyasrinivasanandh/cryptarithm-rl-v2-5-trainer/cryptarithm_rl_v2_5_trainer
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

rm -rf /kaggle/working/cryptarithm_rl_v2_5_tiny
python "$TRAINER_ROOT/scripts/run_rl_loop.py" \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --baseline-adapter /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086 \
  --run-dir /kaggle/working/cryptarithm_rl_v2_5_tiny \
  --corpus-jsonl "$TRAINER_ROOT/corpus.jsonl" \
  --problems-jsonl "$TRAINER_ROOT/problems.jsonl" \
  --categories cryptarithm_deduce cryptarithm_guess \
  --steps 1 \
  --batch-size 8 \
  --max-num-seqs 2 \
  --max-tokens 512 \
  --gpu-memory-utilization 0.70 \
  --max-zero-advantage-retries 5 \
  --train-micro-batch-size 1 \
  --max-train-seq-length 8192 \
  --keep-last-adapters 1 \
  --submission-zip /kaggle/working/cryptarithm_rl_v2_5_tiny_submission.zip \
  --allow-zero-advantages
```

### 6. Full RL Run

```bash
%%bash
set -euo pipefail

export TRAINER_ROOT=/kaggle/input/datasets/satyasrinivasanandh/cryptarithm-rl-v2-5-trainer/cryptarithm_rl_v2_5_trainer
source "$TRAINER_ROOT/scripts/bootstrap_kaggle_env.sh" --no-install

rm -rf /kaggle/working/cryptarithm_rl_v2_5
python "$TRAINER_ROOT/scripts/run_rl_loop.py" \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --baseline-adapter /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086 \
  --run-dir /kaggle/working/cryptarithm_rl_v2_5 \
  --corpus-jsonl "$TRAINER_ROOT/corpus.jsonl" \
  --problems-jsonl "$TRAINER_ROOT/problems.jsonl" \
  --categories cryptarithm_deduce cryptarithm_guess \
  --steps 12 \
  --batch-size 8 \
  --max-num-seqs 8 \
  --max-tokens 7680 \
  --gpu-memory-utilization 0.82 \
  --max-zero-advantage-retries 5 \
  --train-micro-batch-size 1 \
  --max-train-seq-length 8192 \
  --keep-last-adapters 1 \
  --submission-zip /kaggle/working/submission.zip
```

To resume after a notebook interruption, rerun the full cell with `--resume` and without deleting `/kaggle/working/cryptarithm_rl_v2_5`.
