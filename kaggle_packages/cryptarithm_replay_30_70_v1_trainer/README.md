# cryptarithm_replay_30_70_v1 trainer

Standalone Kaggle SFT trainer package for a replay-heavy cryptarithm sweep.
It is a separate package from `diverse_reasoning_sft_v1_trainer`.

## Data mix

| bucket | rows | fraction |
|---|---:|---:|
| cryptarithm_deduce | 320 | 20% |
| cryptarithm_guess | 160 | 10% |
| replay | 1120 | 70% |
| total | 1600 | 100% |

Replay excludes `cryptarithm_deduce` and `cryptarithm_guess`. The replay
allocation is deterministic and proportional across byte-copyable existing
replay rows:

| category | rows |
|---|---:|
| bit_manipulation | 254 |
| cipher | 293 |
| equation_numeric_deduce | 100 |
| equation_numeric_guess | 4 |
| gravity | 176 |
| numeral | 113 |
| unit_conversion | 180 |

See `manifest.json` for exact row, token, supervised-token, and provenance
reporting.

## Contents

- `scripts/kaggle_train_lora.py` - SFT trainer with the
  `cryptarithm_replay_30_70_v1` preset.
- `scripts/build_corpus_replay_30_70.py` - local data-prep script; not used on
  Kaggle.
- `scripts/test_cryptarithm_replay_30_70_v1.py` - focused local tests.
- `scripts/check_label_alignment.py` - optional read-only label diagnostic.
- `selection_preview/selected_rows.jsonl` - deterministic source-row selection.
- `corpus.jsonl`, `corpus/` - packaged deterministic 1600-row corpus.
- `manifest.json` - composition and provenance report.
- `KAGGLE_CELLS.md` - notebook cells for dataset `crypt-replay-30-70-v1`.

## Preset defaults

```text
preset                         cryptarithm_replay_30_70_v1
starting adapter                baseline_086
max_seq_length                  8192
per_device_train_batch_size     1
gradient_accumulation_steps     8
learning_rate                   5e-6
max_steps                       60
selection_seed                  20260612
save_adapter_steps              10,20,30,40,50,60
adapter_checkpoint_dir          /kaggle/working/crypt30_replay70_checkpoints
```

At optimizer steps 10, 20, 30, 40, 50, and 60, the callback writes
submission-ready zips named `step_0010_submission.zip` through
`step_0060_submission.zip`. Each zip contains exactly
`adapter_config.json` and `adapter_model.safetensors`.

## Local validation

```bash
python3 -m py_compile \
  kaggle_packages/cryptarithm_replay_30_70_v1_trainer/scripts/*.py

uv run --frozen ruff check \
  kaggle_packages/cryptarithm_replay_30_70_v1_trainer/scripts

uv run --frozen pytest \
  kaggle_packages/cryptarithm_replay_30_70_v1_trainer/scripts \
  -q

python3 \
  kaggle_packages/cryptarithm_replay_30_70_v1_trainer/scripts/kaggle_train_lora.py \
  --help
```

Dry-run selection check:

```bash
python3 kaggle_packages/cryptarithm_replay_30_70_v1_trainer/scripts/kaggle_train_lora.py \
  --preset cryptarithm_replay_30_70_v1 \
  --dry-run \
  --base-model . \
  --corpus-index kaggle_packages/cryptarithm_replay_30_70_v1_trainer/corpus.jsonl \
  --corpus-dir kaggle_packages/cryptarithm_replay_30_70_v1_trainer/corpus \
  --max-seq-length 8192 \
  --gradient-accumulation-steps 8 \
  --learning-rate 5e-6 \
  --max-steps 60 \
  --selection-seed 20260612
```
