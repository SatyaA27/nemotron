# bit_v3_compact_sft_v1 Trainer

Separate SFT-only package for compact bit-manipulation v3 traces.

## Build Facts

- Build branch: `bit-v3-compact-sft-v1`
- Starting commit: `bf6261f70f5dff6ea02b72e26ffda3f1547d0345`
- Source reasoner branch: `reasoner-v3-improvements`
- Source reasoner commit: `bf6261f70f5dff6ea02b72e26ffda3f1547d0345`
- Kaggle dataset name: `bit-v3-compact-sft-v1`
- Starting adapter: `baseline_086`
- Preset: `bit_v3_compact_sft_v1`

## Corpus

The corpus is exactly 1,600 rows:

- 800 `bit_manipulation` v3 compact rows
- 800 replay rows
- 0 legacy bit rows in replay
- 108 gravity replay rows, satisfying the `>=80` floor
- 0 selected rows over 4,096 tokens
- 0 truncated rows
- Bit supervised-token share: `22.2235%`

Replay allocation:

- `cipher` / `text_cipher`: 121
- `cryptarithm_deduce`: 250
- `cryptarithm_guess`: 152
- `gravity` / `physics_gravity`: 108
- `numeral` / `roman_numeral`: 1
- `unit_conversion`: 168
- `equation_numeric_deduce`: 0, all available replay rows were over the 4,096-token cap
- `equation_numeric_guess`: 0, all available replay rows were over the 4,096-token cap

Full accounting and prefix reports are in `selection_report.json`.

## Generation Method

`scripts/build_bit_v3_compact_corpus.py` loads bit problems from the source branch, calls `reasoning_bit_manipulation(problem)` without using the expected answer, sanitizes the v3 compact trace, and accepts only rows that:

- produce exactly one final `\boxed{...}`
- match the stored answer after blind extraction
- verify every example in the trace
- come from `reasoner-v3-improvements`
- use `reasoner_version = v3-bit-compact`
- do not overlap the held-out canary prompts
- are not prompt duplicates, normalized duplicates, or conflicts
- fit under 4,096 packaged tokens

Replay rows are copied read-only from the proven diverse SFT replay package, excluding old bit rows and over-cap rows.

## Training Defaults

Use exactly:

- `per_device_train_batch_size = 1`
- `gradient_accumulation_steps = 8`
- `learning_rate = 5e-6`
- `max_seq_length = 8192`
- `max_steps = 60`
- `selection_seed = 20260612`

Dense checkpoints are saved only at steps `12,24,36,48`:

- `/kaggle/working/bit_v3_compact_checkpoints/step_0012_submission.zip`
- `/kaggle/working/bit_v3_compact_checkpoints/step_0024_submission.zip`
- `/kaggle/working/bit_v3_compact_checkpoints/step_0036_submission.zip`
- `/kaggle/working/bit_v3_compact_checkpoints/step_0048_submission.zip`

The step-60 artifact is:

- `/kaggle/working/submission.zip`

No `step_0060_submission.zip` is written.

Dry-run prefix accounting reports:

- step 12: 96 rows
- step 24: 192 rows
- step 36: 288 rows
- step 48: 384 rows
- step 60: 480 rows

## Decision Rules

Best-case path: bit improves by step 24-48 and retained categories remain flat, so submit only the locally best checkpoint.

Late-retention failure: bit improves early but retention declines later, so keep the earlier checkpoint and do not chase a later bit peak.

Immediate-retention failure: step 12-24 already damages retained categories, so stop. The next experiment lowers LR to `2e-6` or `3e-6`; do not tweak mid-run.

No bit improvement: bit remains flat through step 48 despite compact verified traces and at least 20% supervised-token share, so stop SFT category scaling and diagnose the recipe before building a cryptarithm corpus.

## Local Evaluation Commands

Run category-separated local evaluation before spending Kaggle submissions. Use the local evaluator that can load baseline and adapter zips, then run the same question set for all adapters:

```bash
python3 eval/kaggle_multi_adapter_inference.py \
  --base-model /kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1 \
  --adapters \
    baseline_086=/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086.zip \
    step12=/kaggle/working/bit_v3_compact_checkpoints/step_0012_submission.zip \
    step24=/kaggle/working/bit_v3_compact_checkpoints/step_0024_submission.zip \
    step36=/kaggle/working/bit_v3_compact_checkpoints/step_0036_submission.zip \
    step48=/kaggle/working/bit_v3_compact_checkpoints/step_0048_submission.zip \
    step60=/kaggle/working/submission.zip \
  --categories bit_manipulation gravity unit_conversion cipher numeral cryptarithm_deduce cryptarithm_guess equation_numeric_deduce equation_numeric_guess \
  --paired-flips-against baseline_086 \
  --output /kaggle/working/bit_v3_compact_local_eval.jsonl
```

Then score:

```bash
python3 eval/score_outputs.py \
  --input /kaggle/working/bit_v3_compact_local_eval.jsonl \
  --by-category \
  --paired-flips-against baseline_086
```

The required report categories are `bit_manipulation`, `gravity`, `unit_conversion`, `cipher`, `numeral`, `cryptarithm_deduce`, `cryptarithm_guess`, `equation_numeric_deduce`, `equation_numeric_guess`, and `overall`.
