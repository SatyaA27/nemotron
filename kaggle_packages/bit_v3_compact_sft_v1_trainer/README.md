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

## Reproducible Multi-Adapter Evaluation

Do not score or select an adapter until `eval/manifest.json` has status
`"frozen"` and points to a package-local `eval/heldout_canary_v1.jsonl`.
This checkout intentionally does not include a canary because the prior canary
lived outside the package and its source/overlap evidence is not available
here. The evaluator refuses to run in that state rather than treating any
examples as held out.

Materialize the canary only from an existing verified held-out artifact. Before
freezing it, record the immutable source hash, per-row source problem and
canonical rule IDs, and a hashed report proving no prompt or canonical rule
overlaps the exact training set. `eval/manifest.json` contains the required row
schema and manifest fields.

After that gate is satisfied, run every adapter on exactly the same frozen
questions. The command records a run manifest plus raw completions, boxed-answer
extraction, correctness, latency, token counts, and model/adapter/canary/prompt
hashes for each result:

```bash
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
```

Then validate coverage, calculate overall/per-category/target-bit metrics,
paired wins/losses, fixed-seed paired bootstrap confidence intervals, latency
percentiles, and the checkpoint-selection rule:

```bash
python3 eval/score_outputs.py \
  --input /kaggle/working/bit_v3_compact_local_eval.jsonl \
  --output /kaggle/working/bit_v3_compact_local_eval_report.json
```

The only selection rule is predeclared in `eval/manifest.json`: a step-12/24/36/48/60 adapter must improve target-bit accuracy by at least 3 percentage
points versus `baseline_086`, have a paired bootstrap 95% CI lower bound above
zero, and lose no more than one retained-category macro-accuracy point. Among
eligible adapters, the scorer selects the highest target-bit accuracy, then the
highest retained macro accuracy. A report with missing examples, model failures,
or unmatched provenance cannot select a checkpoint.
