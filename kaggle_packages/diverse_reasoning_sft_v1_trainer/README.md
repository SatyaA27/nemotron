# diverse_reasoning_sft_v1 trainer

Standalone Kaggle SFT trainer package built from the proven pipeline
(`reference/known_good_kaggle_train_lora.py` + the working bit-specialist
notebook). Trains the packaged deterministic 1600-row corpus:

| bucket             | rows | fraction |
|--------------------|------|----------|
| bit_manipulation   |  160 |     10%  |
| cryptarithm_guess  |  320 |     20%  |
| cryptarithm_deduce |  320 |     20%  |
| replay_other       |  800 |     50%  |

`replay_other` allocation: cipher 183, equation_numeric_deduce 62,
equation_numeric_guess 2, gravity 185, numeral 183, unit_conversion 185.

Data source: `data_candidate_pools/diverse_reasoning_v1/safe_mix_preview`
(selection seed 20260611), materialized by
`scripts/build_corpus_from_safe_mix.py` into the corpus format the known-good
trainer consumes (`corpus.jsonl` + `corpus/<problem_id>/synthetic.jsonl`).
See `manifest.json` for full row/token/supervised-token reporting.

## Contents

- `scripts/kaggle_train_lora.py` — known-good trainer plus the
  `diverse_reasoning_sft_v1` preset (trains the whole packaged corpus; no
  runtime sampling). Model load/save behavior is unchanged:
  `PeftModel.from_pretrained(...)` → train →
  `model.save_pretrained(output_dir, safe_serialization=True)` →
  `save_adapter_zip(...)`. The output zip contains exactly
  `adapter_config.json` and `adapter_model.safetensors`.
- `scripts/build_corpus_from_safe_mix.py` — local data-prep script (not used
  on Kaggle).
- `scripts/test_diverse_reasoning_sft_v1.py` — focused local tests.
- `corpus.jsonl`, `corpus/` — packaged deterministic 1600-row corpus.
- `manifest.json` — composition and provenance report.
- `KAGGLE_CELLS.md` — notebook cells (Kaggle dataset name: `diverse-sft-v1`).

## Preset defaults

```
max_seq_length              8192
gradient_accumulation_steps    1
learning_rate               5e-6
max_steps                     40
replay_length_policy    fit_only
replay_quota_mode  public_proportional
selection_seed (notebook)  20260611
```

## Local validation

```bash
uv run --frozen pytest \
  kaggle_packages/diverse_reasoning_sft_v1_trainer/scripts/test_diverse_reasoning_sft_v1.py -q

python3 kaggle_packages/diverse_reasoning_sft_v1_trainer/scripts/kaggle_train_lora.py \
  --preset diverse_reasoning_sft_v1 \
  --dry-run \
  --base-model . \
  --corpus-index kaggle_packages/diverse_reasoning_sft_v1_trainer/corpus.jsonl \
  --corpus-dir kaggle_packages/diverse_reasoning_sft_v1_trainer/corpus \
  --selection-seed 20260611
```
