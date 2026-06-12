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
- `scripts/build_canary_heldout_v1.py` — local data-prep script for the
  held-out canary set (not used on Kaggle).
- `scripts/test_diverse_reasoning_sft_v1.py` — focused local tests.
- `corpus.jsonl`, `corpus/` — packaged deterministic 1600-row corpus.
- `canary/heldout_canary_v1.jsonl` — 32 committed held-out benchmark prompts
  (4 per category across bit_manipulation, cryptarithm_guess,
  cryptarithm_deduce, cipher, gravity, unit_conversion, numeral,
  equation_numeric_deduce), solver-verified (`rule_found`), disjoint from the
  1600 training rows by problem identity, exact prompt, and normalized
  prompt; per-row provenance included.
- `manifest.json` — composition and provenance report.
- `KAGGLE_CELLS.md` — notebook cells (Kaggle dataset name: `diverse-sft-v1`).

## Held-out canary evaluation (optional, read-only)

`--run-canary-eval` greedily decodes the 32 canary prompts on the
already-loaded model at the optimizer steps in `--canary-steps`
(default `0,5,10,20,40`; step 0 = after model load, before any update),
prints compact `[canary]` accuracy lines, and writes detailed results to
`--canary-results-json`. Generation runs under `torch.inference_mode()` with
`model.eval()` and restores the previous training mode; it never touches
gradients, optimizer/scheduler state, data order, or save behavior. Answers
are scored with the package-vendored `extract_final_answer`/`compare_answer`
(identical to `reasoning.py` / `metric_reference`). A catastrophic drop
(accuracy < 0.5 × baseline or ≤ baseline − 0.35) prints `[canary-warning]`
but only aborts when `--canary-fail-fast` is explicitly passed. Off by
default; without `--run-canary-eval` the trainer behaves exactly as before.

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
