# Cryptarithm Specialist SFT + RL Kaggle Trainer

This package contains a verified offline supervised cryptarithm corpus plus the
existing Kaggle-local SFT and RL scripts.

The external symbolic reasoner is used only before upload to generate supervised
training rows. It is not used by the RL rollout code. RL still samples model
generations with vLLM, scores `\boxed{...}` answers, and trains from rewards.

## Contents

```text
corpus.jsonl
corpus/
train.csv
manifest.json
requirements-kaggle-offline.txt
scripts/
KAGGLE_CELLS.md
README_KAGGLE.md
```

The rebuilt corpus has:

```text
cryptarithm SFT rows: 1600
  cryptarithm_deduce: 799
  cryptarithm_guess: 801
replay rows: 640
  bit_manipulation: 118
  cipher: 116
  equation_numeric_deduce: 44
  equation_numeric_guess: 10
  gravity: 118
  numeral: 116
  unit_conversion: 118
total rows: 2240
```

See `manifest.json` for the full generated-pool audit, including candidate
counts, acceptance rate, duplicate/conflict removals, operator mix, and replay
breakdown.

## Required Kaggle Inputs

Attach these datasets/models to the notebook:

- this trainer dataset
- the offline wheelhouse dataset containing `vllm_wheelhouse`
- the Nemotron base model at a path ending in
  `nemotron-3-nano-30b-a3b-bf16/transformers/default/1`
- the original `baseline_086` adapter zip or directory for the SFT run

The cells do not hardcode a Kaggle dataset owner. They discover paths under
`/kaggle/input` and let you override variables such as `TRAINER_ROOT`,
`BASE_MODEL`, `WHEELHOUSE`, `BASELINE_ADAPTER`, and `SFT_BASELINE_ADAPTER`.

## Run Order

Use [KAGGLE_CELLS.md](KAGGLE_CELLS.md) and run:

1. Offline dependency install.
2. Preflight.
3. SFT smoke test.
4. Real SFT training from `baseline_086`.
5. SFT adapter zip validation.
6. RL rollout smoke using the SFT zip as `--baseline-adapter`.
7. RL training using the SFT zip as `--baseline-adapter`.

The intended handoff is:

```text
baseline_086 -> verified cryptarithm SFT -> RL from SFT adapter -> submission.zip
```

## Preserved Behaviors

The package keeps the existing:

- offline wheelhouse bootstrap
- preflight checks
- adapter normalization
- strict adapter validation
- split rollout/training subprocess isolation
- atomic adapter state saves
- bounded adapter retention
- final submission zip validation

The final contest submission zip is still expected to contain exactly:

```text
adapter_config.json
adapter_model.safetensors
```

## Notes

- The SFT corpus is built from examples that passed independent arithmetic
  verification before tokenization.
- Replay rows are retained for non-cryptarithm categories to reduce forgetting.
- If you upload the SFT output zip as a separate Kaggle dataset before RL, set
  `SFT_BASELINE_ADAPTER` to that mounted zip path in the RL cells.
