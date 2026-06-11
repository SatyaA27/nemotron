# Cryptarithm RL v1 Trainer

RL-only Kaggle dataset for cryptarithm improvement from `baseline_086`.

Upload this folder or `cryptarithm_rl_v1_trainer.zip` as a private Kaggle
dataset and attach it with:
- `nemotron-mamba-offline-wheels`
- `nemotron-multi-adapters` with `multi_adapters/baseline_086.zip`
- the Nemotron base model dataset

Contents:
- `scripts/train_rl.py`: vLLM rollouts + PEFT LoRA RL scaffold, patched to load
  real prompts from `train.csv`.
- `scripts/build_submission.py`: repacks the trained adapter as a leaderboard
  submission zip.
- `corpus.jsonl`, `corpus/`, `train.csv`: 823 cryptarithm target rows plus 640
  replay rows.

Run the one-step vLLM-only smoke first, then the RL training cell.
