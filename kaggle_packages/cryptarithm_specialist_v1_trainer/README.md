# Cryptarithm Specialist v1 Trainer

Self-contained Kaggle trainer dataset for improving cryptarithm performance from the
`baseline_086` LoRA adapter.

Source checkout: `e5d02ff537` on `master`.

Contents:
- `scripts/kaggle_train_lora.py`: Kaggle-local SFT continuation trainer with
  `--preset cryptarithm_specialist_v1`.
- `scripts/train_rl.py`: compatibility wrapper for the rebuilt RL runner.
- `scripts/run_rl_loop.py`: resumable RL driver that runs vLLM rollouts and
  HF+PEFT training in separate subprocesses.
- `scripts/run_rollout_step.py` and `scripts/run_training_step.py`: the split
  GPU subprocesses. They never keep vLLM and the HF training model alive at the
  same time.
- `scripts/bootstrap_kaggle_env.sh` and `scripts/preflight_kaggle.py`: offline
  install, environment setup, path validation, and fail-fast GPU checks.
- `scripts/build_submission.py`: packs and validates `/kaggle/working/submission.zip`.
- `corpus.jsonl` and `corpus/`: selected SFT/RL corpus rows.
- `train.csv`: prompt text for the selected rows.
- `manifest.json`: exact row counts and replay quotas.
- `README_KAGGLE.md`: staged Kaggle checks and the full RL run command.

Selection:
- Target categories: `cryptarithm_deduce`, `cryptarithm_guess`
- Target rows: 823
- Replay rows: 640
- Total rows: 1463
- Selection seed: 20260607

Upload this folder or `cryptarithm_specialist_v1_trainer.zip` as a private Kaggle
dataset, then attach it alongside:
- `nemotron-mamba-offline-wheels`
- `nemotron-multi-adapters` with `multi_adapters/baseline_086`
- the Nemotron base model dataset
