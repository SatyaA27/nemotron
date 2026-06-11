# Nemotron RL Trainer (Kaggle)

Track-2 of the parallel SFT/RL push for the [NVIDIA Nemotron Model
Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge).
This directory contains a self-contained RL training pipeline that runs
on a single Kaggle GPU (Blackwell RTX PRO 6000, 32 GB) without needing
access to the Tinker or Modal training services.

## Why RL, not more SFT

SFT has already hit a 0.86 ceiling on the contest metric. The
deterministic reasoner behind the SFT data only solves ~85% of
`bit_manipulation` problems and ~8% of `cryptarithm`. SFT can only
mimic traces the reasoner produced, so it cannot teach the model
strategies the reasoner never found.

RL with a binary exact-match reward on `\boxed{...}` is a different
signal: it only requires the *model's own* successful rollouts. If
the model stumbles onto a working strategy for a problem the reasoner
couldn't solve, we can reinforce it. The goal of this track is to
push the public score from 0.86 toward 0.89+.

## Files

| File | What it does |
|---|---|
| `train_rl.py` | Main RL training loop. vLLM for rollouts, PEFT for training, CISPO loss in pure PyTorch. |
| `build_submission.py` | Validates and repacks the trained LoRA as `submission.zip`. |
| `test_smoke.py` | CPU-only smoke test for `build_submission.py` (no GPU, no model weights). |

## Upload to Kaggle as a dataset

The scripts need to be readable by your notebook, and they need to
share a volume with the baseline adapter zip. The standard pattern:

1. Create a new Kaggle dataset (private is fine).
2. Upload this directory as the dataset contents. The upload form
   expects a flat folder, so zip the directory and upload the zip.
3. In your notebook, add the dataset under **Add data**.
4. Reference the scripts at `/kaggle/input/<dataset-slug>/scripts/`.

The baseline LoRA zip should be a *separate* dataset/model upload
(e.g. `multi_adapters/baseline_086` from the existing
`kaggle_train_lora.py` setup). Mount it in the same notebook and
point `--baseline-adapter` at its path.

## Run the RL training in a Kaggle notebook

The script is meant to be run as a single cell. Two extra env vars
that the contest metric cell uses are good practice to set at the
top of the notebook:

```python
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TRITON_PTXAS_PATH"] = "/tmp/triton/backends/nvidia/bin/ptxas"
```

Then run:

```python
!python /kaggle/input/<dataset-slug>/scripts/train_rl.py \
    --baseline-adapter /kaggle/input/<baseline-dataset>/baseline_086.zip \
    --output-dir /kaggle/working/rl_v1 \
    --steps 60 \
    --batch-size 32 \
    --learning-rate 5e-6 \
    --replay-fraction 0.25 \
    --max-seq-length 8192 \
    --temperature 0.0 \
    --categories bit_manipulation \
    --strict-adapter-validation
```

Reasonable first-run settings (matching the existing
`kaggle_train_lora.py` flags as closely as possible):

| Flag | Value | Notes |
|---|---|---|
| `--steps` | 60 | 1 epoch over the bit_manipulation target pool at batch 32 ≈ 60 steps. |
| `--batch-size` | 32 | 32 problems per step. Lower if you OOM during training. |
| `--learning-rate` | 5e-6 | Conservative for LoRA fine-tuning; bump to 1e-5 if loss is flat. |
| `--replay-fraction` | 0.25 | 8/32 problems per step are drawn from non-target categories. |
| `--max-seq-length` | 8192 | Match the contest evaluator. |
| `--max-tokens` | 7680 | Per-generation cap. Must leave room for the prompt. |
| `--temperature` | 0.0 | Greedy. Matches the contest evaluator's sampling config. |
| `--cispo-clip-low` | 0.8 | Standard CISPO clip. |
| `--cispo-clip-high` | 1.2 | Standard CISPO clip. |
| `--max-lora-rank` | 32 | Sanity check; the contest rejects rank > 32. |
| `--strict-adapter-validation` | (flag) | Refuse to start if the baseline zip is malformed. |

After training, repack the adapter:

```python
!python /kaggle/input/<dataset-slug>/scripts/build_submission.py \
    --adapter-dir /kaggle/working/rl_v1 \
    --output-zip /kaggle/working/submission.zip
```

The resulting `submission.zip` matches the format the contest
evaluator expects (`adapter_config.json` + `adapter_model.safetensors`
at the top level, with `target_modules` sorted to the reference
order).

## Pre-submission checks

Before you push the resulting `submission.zip` to the leaderboard,
run these in a notebook cell:

1. **Rank check.** Open the zipped `adapter_config.json` and confirm
   `"r" <= 32`. The contest rejects larger ranks.

2. **target_modules check.** The reference set is
   `k_proj, o_proj, in_proj, q_proj, up_proj, v_proj, down_proj,
   out_proj, lm_head` (sorted). `build_submission.py` will refuse
   to zip a config that's missing any of these unless you pass
   `--force`.

3. **Tensor key check.** Open `adapter_model.safetensors` and
   confirm there are tensors for every `(layer, target_module)` pair
   the base model expects. PEFT only stores the modules in
   `target_modules`; if you train with a subset (e.g. attention-only)
   the rest of the LoRA is missing and vLLM will silently use the
   base weights for the un-targeted modules. The 0.86 baseline covers
   all 9 modules, so this shouldn't bite, but it's worth a check.

4. **File presence.** The zip should contain exactly two files at
   the root: `adapter_config.json` and `adapter_model.safetensors`.
   `build_submission.py` enforces this.

A quick local verification:

```python
import zipfile, json
with zipfile.ZipFile("submission.zip") as zf:
    print(zf.namelist())  # should be ['adapter_config.json', 'adapter_model.safetensors']
    with zf.open("adapter_config.json") as f:
        cfg = json.load(f)
        assert cfg["r"] <= 32, cfg["r"]
        assert sorted(cfg["target_modules"]) == sorted([
            "k_proj", "o_proj", "in_proj", "q_proj", "up_proj",
            "v_proj", "down_proj", "out_proj", "lm_head",
        ])
        print("OK")
```

## Local smoke test

The smoke test exercises `build_submission.py` end-to-end on a
synthetic rank-8 LoRA. It is CPU-only, fast, and doesn't need a
GPU or the Nemotron weights.

```bash
uv run --frozen python3 scripts/test_smoke.py
```

It covers four cases:
- happy path: full target_modules, rank 8 → submission zip written
- missing `lm_head` → refused (no zip written)
- missing `lm_head` + `--force` → zip written, config preserved
- rank 64 > max 32 → refused

If the smoke test passes locally, the validation/zip logic is
correct. The actual training loop is not exercised (it requires
vLLM + a 30B-parameter base model + a real GPU).

## Deadline context

The contest ends in 7 days (mid-June 2026). The two-track plan is:

- **Track 1 (SFT)** — `train_sft.py` (Tinker/modal backends). Pushes
  the bit_manipulation win rate via more / better SFT data.
- **Track 2 (RL, this directory)** — `train_rl.py`. Pushes past the
  SFT ceiling by training the model against its own successful
  rollouts on problems the deterministic reasoner can't solve.

The two tracks are designed to be additive: you can take the Track-2
adapter as the new baseline for Track-1 SFT, or vice versa, and
iterate. With 7 days, plan for ~2 days of Track-1, ~2 days of
Track-2, and ~3 days of integration + leaderboard submission.

## What to watch for on first Kaggle run

1. **OOM during training.** The 30B-A3B base model is 60 GB in BF16.
   `train_rl.py` tries 4-bit (bitsandbytes) first and falls back to
   BF16 with `device_map="auto"`. If you OOM at 32 GB, drop
   `--batch-size` to 16 or 8 before anything else.

2. **Mamba kernel compatibility.** The Blackwell RTX PRO 6000 needs
   `mamba_ssm==2.3.2` and `causal_conv1d==1.6.2` (matching the
   existing `kaggle_train_lora.py`). If `trust_remote_code=True`
   fails to import the custom model code, the
   `--vllm-only` flag lets you skip the training pass to isolate
   the failure.

3. **vLLM LoRA hot-swap.** vLLM 0.6+ supports `enable_lora=True` and
   `LoRARequest("name", id, path)`. `train_rl.py` writes the
   updated LoRA to `output_dir` after each step, and vLLM reads
   from disk on the next call. If you want true in-memory hot-swap,
   you'd call `llm.collective_rpc(...)` — left as a follow-up.

4. **Reference config drift.** The reference `adapter_config.json`
   in `notebook_tinker.py` has `target_modules` in a specific
   sorted order. `build_submission.py` re-sorts to match, but if the
   reference ever changes, the `REFERENCE_TARGET_MODULES` list in
   this directory needs to be updated. Keep the two in sync.

5. **Token accounting in CISPO.** The current loss attaches the
   per-problem advantage to every completion token (sequence-level
   REINFORCE with baseline). Token-level advantages would require
   the vLLM-side per-token logprobs to be plumbed through and
   aligned with the per-token `old_logp`. The current code uses
   a *detached* `new_logp` as `old_logp`, which is the standard
   "first step is a no-op" warm-up. If you want true
   importance-corrected CISPO after step 0, snapshot the
   per-token logp from the vLLM rollout into the rollouts jsonl and
   feed it back in.

## Files in this directory

- `train_rl.py` — main RL training script (vLLM + PEFT + CISPO)
- `build_submission.py` — repack adapter as submission.zip
- `test_smoke.py` — CPU-only smoke test for build_submission
- `README.md` — this file
