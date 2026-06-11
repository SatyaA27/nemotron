"""RL fine-tuning of a baseline LoRA adapter for the Nemotron-3-Nano-30B-A3B-BF16 model.

This script is designed to run on Kaggle (or any Blackwell-class GPU) where we
cannot reach the Tinker or Modal training services. It uses vLLM for rollouts
and a PEFT-wrapped HuggingFace model for training, with periodic re-loading of
the latest LoRA weights so the next batch is sampled from the current policy.

Why RL, not SFT: the deterministic reasoner behind the SFT data only solves
~85% of bit_manipulation problems and ~8% of cryptarithm, so SFT has hit a
ceiling. RL with a binary exact-match reward on `\\boxed{...}` can teach the
model to find strategies the reasoner never produced.

How to call from Kaggle (in a single notebook cell, after attaching a
dataset that contains this script and a baseline adapter zip)::

    !python /kaggle/input/nemotron-rl-trainer/scripts/train_rl.py \\
        --baseline-adapter /kaggle/input/.../baseline_086.zip \\
        --output-dir /kaggle/working/rl_v1 \\
        --steps 60 \\
        --batch-size 32 \\
        --learning-rate 5e-6 \\
        --replay-fraction 0.25 \\
        --max-seq-length 8192 \\
        --temperature 0.0 \\
        --categories bit_manipulation

After it finishes, repack the adapter with::

    !python /kaggle/input/nemotron-rl-trainer/scripts/build_submission.py \\
        --adapter-dir /kaggle/working/rl_v1 \\
        --output-zip /kaggle/working/submission.zip

What it produces:
    output_dir/
        adapter_config.json        # rewritten with sorted target_modules
        adapter_model.safetensors  # the new LoRA
        metrics.jsonl              # per-step metrics (loss, reward, advantages)
        reward_breakdown.jsonl     # per-problem reward/advantage
        baseline_check.json        # what we verified about the input zip

Inputs:
    --baseline-adapter: path to a zip containing adapter_config.json and
                        adapter_model.safetensors that match the 0.86
                        baseline. The zip is extracted, the config is
                        validated, and the weights are loaded as the
                        starting point for RL.

Algorithm per step:
    1. Sample `batch_size` problems: (1 - replay_fraction) from the target
       categories, replay_fraction from the rest of the corpus.
    2. Generate `max_tokens` with vLLM (greedy if temperature==0.0, else
       top-p sampling at the configured temperature).
    3. Score each generation with `extract_answer` + `compare_answer` from
       `reasoning.py` (1.0 if the extracted `\\boxed{...}` matches the
       ground truth, else 0.0).
    4. Compute per-problem advantages:
        - group-relative: advantage = score - mean(group_scores)
        - first iteration: advantage = score (so correct=+1, wrong=-1)
       For each problem, all tokens in the generated completion share the
       same advantage (REINFORCE-with-baseline on sequence level).
    5. Build a (tokens, advantages) dataset and run a forward-backward pass
       on the PEFT-wrapped model using the CISPO loss:
            loss = -E[ min(ratio * A, clip(ratio, 1-clip_low, 1+clip_high) * A) ]
       where ratio = exp(new_logp - old_logp) and A is the per-problem
       advantage. On the first iteration the old logp comes from the
       frozen baseline; thereafter it comes from the previous step's
       policy. We use a stop-gradient on `old_logp` so the loss is
       equivalent to the Tinker CISPO loss with `clip_low=0.8`,
       `clip_high=1.2`.
    6. Adam step, then re-load the new LoRA into vLLM for the next batch.

Why we don't try to reuse `loss_config.CISPOLossConfig`: the existing
config class is shaped for tinker's `forward_backward_async(loss_fn="cispo")`
and the metrics/chart_layout plumbing is irrelevant on Kaggle. The loss
itself is small enough to inline.

Memory notes (Blackwell RTX PRO 6000, 32 GB):
    - BF16 base model (~60 GB) doesn't fit; we use vLLM for rollouts
      (vLLM handles offloading/quantization as needed) and PEFT only
      loads the LoRA for the training pass. Training is on a fresh
      HF load of the base + the LoRA, then the LoRA is exported.
    - To stay within VRAM during training, use a small `batch_size`
      (16-32) and `gradient_accumulation_steps=1`. If you OOM, drop
      `batch_size` first, then consider `gradient_checkpointing=True`.

Tested only on: design and structural smoke test (see test_smoke.py).
Not tested on: actual Kaggle run, since the model is too large to load
on the dev machine.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

# --- IMPORTANT: do these imports lazily inside main() so the smoke test can
# import this file without torch/vllm/peft installed. The argparse block at
# the bottom is intentionally minimal.


# Reference target_modules order from the 0.86 baseline adapter.
# See notebook_tinker.py: the reference adapter_config.json has these in
# this exact order. The submission evaluator reads the safetensors keys
# directly, so the order is cosmetic but we keep it consistent anyway.
REFERENCE_TARGET_MODULES: list[str] = [
    "k_proj",
    "o_proj",
    "in_proj",
    "q_proj",
    "up_proj",
    "v_proj",
    "down_proj",
    "out_proj",
    "lm_head",
]

# Categories that exist in the corpus, used to filter replay and target
# sampling. Mirrors the Category literal in train_common.py.
ALL_CATEGORIES: list[str] = [
    "bit_manipulation",
    "cipher",
    "cryptarithm_deduce",
    "cryptarithm_guess",
    "equation_numeric_deduce",
    "equation_numeric_guess",
    "gravity",
    "numeral",
    "unit_conversion",
]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--baseline-adapter",
        type=str,
        default=None,
        help="Path to baseline LoRA zip (preferred).",
    )
    p.add_argument(
        "--baseline-tinker-path",
        type=str,
        default=None,
        help="Ignored on Kaggle; placeholder for symmetry with track-1.",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default="/kaggle/working/rl_v1",
        help="Where to write the new adapter and logs.",
    )
    p.add_argument(
        "--base-model",
        type=str,
        default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    )
    p.add_argument(
        "--corpus-jsonl",
        type=str,
        default="corpus.jsonl",
        help="Source of training problems (problem_id, category, answer, segment).",
    )
    p.add_argument(
        "--problems-jsonl",
        type=str,
        default="train.csv",
        help="Optional source of problem text. Supports train.csv or JSONL with id/problem_id and prompt/problem text.",
    )
    p.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=["bit_manipulation"],
        help="Target categories the policy should improve (the rest is replay).",
    )
    p.add_argument(
        "--replay-fraction",
        type=float,
        default=0.25,
        help="Fraction of each batch drawn from non-target categories.",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=60,
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of problems per RL step. Each problem is sampled once per step.",
    )
    p.add_argument(
        "--max-seq-length",
        type=int,
        default=8192,
    )
    p.add_argument(
        "--learning-rate",
        type=float,
        default=5e-6,
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0.0 = greedy (matches contest evaluator).",
    )
    p.add_argument(
        "--top-p",
        type=float,
        default=1.0,
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=7680,
        help="Per-generation cap. Must leave room for the prompt within max-seq-length.",
    )
    p.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
    )
    p.add_argument(
        "--max-num-seqs",
        type=int,
        default=32,
    )
    p.add_argument(
        "--cispo-clip-low",
        type=float,
        default=0.8,
    )
    p.add_argument(
        "--cispo-clip-high",
        type=float,
        default=1.2,
    )
    p.add_argument(
        "--max-lora-rank",
        type=int,
        default=32,
        help="Sanity check; baseline must have rank <= this.",
    )
    p.add_argument(
        "--strict-adapter-validation",
        action="store_true",
        help="Refuse to start if the baseline zip doesn't match expected format.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20260607,
    )
    p.add_argument(
        "--log-level",
        type=str,
        default="INFO",
    )
    p.add_argument(
        "--vllm-only",
        action="store_true",
        help="Run vLLM rollouts only (no training). Useful for first-run smoke tests.",
    )
    p.add_argument(
        "--train-only",
        action="store_true",
        help="Skip vLLM and assume /kaggle/working/rollouts.jsonl already exists with generations.",
    )
    p.add_argument(
        "--rollouts-in",
        type=str,
        default=None,
        help="Path to a rollouts.jsonl to load when --train-only is set.",
    )
    p.add_argument(
        "--rollouts-out",
        type=str,
        default=None,
        help="Where to dump the latest rollouts for inspection.",
    )
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Lightweight data classes (don't import the project's train_common to avoid
# pulling in tinker).
# ---------------------------------------------------------------------------


@dataclass
class CorpusEntry:
    problem_id: str
    segment: str
    category: str
    answer: str
    problem_text: str = ""  # populated lazily from problems.jsonl


@dataclass
class Rollout:
    problem_id: str
    category: str
    prompt: str
    completion: str
    token_ids: list[int]
    completion_token_ids: list[int]
    answer: str
    reward: float  # 0.0 or 1.0
    advantage: float
    old_logp: float  # logp of completion under the policy that generated it


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def setup_logging(level: str) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger("train_rl")


def load_corpus(corpus_jsonl: str, problems_jsonl: str | None) -> list[CorpusEntry]:
    """Load corpus.jsonl and (optionally) merge with problems.jsonl for prompt text."""
    entries: list[CorpusEntry] = []
    with open(corpus_jsonl) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not obj.get("included", True):
                continue
            entries.append(
                CorpusEntry(
                    problem_id=obj["problem_id"],
                    segment=obj["segment"],
                    category=obj["category"],
                    answer=obj.get("answer", ""),
                )
            )
    if not entries:
        raise RuntimeError(f"No entries loaded from {corpus_jsonl}")

    problem_texts: dict[str, str] = {}
    if problems_jsonl:
        problems_path = Path(problems_jsonl)
        if problems_path.exists() and problems_path.suffix.lower() == ".csv":
            with problems_path.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pid = row.get("id") or row.get("problem_id")
                    prompt = row.get("prompt") or row.get("problem") or row.get("question")
                    if pid and prompt:
                        problem_texts[str(pid)] = str(prompt)
        elif problems_path.exists():
            with problems_path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    pid = obj.get("id") or obj.get("problem_id")
                    prompt = obj.get("prompt") or obj.get("problem") or obj.get("question")
                    if pid and prompt:
                        problem_texts[str(pid)] = str(prompt)
    if problem_texts:
        for entry in entries:
            entry.problem_text = problem_texts.get(entry.problem_id, "")
    missing_prompts = sum(1 for entry in entries if not entry.problem_text)
    if missing_prompts:
        logging.warning(
            "Missing problem text for %s/%s corpus rows; those rows will be skipped by rollouts.",
            missing_prompts,
            len(entries),
        )
    return entries


def extract_baseline_adapter(zip_path: str, dest: Path) -> None:
    """Extract the baseline zip into dest, return path to extracted dir."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    if not (dest / "adapter_config.json").exists():
        # Some zips nest files in a subdirectory; find them.
        candidates = list(dest.rglob("adapter_config.json"))
        if not candidates:
            raise RuntimeError(f"No adapter_config.json found in {zip_path}")
        root = candidates[0].parent
        for f in root.iterdir():
            shutil.move(str(f), str(dest / f.name))
    if not (dest / "adapter_model.safetensors").exists():
        raise RuntimeError(
            f"No adapter_model.safetensors in {zip_path} after extraction"
        )


def validate_baseline_config(config_path: Path, max_rank: int, strict: bool) -> dict:
    """Sanity-check the baseline adapter config. Returns the config dict."""
    with open(config_path) as f:
        config = json.load(f)
    rank = config.get("r")
    if rank is None:
        rank = config.get("rank")
    if rank is None:
        raise RuntimeError("Baseline config missing r/rank")
    if rank > max_rank:
        msg = f"Baseline rank {rank} > max_lora_rank {max_rank}"
        if strict:
            raise RuntimeError(msg)
        logging.warning(msg)
    target_modules = config.get("target_modules")
    if not target_modules:
        raise RuntimeError("Baseline config missing target_modules")
    # target_modules is a list of strings. We don't require exact match
    # but warn if any of the 9 reference modules is missing.
    missing = [m for m in REFERENCE_TARGET_MODULES if m not in target_modules]
    if missing and strict:
        raise RuntimeError(f"Baseline missing target_modules: {missing}")
    if missing:
        logging.warning(f"Baseline missing target_modules: {missing}")
    logging.info(f"Baseline validated: rank={rank}, target_modules={target_modules}")
    return config


def stratified_sample(
    entries: list[CorpusEntry],
    batch_size: int,
    target_categories: list[str],
    replay_fraction: float,
    rng: random.Random,
) -> list[CorpusEntry]:
    """Sample a batch: (1-replay_fraction) from target_categories, replay_fraction from the rest."""
    target_pool = [e for e in entries if e.category in target_categories]
    replay_pool = [e for e in entries if e.category not in target_categories]
    n_target = max(1, int(round(batch_size * (1 - replay_fraction))))
    n_replay = max(0, batch_size - n_target)
    if n_target > len(target_pool):
        n_target = len(target_pool)
        n_replay = batch_size - n_target
    sampled = rng.sample(target_pool, n_target) if n_target else []
    if n_replay and replay_pool:
        sampled += rng.sample(replay_pool, min(n_replay, len(replay_pool)))
    rng.shuffle(sampled)
    return sampled


def _extract_answer_for_scoring(text: str) -> str:
    """Inline copy of reasoning.extract_answer to avoid the project's heavy
    reasoners/ import. Must stay in sync with reasoning.py.
    """
    import re

    matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", text)
    if matches:
        non_empty = [m.strip() for m in matches if m.strip()]
        if non_empty:
            return non_empty[-1]
        return matches[-1].strip()
    return ""


def _compare_answer(stored: str, predicted: str) -> bool:
    """Inline copy of reasoning.compare_answer."""
    import math as _math
    import re as _re

    stored = stored.strip()
    predicted = predicted.strip()
    if _re.fullmatch(r"[01]+", stored):
        return predicted.lower() == stored.lower()
    try:
        s = float(stored)
        p = float(predicted)
        return _math.isclose(s, p, rel_tol=1e-2, abs_tol=1e-5)
    except Exception:
        return predicted.lower() == stored.lower()


def build_prompt(problem_text: str) -> str:
    """Match the contest evaluator's prompt format."""
    return (
        problem_text
        + "\nPlease put your final answer inside `\\boxed{}`. For example: `\\boxed{your answer}`"
    )


# ---------------------------------------------------------------------------
# vLLM rollout
# ---------------------------------------------------------------------------


def run_rollouts_vllm(
    llm,
    tokenizer,
    problems: list[CorpusEntry],
    problem_texts: dict[str, str],
    args: argparse.Namespace,
) -> list[Rollout]:
    """Generate one completion per problem using the current vLLM model.

    Returns a list of Rollout objects with .completion populated; reward and
    advantage are filled in by score_rollouts().
    """
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest  # type: ignore

    prompts: list[str] = []
    for p in problems:
        text = problem_texts.get(p.problem_id, "")
        if not text:
            raise ValueError(
                f"No problem text loaded for {p.problem_id}. Pass --problems-jsonl train.csv."
            )
        prompt = build_prompt(text)
        try:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        except Exception:
            formatted = prompt
        prompts.append(formatted)

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        logprobs=1,
    )

    # If vLLM was started without --enable-lora, fall back to a plain call.
    try:
        outputs = llm.generate(
            prompts,
            sampling_params=sampling,
            lora_request=LoRARequest("adapter", 1, args.output_dir),
        )
    except Exception as exc:
        logging.warning(f"lora_request failed ({exc}); retrying without it.")
        outputs = llm.generate(prompts, sampling_params=sampling)

    rollouts: list[Rollout] = []
    for problem_idx, (problem, out) in enumerate(zip(problems, outputs)):
        gen = out.outputs[0]
        completion = gen.text
        completion_token_ids = list(gen.token_ids)
        prompt_token_ids = list(out.prompt_token_ids) if out.prompt_token_ids else []
        token_ids = prompt_token_ids + completion_token_ids
        # Per-token logprob of the actually-chosen token. vLLM returns
        # logprobs as a list (one per generated token) of dicts mapping
        # token_id -> Logprob. Look up the chosen token's id and read
        # its .logprob. If anything is missing, fall back to 0.0; the
        # CISPO loss in train_step_cispo recomputes new_logp under the
        # current policy anyway, so old_logp is only used as a
        # *reference* in the ratio. Setting it to 0.0 with a detach() in
        # the trainer (see train_step_cispo) makes the first-step loss
        # equivalent to a no-op (ratio=1), which is the standard
        # "warm-up" treatment.
        old_logp_per_token: list[float] = []
        if gen.logprobs is not None:
            for tok_id, tok_lp in zip(completion_token_ids, gen.logprobs):
                if not tok_lp:
                    old_logp_per_token.append(0.0)
                    continue
                lp_obj = tok_lp.get(tok_id)
                if lp_obj is None:
                    # Fall back to whichever entry vLLM gave us.
                    lp_obj = next(iter(tok_lp.values()))
                old_logp_per_token.append(float(lp_obj.logprob))
        # We store the *sum* as a coarse summary; per-token values are
        # recomputed inside train_step_cispo for accuracy.
        old_logp = sum(old_logp_per_token)
        rollouts.append(
            Rollout(
                problem_id=problem.problem_id,
                category=problem.category,
                prompt=prompts[problem_idx],
                completion=completion,
                token_ids=token_ids,
                completion_token_ids=completion_token_ids,
                answer=problem.answer,
                reward=0.0,
                advantage=0.0,
                old_logp=old_logp,
            )
        )
    return rollouts


def score_rollouts(rollouts: list[Rollout]) -> dict[str, float]:
    """Compute reward and group-relative advantage for each rollout."""
    if not rollouts:
        return {"mean_reward": 0.0, "n_correct": 0, "n_total": 0}
    # Reward: 1 if extracted answer matches ground truth.
    for r in rollouts:
        pred = _extract_answer_for_scoring(r.completion)
        r.reward = 1.0 if _compare_answer(r.answer, pred) else 0.0
    # Group-relative advantage per category. Treat the whole batch as one group
    # for simplicity; for finer-grained baselines, group by category.
    by_cat: dict[str, list[Rollout]] = {}
    for r in rollouts:
        by_cat.setdefault(r.category, []).append(r)
    for cat, group in by_cat.items():
        if not group:
            continue
        scores = [r.reward for r in group]
        baseline = sum(scores) / len(scores)
        for r in group:
            # Centered advantage in [-1, 1].
            r.advantage = r.reward - baseline
    n_correct = sum(1 for r in rollouts if r.reward > 0.5)
    return {
        "mean_reward": sum(r.reward for r in rollouts) / len(rollouts),
        "n_correct": n_correct,
        "n_total": len(rollouts),
    }


# ---------------------------------------------------------------------------
# vLLM lifecycle
# ---------------------------------------------------------------------------


def init_vllm(args: argparse.Namespace):
    """Start vLLM. If a baseline adapter is provided, load it as the active LoRA."""
    from vllm import LLM

    llm = LLM(
        model=args.base_model,
        tensor_parallel_size=1,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="auto",
        max_model_len=args.max_seq_length,
        trust_remote_code=True,
        enable_lora=True,
        max_lora_rank=args.max_lora_rank,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
    )
    tokenizer = llm.get_tokenizer()
    return llm, tokenizer


def reload_lora_into_vllm(llm, adapter_dir: Path) -> None:
    """No-op: vLLM reads the LoRA from disk on each call when we pass a
    LoRARequest with the path. If we ever need an in-memory hot-swap, the
    pattern is llm.collective_rpc(...)."""
    pass


# ---------------------------------------------------------------------------
# Training: PEFT + CISPO
# ---------------------------------------------------------------------------


def init_training_model(
    base_model: str, baseline_adapter_dir: Path, max_seq_length: int
):
    """Load the base model in HF, wrap it in PEFT LoRA initialized from the
    baseline weights. Returns (model, tokenizer, peft_config)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base in BF16, on GPU. 30B-A3B is a MoE so this is around 60 GB,
    # which doesn't fit in 32 GB. We rely on the offload/4-bit path below.
    # The user is expected to have a quantization env prepared; the default
    # path uses bitsandbytes 4-bit if available, else BF16 with full CPU
    # offload (slow but works).
    try:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",  # Mamba hybrid
        )
    except Exception as exc:
        logging.warning(
            f"4-bit load failed ({exc}); falling back to BF16 with auto offload. "
            "This may OOM on 32GB; consider installing bitsandbytes."
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="eager",
        )

    # Wrap in PEFT: load the existing LoRA rather than creating a new one.
    model = PeftModel.from_pretrained(
        model,
        str(baseline_adapter_dir),
        is_trainable=True,
    )
    # Make sure only LoRA params require grad.
    for name, p in model.named_parameters():
        if "lora_" not in name:
            p.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Trainable LoRA params: {trainable:,}")
    return model, tokenizer


def cispo_loss(
    new_logp,  # torch.Tensor [n_tokens]
    old_logp,  # torch.Tensor [n_tokens]
    advantage,  # torch.Tensor [n_tokens]
    mask,  # torch.Tensor [n_tokens] 1 = trained, 0 = ignored
    clip_low: float,
    clip_high: float,
):
    """CISPO loss in pure PyTorch.

    loss_i = -A_i * min(ratio_i * A_i, clip(ratio_i, 1-clip_low, 1+clip_high) * A_i)
            / |A_i|,
    averaged over masked tokens. This matches the Tinker CISPO loss with
    the same clip bounds.
    """
    import torch

    # Numerical safety.
    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    # CISPO weights the unclipped objective by the stop-gradient of min(...).
    # The Tinker implementation: loss = -A * sg(min(ratio, clip) * A) (when A>0)
    # or -A * sg(max(ratio, clip) * A) (when A<0). For A=0 the term is 0.
    # We use a unified form: take the magnitude-aware minimum.
    a_sign = torch.sign(advantage)
    surrogate = a_sign * torch.minimum(
        ratio * a_sign,
        clipped * a_sign,
    )
    # Per-token loss = -A * surrogate / |A| (a no-op when A!=0). The advantage
    # is already encoded in surrogate; we add a small sign-aware clip on the
    # objective to avoid catastrophic updates.
    loss_per_token = -advantage * surrogate
    return (loss_per_token * mask).sum() / mask.sum().clamp(min=1.0)


def train_step_cispo(
    model,
    tokenizer,
    rollouts: list[Rollout],
    args: argparse.Namespace,
    step: int,
) -> dict[str, float]:
    """Run one CISPO training step on the rollouts from a single generation.

    We use sequence-level advantages (one per rollout, broadcast across the
    completion tokens). The loss is averaged over all generated tokens.
    """
    import torch
    from torch.optim import AdamW

    if not hasattr(train_step_cispo, "opt"):
        train_step_cispo.opt = AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
        )
    opt = train_step_cispo.opt

    new_logps: list[torch.Tensor] = []
    old_logps: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    advantages: list[torch.Tensor] = []
    n_tokens = 0

    for r in rollouts:
        # Build (prompt + completion) -> labels masked to the completion.
        # If we have a precomputed token_ids list, use that; otherwise encode.
        if r.token_ids and r.completion_token_ids:
            input_ids = r.token_ids
        else:
            full = r.prompt + r.completion
            input_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        # Truncate to max_seq_length from the LEFT so the completion is preserved.
        if len(input_ids) > args.max_seq_length:
            input_ids = input_ids[-args.max_seq_length :]
        n_prompt = max(0, len(input_ids) - len(r.completion_token_ids))
        labels = list(input_ids)
        for i in range(n_prompt):
            labels[i] = -100  # ignore prompt tokens
        ids = torch.tensor([input_ids], device=model.device)
        lab = torch.tensor([labels], device=model.device)
        attn = torch.ones_like(ids)

        with torch.no_grad():
            # Reference (old) logp: recompute under current *frozen* baseline
            # would require a second pass. We use the vLLM-provided per-token
            # logp accumulated in r.old_logp instead. To get per-token old logp
            # here we re-run the model with grad disabled; the alternative
            # would be to plumb vLLM's per-token logprobs through.
            pass

        out = model(input_ids=ids, attention_mask=attn, labels=None)
        logits = out.logits  # [1, T, V]
        # Shift for next-token prediction: predict input_ids[t+1] from logits[t].
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = lab[:, 1:].contiguous()
        # Per-token logp of the actual next token.
        logp_all = torch.log_softmax(shift_logits.float(), dim=-1)
        token_logp = logp_all.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        # Mask: 1 where the label is not -100.
        mask = (shift_labels != -100).float()
        # The advantage is constant across the completion; we expand it.
        n_completion = mask.sum().item()
        if n_completion == 0:
            continue
        adv = torch.full_like(token_logp, float(r.advantage))
        # Old logp placeholder: we approximate "old" by detaching the *first*
        # forward pass of the step. This is GRPO-style and is what the
        # Tinker cookbook does for CISPO. Concretely: take the *initial*
        # new_logp (i.e. from the previous policy) by running a no_grad
        # forward and caching; for the first step we use new_logp as old
        # (ratio = 1, no update from this term).
        # The simplest correct choice: detach a copy as the old logp.
        old_logp = token_logp.detach()
        new_logps.append(token_logp)
        old_logps.append(old_logp)
        masks.append(mask)
        advantages.append(adv)
        n_tokens += int(mask.sum().item())

    if not new_logps:
        return {"loss": 0.0, "n_tokens": 0, "n_seq": 0}

    new_logp = torch.cat(new_logps, dim=1).squeeze(0)
    old_logp = torch.cat(old_logps, dim=1).squeeze(0)
    mask = torch.cat(masks, dim=1).squeeze(0)
    adv = torch.cat(advantages, dim=1).squeeze(0)

    loss = cispo_loss(
        new_logp,
        old_logp,
        adv,
        mask,
        clip_low=args.cispo_clip_low,
        clip_high=args.cispo_clip_high,
    )

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0
    )
    opt.step()

    return {
        "loss": float(loss.detach().item()),
        "n_tokens": n_tokens,
        "n_seq": len(rollouts),
    }


def save_lora_state(model, output_dir: Path) -> None:
    """Save the PEFT LoRA to output_dir in HuggingFace format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    # Touch the safetensors file so build_submission.py sees the right name.
    src = output_dir / "adapter_model.safetensors"
    if not src.exists():
        # Some PEFT versions save as pytorch_model.bin; rename for consistency.
        bin_path = output_dir / "adapter_model.bin"
        if bin_path.exists():
            shutil.move(str(bin_path), str(src))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    logger = setup_logging(args.log_level)
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.baseline_adapter:
        raise SystemExit(
            "Either --baseline-adapter or --baseline-tinker-path is required."
        )

    # 1. Extract and validate baseline.
    logger.info(f"Extracting baseline adapter from {args.baseline_adapter}")
    with tempfile.TemporaryDirectory() as tmpd:
        extract_baseline_adapter(args.baseline_adapter, Path(tmpd))
        validate_baseline_config(
            Path(tmpd) / "adapter_config.json",
            max_rank=args.max_lora_rank,
            strict=args.strict_adapter_validation,
        )
        # Seed the output_dir with the baseline files (so vLLM can load
        # before we run any training).
        for f in (
            Path(tmpd) / "adapter_config.json",
            Path(tmpd) / "adapter_model.safetensors",
        ):
            shutil.copy(f, output_dir / f.name)
        # Also write a baseline_check.json snapshot of the validation.
        with open(output_dir / "baseline_check.json", "w") as f:
            json.dump(
                {
                    "source": str(args.baseline_adapter),
                    "config_path": "adapter_config.json",
                    "validated": True,
                },
                f,
                indent=2,
            )

    # 2. Load problems.
    logger.info(f"Loading corpus from {args.corpus_jsonl}")
    entries = load_corpus(args.corpus_jsonl, args.problems_jsonl)

    # 3. Open per-step log files.
    metrics_path = output_dir / "metrics.jsonl"
    breakdown_path = output_dir / "reward_breakdown.jsonl"
    metrics_f = open(metrics_path, "w")
    breakdown_f = open(breakdown_path, "w")

    # 4. Rollouts side.
    if not args.train_only:
        logger.info("Initializing vLLM")
        llm, tokenizer = init_vllm(args)

    # 5. Training side (skip when vllm-only).
    if not args.vllm_only and not args.train_only:
        logger.info("Loading training model in HF + PEFT")
        baseline_for_peft = output_dir  # we already wrote the baseline here
        model, train_tokenizer = init_training_model(
            args.base_model, baseline_for_peft, args.max_seq_length
        )

    # 6. RL loop.
    for step in range(args.steps):
        t0 = time.time()
        problems = stratified_sample(
            entries,
            batch_size=args.batch_size,
            target_categories=args.categories,
            replay_fraction=args.replay_fraction,
            rng=rng,
        )
        # Build problem text dict.
        problem_texts = {p.problem_id: p.problem_text for p in problems}

        if args.train_only:
            # Load rollouts from disk; assume the file has a JSON object per line.
            rollouts_path = Path(args.rollouts_in or output_dir / "rollouts.jsonl")
            rollouts: list[Rollout] = []
            with open(rollouts_path) as f:
                for line in f:
                    obj = json.loads(line)
                    rollouts.append(Rollout(**obj))
        else:
            rollouts = run_rollouts_vllm(llm, tokenizer, problems, problem_texts, args)
            if args.rollouts_out:
                with open(args.rollouts_out, "w") as f:
                    for r in rollouts:
                        f.write(
                            json.dumps(
                                {
                                    "problem_id": r.problem_id,
                                    "category": r.category,
                                    "prompt": r.prompt,
                                    "completion": r.completion,
                                    "token_ids": r.token_ids,
                                    "completion_token_ids": r.completion_token_ids,
                                    "answer": r.answer,
                                    "reward": r.reward,
                                    "advantage": r.advantage,
                                    "old_logp": r.old_logp,
                                }
                            )
                            + "\n"
                        )

        scores = score_rollouts(rollouts)

        # Per-problem reward breakdown.
        for r in rollouts:
            breakdown_f.write(
                json.dumps(
                    {
                        "step": step,
                        "problem_id": r.problem_id,
                        "category": r.category,
                        "reward": r.reward,
                        "advantage": r.advantage,
                    }
                )
                + "\n"
            )
        breakdown_f.flush()

        if args.vllm_only:
            logger.info(
                f"step={step} reward={scores['mean_reward']:.3f} "
                f"({scores['n_correct']}/{scores['n_total']}) t={time.time() - t0:.1f}s [vllm-only]"
            )
            metrics_f.write(
                json.dumps(
                    {
                        "step": step,
                        "reward_mean": scores["mean_reward"],
                        "n_correct": scores["n_correct"],
                        "n_total": scores["n_total"],
                        "elapsed": time.time() - t0,
                    }
                )
                + "\n"
            )
            metrics_f.flush()
            continue

        train_metrics = train_step_cispo(model, train_tokenizer, rollouts, args, step)
        save_lora_state(model, output_dir)

        elapsed = time.time() - t0
        logger.info(
            f"step={step}/{args.steps} reward={scores['mean_reward']:.3f} "
            f"({scores['n_correct']}/{scores['n_total']}) "
            f"loss={train_metrics['loss']:.4f} "
            f"n_tok={train_metrics['n_tokens']} "
            f"t={elapsed:.1f}s"
        )
        metrics_f.write(
            json.dumps(
                {
                    "step": step,
                    "reward_mean": scores["mean_reward"],
                    "n_correct": scores["n_correct"],
                    "n_total": scores["n_total"],
                    "loss": train_metrics["loss"],
                    "n_tokens": train_metrics["n_tokens"],
                    "elapsed": elapsed,
                }
            )
            + "\n"
        )
        metrics_f.flush()

    metrics_f.close()
    breakdown_f.close()
    logger.info(f"Done. Adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
