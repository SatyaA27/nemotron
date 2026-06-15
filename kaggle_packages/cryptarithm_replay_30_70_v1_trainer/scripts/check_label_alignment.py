#!/usr/bin/env python3
"""Read-only label-alignment diagnostic for the diverse_reasoning_sft_v1 trainer.

Computes three loss variants per example on the loaded baseline adapter:

* Variant A — current trainer path:
      input_ids = tokens[:-1]
      labels    = masked_labels[1:]
  passed to ``model(input_ids=..., labels=...)`` and read off ``outputs.loss``.

* Variant B — standard causal-LM path:
      input_ids = tokens
      labels    = masked_labels
  passed to ``model(input_ids=..., labels=...)``; the model's
  ``ForCausalLMLoss`` performs the single internal shift.

* Variant C — manual next-token cross-entropy reference:
      logits    = model(input_ids=tokens).logits
      shift_logits = logits[..., :-1, :]
      shift_labels = masked_labels[..., 1:]
      loss      = F.cross_entropy(shift_logits.float(), shift_labels,
                                  ignore_index=-100, reduction="mean")

No optimizer step, no ``save_pretrained``, no normalization changes, no
second model load — the script reuses the trainer's existing
``normalize_adapter_for_peft`` and ``load_base_and_adapter`` helpers.

Run from the package root (the Kaggle cell in the task description is one
example):

    python3 scripts/check_label_alignment.py \\
        --adapter /kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086 \\
        --output-json /kaggle/working/label_alignment_diagnostic.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent

# Reuse the trainer module living in the same directory.
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import kaggle_train_lora as trainer  # noqa: E402

DEFAULT_BASE_MODEL = trainer.DEFAULT_BASE_MODEL_PATH
DEFAULT_ADAPTER = Path(
    "/kaggle/input/datasets/satyasrinivasanandh/nemotron-multi-adapters/multi_adapters/baseline_086"
)
DEFAULT_CORPUS_INDEX = PACKAGE_DIR / "corpus.jsonl"
DEFAULT_CORPUS_DIR = PACKAGE_DIR / "corpus"
DEFAULT_MAX_SEQ_LENGTH = 8192
DEFAULT_OUTPUT_JSON = Path("/kaggle/working/label_alignment_diagnostic.json")

# Deterministic example selection: 2 from each diverse target category, 1
# from each of cipher and gravity (5 of 6 replay categories; 8 rows total).
PRIMARY_CATEGORIES: tuple[str, ...] = (
    "bit_manipulation",
    "cryptarithm_guess",
    "cryptarithm_deduce",
)
PRIMARY_PICKS = 2
REPLAY_CATEGORIES: tuple[str, ...] = ("cipher", "gravity")
REPLAY_PICKS = 1

# Verdict thresholds (see ``compute_verdict`` for derivation).
B_C_TOLERANCE = 0.5
A_B_GAP = 0.5
NO_SHIFT_TOLERANCE = 0.5

# Search patterns for the source inspection. Each pattern is matched against
# the text of candidate modeling / loss files; the first hit is reported.
SHIFT_PATTERNS: tuple[tuple[str, str], ...] = (
    (
        r"nn\.functional\.pad\(labels,\s*\(0,\s*1\),\s*value=ignore_index\)",
        "ForCausalLMLoss pad+shift (transformers default)",
    ),
    (
        r"shift_labels\s*=\s*labels\[\.\.\.,\s*1:\]\.contiguous\(\)",
        "shift_labels = labels[..., 1:] (causal shift)",
    ),
    (
        r"shift_logits\s*=\s*logits\[\.\.\.,\s*:-1,\s*:\]",
        "shift_logits = logits[..., :-1, :] (causal shift)",
    ),
    (
        r"labels\s*=\s*labels\[\.\.\.,\s*1:\]",
        "labels = labels[..., 1:] (loss shift)",
    ),
    (
        r"logits\s*=\s*logits\[\.\.\.,\s*:-1,\s*:",
        "logits = logits[..., :-1, :] (loss shift)",
    ),
)

SEARCH_DIRS: tuple[str, ...] = (
    "modeling_nemotron.py",
    "modeling_nemotron_h.py",
    "modeling_mistral.py",
    "modeling_llama.py",
    "loss_utils.py",
)


def log(message: str) -> None:
    print(f"[check_label_alignment] {message}", flush=True)


@dataclass(frozen=True)
class ExamplePick:
    problem_id: str
    segment: str
    category: str
    tokens: list[int]
    mask: list[int]
    original_length: int
    truncated_length: int

    @property
    def sequence_length(self) -> int:
        return self.truncated_length


def _select_top(
    examples: list[trainer.CorpusExample],
    *,
    category: str,
    n: int,
) -> list[trainer.CorpusExample]:
    bucket = sorted(
        [e for e in examples if e.category == category],
        key=lambda e: (e.problem_id, e.segment),
    )
    if len(bucket) < n:
        raise ValueError(
            f"need at least {n} packaged examples for {category!r}, found {len(bucket)}"
        )
    return bucket[:n]


def pick_examples(
    examples: list[trainer.CorpusExample],
) -> list[trainer.CorpusExample]:
    """Deterministic selection of 8 examples spanning the required categories."""
    picked: list[trainer.CorpusExample] = []
    for category in PRIMARY_CATEGORIES:
        picked.extend(_select_top(examples, category=category, n=PRIMARY_PICKS))
    for category in REPLAY_CATEGORIES:
        picked.extend(_select_top(examples, category=category, n=REPLAY_PICKS))
    return picked


def load_picked_examples(
    examples: list[trainer.CorpusExample],
    *,
    corpus_dir: Path,
    max_seq_length: int,
) -> list[ExamplePick]:
    out: list[ExamplePick] = []
    for example in examples:
        tokens, mask = trainer.load_tokens_for_example(example, corpus_dir)
        original_length = len(tokens)
        truncated_length = min(original_length, max_seq_length)
        if truncated_length < 2:
            raise ValueError(
                f"example {example.problem_id}/{example.segment} is too short "
                f"({original_length} tokens)"
            )
        out.append(
            ExamplePick(
                problem_id=example.problem_id,
                segment=example.segment,
                category=example.category,
                tokens=list(tokens[:truncated_length]),
                mask=list(mask[:truncated_length]),
                original_length=original_length,
                truncated_length=truncated_length,
            )
        )
    return out


def build_masked_labels(tokens: list[int], mask: list[int]) -> list[int]:
    """Mirror ``corpus.py`` convention: mask==1 means target (supervised)."""
    return [tok if m == 1 else -100 for tok, m in zip(tokens, mask)]


def supervised_count(masked_labels: list[int]) -> int:
    return sum(1 for label in masked_labels if label != -100)


@dataclass
class VariantLosses:
    a: float
    b: float
    c: float
    supervised_token_count: int
    sequence_length: int


def _next_token_ce(logits: Any, masked_labels_tensor: Any) -> Any:
    """Variant C: manual next-token CE from logits.

    logits: [B, T, V], masked_labels: [B, T]. Returns scalar mean cross-entropy
    over positions where masked_labels[..., 1:] != -100.
    """
    import torch.nn.functional as F

    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = masked_labels_tensor[..., 1:].contiguous()
    flat_logits = shift_logits.reshape(-1, shift_logits.size(-1)).float()
    flat_labels = shift_labels.reshape(-1)
    return F.cross_entropy(
        flat_logits, flat_labels, ignore_index=-100, reduction="mean"
    )


def compute_losses(
    model: Any,
    example: ExamplePick,
    masked_labels: list[int],
    device: Any,
) -> VariantLosses:
    import torch

    tokens_tensor_a = torch.tensor(
        [example.tokens[:-1]], dtype=torch.long, device=device
    )
    labels_a = torch.tensor([masked_labels[1:]], dtype=torch.long, device=device)
    tokens_tensor_b = torch.tensor([example.tokens], dtype=torch.long, device=device)
    labels_b = torch.tensor([masked_labels], dtype=torch.long, device=device)
    masked_labels_tensor = torch.tensor(
        [masked_labels], dtype=torch.long, device=device
    )

    supervised = supervised_count(masked_labels[1:])

    with torch.inference_mode():
        outputs_a = model(input_ids=tokens_tensor_a, labels=labels_a)
        outputs_b = model(input_ids=tokens_tensor_b, labels=labels_b)
        outputs_c = model(input_ids=tokens_tensor_b)
    loss_a = float(outputs_a.loss.detach().cpu().item())
    loss_b = float(outputs_b.loss.detach().cpu().item())
    loss_c = float(
        _next_token_ce(outputs_c.logits, masked_labels_tensor).detach().cpu().item()
    )
    del outputs_a, outputs_b, outputs_c
    return VariantLosses(
        a=loss_a,
        b=loss_b,
        c=loss_c,
        supervised_token_count=supervised,
        sequence_length=example.sequence_length,
    )


def print_first_supervised_targets(
    *,
    example: ExamplePick,
    masked_labels: list[int],
    tokenizer: Any,
    n: int = 10,
) -> None:
    """Trainer view: for each non-(-100) position in masked_labels[1:],
    show ``tokens[i-1]`` (input) and ``tokens[i]`` (target) for the first n.
    """
    log(
        f"--- First supervised target positions for "
        f"{example.category}/{example.problem_id} (trainer view) ---"
    )
    log(
        f"{'pos':>4} {'input_id':>9} {'target_id':>10}  "
        f"{'input_token':<40}  target_token"
    )
    shown = 0
    for i, label in enumerate(masked_labels[1:], start=1):
        if label == -100:
            continue
        input_id = example.tokens[i - 1]
        target_id = example.tokens[i]
        try:
            input_text = tokenizer.decode([input_id])
            target_text = tokenizer.decode([target_id])
        except Exception:
            input_text = repr(input_id)
            target_text = repr(target_id)
        log(
            f"{i:>4} {input_id:>9} {target_id:>10}  {input_text!r:<40}  {target_text!r}"
        )
        shown += 1
        if shown >= n:
            break


def _candidate_search_paths(base_model: Path) -> list[Path]:
    """Files we will grep for shift logic.

    Order: the mounted base model (which may carry a vendored NemotronH
    modeling file) and then the installed ``transformers`` package, with
    ``loss_utils.py`` last (it always shifts via the default).
    """
    candidates: list[Path] = []
    for subdir in (
        "modeling_nemotron_h.py",
        "modeling_nemotron.py",
        "modeling_llama.py",
    ):
        candidate = base_model / subdir
        if candidate.is_file():
            candidates.append(candidate)
    for filename in SEARCH_DIRS:
        candidate = base_model / filename
        if candidate.is_file():
            candidates.append(candidate)
    try:
        import transformers

        pkg_root = Path(transformers.__file__).resolve().parent
        for filename in ("loss_utils.py",):
            candidate = pkg_root / "loss" / filename
            if candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)
        for filename in SEARCH_DIRS:
            for sub in (
                "models/nemotron_h",
                "models/nemotron",
                "models/llama",
                "models/mistral",
            ):
                candidate = pkg_root / sub / filename
                if candidate.is_file() and candidate not in candidates:
                    candidates.append(candidate)
    except Exception:
        pass
    return candidates


@dataclass
class SourceInspection:
    found_internal_shift: bool
    file: str | None
    line: int | None
    pattern: str | None
    description: str | None
    snippet: str | None
    candidate_files_searched: list[str] = field(default_factory=list)


def inspect_source_for_internal_shift(*, base_model: Path) -> SourceInspection:
    """Grep candidate modeling / loss files for an internal label shift."""
    candidates = _candidate_search_paths(base_model)
    candidate_paths = [str(p) for p in candidates]
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for pattern, description in SHIFT_PATTERNS:
            match = re.search(pattern, text)
            if not match:
                continue
            line_number = text.count("\n", 0, match.start()) + 1
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.start())
            if line_end == -1:
                line_end = len(text)
            snippet = text[line_start:line_end].strip()
            return SourceInspection(
                found_internal_shift=True,
                file=str(path),
                line=line_number,
                pattern=pattern,
                description=description,
                snippet=snippet,
                candidate_files_searched=candidate_paths,
            )
    return SourceInspection(
        found_internal_shift=False,
        file=None,
        line=None,
        pattern=None,
        description=None,
        snippet=None,
        candidate_files_searched=candidate_paths,
    )


def compute_verdict(
    *,
    losses: list[VariantLosses],
    inspection: SourceInspection,
) -> str:
    a_mean = statistics.fmean([loss.a for loss in losses])
    b_mean = statistics.fmean([loss.b for loss in losses])
    c_mean = statistics.fmean([loss.c for loss in losses])
    b_close_c = abs(b_mean - c_mean) < B_C_TOLERANCE
    a_materially_worse = (a_mean - b_mean) > A_B_GAP
    triple_close = (
        abs(a_mean - b_mean) < NO_SHIFT_TOLERANCE
        and abs(b_mean - c_mean) < NO_SHIFT_TOLERANCE
    )
    if inspection.found_internal_shift and b_close_c and a_materially_worse:
        return "CONFIRMED_DOUBLE_SHIFT"
    if not inspection.found_internal_shift and triple_close:
        return "NO_DOUBLE_SHIFT"
    return "INCONCLUSIVE"


def run_diagnostic(
    *,
    base_model: Path,
    adapter: Path,
    corpus_index: Path,
    corpus_dir: Path,
    max_seq_length: int,
    output_json: Path | None,
) -> int:
    log(f"Base-model path: {base_model}")
    log(f"Adapter: {adapter}")
    log(f"Corpus index: {corpus_index}")
    log(f"Corpus dir: {corpus_dir}")
    log(f"Max sequence length: {max_seq_length}")

    from transformers import AutoTokenizer

    inspection = inspect_source_for_internal_shift(base_model=base_model)
    if inspection.found_internal_shift:
        log(
            "Source inspection: INTERNAL SHIFT FOUND at "
            f"{inspection.file}:{inspection.line}"
        )
        log(f"  pattern: {inspection.pattern}")
        log(f"  description: {inspection.description}")
        log(f"  snippet: {inspection.snippet}")
    else:
        log("Source inspection: no internal label shift pattern found")
    log(f"  candidate files searched: {inspection.candidate_files_searched}")

    examples = trainer.load_corpus_index(corpus_index)
    log(f"Loaded {len(examples)} examples from corpus index")

    picked = pick_examples(examples)
    log(f"Deterministic selection: {len(picked)} examples")
    picked_with_tokens = load_picked_examples(
        picked, corpus_dir=corpus_dir, max_seq_length=max_seq_length
    )
    for example in picked_with_tokens:
        log(
            f"  picked {example.category:>22} {example.problem_id}/{example.segment} "
            f"len={example.original_length}"
            + (
                f" (truncated to {example.truncated_length})"
                if example.truncated_length != example.original_length
                else ""
            )
        )

    # Single load, single adapter normalization — same as the trainer.
    work_root = Path(tempfile.mkdtemp(prefix="label_align_", dir=tempfile.gettempdir()))
    try:
        normalized_dir, _ = trainer.normalize_adapter_for_peft(adapter, work_root)

        # Use SimpleNamespace (not a class body) so the function-local
        # `base_model` binding is visible — class bodies do not close over
        # the enclosing function's local namespace.
        from types import SimpleNamespace

        load_args = SimpleNamespace(
            base_model=base_model,
            output_dir=work_root / "artifact",
            output_zip=work_root / "artifact.zip",
            diagnostics_json=None,
            strict_adapter_validation=False,
            compatibility_override=[],
        )
        model = trainer.load_base_and_adapter(load_args, normalized_dir)

        tokenizer = AutoTokenizer.from_pretrained(
            base_model, trust_remote_code=True, local_files_only=True
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        device = next(model.parameters()).device
        log(f"Model device: {device}")

        results: list[dict[str, Any]] = []
        losses: list[VariantLosses] = []
        for example in picked_with_tokens:
            masked_labels = build_masked_labels(example.tokens, example.mask)
            variant = compute_losses(model, example, masked_labels, device)
            losses.append(variant)
            results.append(
                {
                    "problem_id": example.problem_id,
                    "segment": example.segment,
                    "category": example.category,
                    "sequence_length": variant.sequence_length,
                    "supervised_token_count": variant.supervised_token_count,
                    "variant_a_loss": variant.a,
                    "variant_b_loss": variant.b,
                    "variant_c_loss": variant.c,
                }
            )
            log(
                f"  {example.category:>22} {example.problem_id} "
                f"len={variant.sequence_length:>5} "
                f"sup={variant.supervised_token_count:>5}  "
                f"A={variant.a:>9.4f}  B={variant.b:>9.4f}  C={variant.c:>9.4f}"
            )

        a_values = [v.a for v in losses]
        b_values = [v.b for v in losses]
        c_values = [v.c for v in losses]
        a_mean = statistics.fmean(a_values)
        b_mean = statistics.fmean(b_values)
        c_mean = statistics.fmean(c_values)
        log("")
        log("=== Aggregate ===")
        log(f"  Variant A mean={a_mean:.4f}  median={statistics.median(a_values):.4f}")
        log(f"  Variant B mean={b_mean:.4f}  median={statistics.median(b_values):.4f}")
        log(f"  Variant C mean={c_mean:.4f}  median={statistics.median(c_values):.4f}")
        log(f"  B - A mean = {b_mean - a_mean:+.4f}")
        log(f"  C - B mean = {c_mean - b_mean:+.4f}")
        log(f"  C - A mean = {c_mean - a_mean:+.4f}")

        log("")
        first_example = picked_with_tokens[0]
        first_masked = build_masked_labels(first_example.tokens, first_example.mask)
        print_first_supervised_targets(
            example=first_example,
            masked_labels=first_masked,
            tokenizer=tokenizer,
            n=10,
        )

        verdict = compute_verdict(losses=losses, inspection=inspection)
        log("")
        log(f"VERDICT: {verdict}")

        if output_json is not None:
            payload = {
                "verdict": verdict,
                "base_model": str(base_model),
                "adapter": str(adapter),
                "corpus_index": str(corpus_index),
                "corpus_dir": str(corpus_dir),
                "max_seq_length": max_seq_length,
                "source_inspection": asdict(inspection),
                "thresholds": {
                    "b_c_tolerance": B_C_TOLERANCE,
                    "a_b_gap": A_B_GAP,
                    "no_shift_tolerance": NO_SHIFT_TOLERANCE,
                },
                "picks": [
                    {
                        "category": e.category,
                        "problem_id": e.problem_id,
                        "segment": e.segment,
                        "original_length": e.original_length,
                        "truncated_length": e.truncated_length,
                    }
                    for e in picked_with_tokens
                ],
                "per_example": results,
                "aggregate": {
                    "variant_a_mean": a_mean,
                    "variant_a_median": statistics.median(a_values),
                    "variant_b_mean": b_mean,
                    "variant_b_median": statistics.median(b_values),
                    "variant_c_mean": c_mean,
                    "variant_c_median": statistics.median(c_values),
                    "variant_b_minus_a_mean": b_mean - a_mean,
                    "variant_c_minus_b_mean": c_mean - b_mean,
                    "variant_c_minus_a_mean": c_mean - a_mean,
                },
            }
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            log(f"Wrote diagnostic JSON: {output_json}")
        return 0
    finally:
        # Best-effort cleanup; do not crash if removal fails.
        try:
            import shutil

            shutil.rmtree(work_root, ignore_errors=True)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--corpus-index", type=Path, default=DEFAULT_CORPUS_INDEX)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args(argv)
    if args.max_seq_length < 2:
        raise SystemExit("--max-seq-length must be at least 2")
    return run_diagnostic(
        base_model=args.base_model,
        adapter=args.adapter,
        corpus_index=args.corpus_index,
        corpus_dir=args.corpus_dir,
        max_seq_length=args.max_seq_length,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    raise SystemExit(main())
