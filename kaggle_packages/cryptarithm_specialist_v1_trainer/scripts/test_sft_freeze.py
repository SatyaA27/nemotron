#!/usr/bin/env python3
"""SFT-trainer freeze-invariant, token-alignment, and packaging smoke tests.

Verifies:
  1. ``enforce_lora_only_trainable`` freezes a non-LoRA parameter that was
     trainable (simulates the input embedding left trainable by
     ``enable_input_require_grads`` after ``PeftModel.from_pretrained``).
  2. LoRA parameters remain trainable after the freeze.
  3. The hard assertion in ``enforce_lora_only_trainable`` trips loudly if
     a non-LoRA parameter somehow survives the freeze loop.
  4. ``tokenize_examples`` produces ``input_ids == tokens`` and
     ``labels[i] = tokens[i] if mask[i] else -100`` (no double shift).
  5. ``save_adapter_zip`` writes a zip whose root contains exactly
     ``adapter_config.json`` and ``adapter_model.safetensors``.

CPU-only; does not require the 30B model, GPU, peft, or transformers. Only
``torch`` and ``safetensors`` are required for the fake-model and packaging
fixtures, and they are imported lazily inside the test functions.
"""

from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _make_fake_peft_model():
    """Tiny stand-in for a PeftModel that exposes ``named_parameters`` with
    a realistic mix of LoRA and base-model parameter names, including an
    input embedding that has been left trainable by
    ``enable_input_require_grads``."""
    import torch.nn as nn

    class FakePeftModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Simulates base_model.model.embed_tokens.weight left trainable
            # so grad-ckpt can backprop through it. This is the exact shape
            # of the bug we are guarding against.
            self.embed_tokens = nn.Embedding(4, 4)
            self.embed_tokens.weight.requires_grad = True
            # A frozen base attention weight (typical after PEFT freeze).
            self.layers_0_self_attn_q_proj = nn.Linear(4, 4, bias=False)
            self.layers_0_self_attn_q_proj.weight.requires_grad = False
            # LoRA adapters — these must stay trainable through the freeze.
            self.layers_0_self_attn_q_proj_lora_A = nn.Linear(4, 2, bias=False)
            self.layers_0_self_attn_q_proj_lora_A.weight.requires_grad = True
            self.layers_0_self_attn_q_proj_lora_B = nn.Linear(2, 4, bias=False)
            self.layers_0_self_attn_q_proj_lora_B.weight.requires_grad = True
            self.layers_0_self_attn_v_proj_lora_A = nn.Linear(4, 2, bias=False)
            self.layers_0_self_attn_v_proj_lora_A.weight.requires_grad = True
            self.layers_0_self_attn_v_proj_lora_B = nn.Linear(2, 4, bias=False)
            self.layers_0_self_attn_v_proj_lora_B.weight.requires_grad = True

    return FakePeftModel()


def test_freeze_locks_non_lora_trainable_embedding() -> None:
    """The simulated embedding was trainable going in; the freeze must
    drive ``non_lora_trainable_parameters`` and
    ``embedding_trainable_parameters`` to 0 and leave the LoRA params
    trainable."""
    from kaggle_train_lora import enforce_lora_only_trainable

    model = _make_fake_peft_model()
    diagnostics = enforce_lora_only_trainable(model)
    pre = diagnostics["pre_freeze"]
    post = diagnostics["post_freeze"]
    # Pre-freeze: the simulated embedding is the smoking gun.
    assert pre["embedding_trainable_parameters"] > 0, pre
    assert pre["non_lora_trainable_parameters"] > 0, pre
    assert any("embed" in name for name in pre["sample_non_lora_trainable_names"]), pre
    # Post-freeze: only LoRA params remain trainable.
    assert post["non_lora_trainable_parameters"] == 0, post
    assert post["embedding_trainable_parameters"] == 0, post
    assert post["lora_trainable_parameters"] > 0, post
    assert post["sample_non_lora_trainable_names"] == [], post
    # Walk the model to confirm the invariant holds parameter-by-parameter.
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            assert parameter.requires_grad, f"LoRA param was frozen: {name}"
        else:
            assert not parameter.requires_grad, (
                f"non-LoRA param still trainable after freeze: {name}"
            )


def test_freeze_asserts_on_uncaught_non_lora() -> None:
    """A subclass that re-enables a non-LoRA param AFTER the freeze loop
    must trip the hard assertion with the offending names listed."""
    import torch.nn as nn

    from kaggle_train_lora import assert_lora_only_trainable

    class SneakyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Honest LoRA.
            self.layer0_lora_A = nn.Linear(2, 2, bias=False)
            self.layer0_lora_A.weight.requires_grad = True
            # Hidden non-LoRA tensor that survives the freeze invariant
            # (it must be caught by the assertion, not silently allowed).
            self.hidden = nn.Linear(2, 2, bias=False)
            self.hidden.weight.requires_grad = True

    model = SneakyModel()
    raised = False
    try:
        assert_lora_only_trainable(model)
    except RuntimeError as exc:
        raised = True
        message = str(exc)
        assert "Non-LoRA parameters remain trainable after freeze" in message, message
        assert "hidden.weight" in message, message
    assert raised, "Expected RuntimeError when a non-LoRA param survives the freeze"


def test_freeze_keeps_lora_trainable() -> None:
    """Even with multiple LoRA targets (q, v, k, o, lm_head), every LoRA
    parameter must remain trainable and every non-LoRA parameter must be
    frozen, with the per-family counts summing correctly."""
    import torch.nn as nn

    from kaggle_train_lora import enforce_lora_only_trainable, module_family

    class MultiTargetModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Base embedding (must freeze).
            self.embed_tokens = nn.Embedding(8, 8)
            self.embed_tokens.weight.requires_grad = True
            # 4 attention targets with realistic names so module_family
            # classifies them as "attention".
            for target in ("q_proj", "k_proj", "v_proj", "o_proj"):
                a = nn.Linear(8, 4, bias=False)
                a.weight.requires_grad = True
                b = nn.Linear(4, 8, bias=False)
                b.weight.requires_grad = True
                # Use PEFT-shaped names with "self_attn" so the family
                # classifier groups them under "attention".
                self._modules[
                    f"base_model.model.layers.0.self_attn.{target}.lora_A.default"
                ] = a
                self._modules[
                    f"base_model.model.layers.0.self_attn.{target}.lora_B.default"
                ] = b
            # 1 lm_head target.
            a = nn.Linear(8, 4, bias=False)
            a.weight.requires_grad = True
            b = nn.Linear(4, 8, bias=False)
            b.weight.requires_grad = True
            self._modules["base_model.model.lm_head.lora_A.default"] = a
            self._modules["base_model.model.lm_head.lora_B.default"] = b

    model = MultiTargetModel()
    diagnostics = enforce_lora_only_trainable(model)
    post = diagnostics["post_freeze"]
    # 5 targets × 2 (A+B) × (8*4 + 4*8) = 5*64 = 320 trainable params.
    assert post["lora_trainable_parameters"] == 320, post
    assert post["non_lora_trainable_parameters"] == 0, post
    assert post["embedding_trainable_parameters"] == 0, post
    # lm_head family: 1 target × 2 (A+B) × 64 = 64 params.
    assert post["trainable_parameters_by_family"]["lm_head"] == 64, post
    # attention family: 4 targets × 2 (A+B) × 64 = 256 params.
    assert post["trainable_parameters_by_family"]["attention"] == 256, post
    # Sanity-check module_family is classifying the fake names correctly.
    assert (
        module_family("base_model.model.layers.0.self_attn.q_proj.lora_A.weight")
        == "attention"
    )
    assert module_family("base_model.model.lm_head.lora_A.default.weight") == "lm_head"


def test_token_alignment_uses_full_tokens() -> None:
    """``tokenize_examples`` must produce ``input_ids == tokens`` and
    ``labels[i] = tokens[i] if mask[i] else -100`` — the HF causal LM head
    handles the next-token shift internally, so the pre-shifted form is
    a double shift."""
    from kaggle_train_lora import CorpusExample, tokenize_examples

    with tempfile.TemporaryDirectory() as tmp:
        corpus_dir = Path(tmp)
        pid = "smoke_alignment"
        segment = "synthetic.jsonl"
        # 7 tokens: 3 prompt-masked, 4 supervised.
        token_ids = [10, 11, 12, 13, 14, 15, 16]
        mask = [0, 0, 0, 1, 1, 1, 1]
        seg_dir = corpus_dir / pid
        seg_dir.mkdir(parents=True, exist_ok=True)
        with (seg_dir / segment).open("w") as f:
            for tid, m in zip(token_ids, mask):
                f.write(
                    json.dumps({"tokens": [tid], "type": "unmasked" if m else "masked"})
                    + "\n"
                )
        example = CorpusExample(
            problem_id=pid,
            segment=segment,
            category="cryptarithm_deduce",
            masked_token_count=3,
            unmasked_token_count=4,
            token_count=7,
        )
        tokenized, _ = tokenize_examples(
            [example], corpus_dir=corpus_dir, max_seq_length=64
        )
        assert len(tokenized) == 1, tokenized
        out = tokenized[0]
        # Corrected: input_ids is the full tokens list.
        assert out.input_ids == token_ids, out.input_ids
        # Corrected: labels are the tokens at each position, masked by mask.
        expected_labels = [
            token if train else -100 for token, train in zip(token_ids, mask)
        ]
        assert out.labels == expected_labels, out.labels
        # Defensive: the old (pre-fix) double-shifted forms must NOT appear.
        assert out.labels != token_ids[1:], out.labels
        assert out.input_ids != token_ids[:-1], out.input_ids


def test_packaging_writes_only_required_files() -> None:
    """``save_adapter_zip`` must produce a zip whose root contains
    exactly ``adapter_config.json`` and ``adapter_model.safetensors`` —
    no stray ``__pycache__``, ``.DS_Store``, tokenizer files, or
    training-state directories."""
    from kaggle_train_lora import save_adapter_zip

    with tempfile.TemporaryDirectory() as tmp:
        adapter_dir = Path(tmp) / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": 8,
                    "target_modules": ["q_proj"],
                }
            )
        )
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError:
            raise SystemExit("safetensors and torch are required for this test")
        save_file(
            {
                "lora_A.weight": torch.zeros(8, 4),
                "lora_B.weight": torch.zeros(4, 8),
            },
            str(adapter_dir / "adapter_model.safetensors"),
        )
        out_zip = Path(tmp) / "submission.zip"
        save_adapter_zip(adapter_dir, out_zip)
        with zipfile.ZipFile(out_zip) as zf:
            names = sorted(info.filename for info in zf.infolist() if not info.is_dir())
        assert names == ["adapter_config.json", "adapter_model.safetensors"], names


def main() -> int:
    test_freeze_locks_non_lora_trainable_embedding()
    test_freeze_asserts_on_uncaught_non_lora()
    test_freeze_keeps_lora_trainable()
    test_token_alignment_uses_full_tokens()
    test_packaging_writes_only_required_files()
    print(
        "OK SFT freeze smoke: freeze invariant, hard assertion, "
        "token alignment, and adapter packaging verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
