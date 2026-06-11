# diverse_reasoning_v1 — verified candidate training-data pool

Isolated, data-only candidate pool for future Nemotron SFT experiments.
Built on branch `mythos-diverse-data-v1` (base commit `c3214bcae0`).
**Nothing here is wired into any trainer, RL loop, or Kaggle package.**

Target categories and eventual intended row-level SFT mix:

```
bit_manipulation:      10%
cryptarithm_guess:     20%
cryptarithm_deduce:    20%
replay_other:          50%
```

## Files

| File | Contents |
|---|---|
| `coverage_analysis.md` | Coverage-gap analysis of the existing corpus + locally reproduced reasoner accuracy |
| `candidates.jsonl` | Every generated candidate (pre-verification), with provenance |
| `accepted_verified.jsonl` | Independently verified, deduplicated rows (prompt + completion + metadata) |
| `rejected.jsonl` | Rejected candidates with `rejection_reason` |
| `manifest.json` | Per-category diversity/rejection audit and existing-corpus overlap report |
| `safe_mix_preview/` | Deterministic 1600-row preview mix (see its README) |
| `tools/` | Generator + pipeline code (data-only, separate from trainer code) |

## How rows were produced and verified

Generation (`tools/generate_cryptarithm.py`, `tools/generate_bit.py`) uses
its **own** operator/rule evaluators and the exact official prompt templates
(verified byte-for-byte against 823/823 cryptarithm and 1602/1602 bit
official prompts).

Every accepted row passed an independent deterministic verifier separate
from the generator, run **blind** (no access to the embedded answer):

- `cryptarithm_deduce`: `reasoners/cryptarithm_v2.solve_v2` with
  `expected_answer=None` must return `solved` with **exactly one** consistent
  answer (consensus-derived answers are rejected as ambiguous) equal to the
  generator's embedded answer.
- `cryptarithm_guess`: same blind solve; the query operator symbol never
  appears in the examples, so a unique mapping-level answer cannot exist —
  the category's intrinsic mechanism is consensus across all consistent
  (mapping, operator) solutions. A row is accepted only when the blind
  consensus answer equals the embedded answer (`accepted_via_consensus` is
  reported in the manifest).
- `bit_manipulation`: two independent layers — (1) an exhaustive enumeration
  of the full supported per-bit rule space (I/NOT/constants/AND/OR/XOR/
  AND-NOT/OR-NOT/XOR-NOT/CH/MAJ over all source-bit combinations) must prove
  the query output is uniquely determined by the examples; (2) the
  production reasoner `reasoning_bit_manipulation` must blindly reproduce
  the embedded answer from the prompt alone. Queries are *chosen* to be
  uniquely determined, so no intrinsically ambiguous problem is emitted.

Completions are the deterministic reasoning traces produced by the
repository's reasoners (`render_trace` for cryptarithm, the bit reasoner's
trace), i.e. the same supervision format as the existing harvested corpus.

Dedup keys: symbol-renaming-invariant problem identity, normalized prompt,
and (prompt → answer) conflict detection. Every accepted row was also
checked against the existing corpus (normalized prompt hash + problem
identity); the manifest reports zero overlap.

## Honest-accuracy note (reported vs reproduced)

The collaborator-reported "~70%" cryptarithm reasoner accuracy is the
**anchored harvest rate** (`rule_found`), which may consume the stored
ground-truth answer. Locally reproduced **blind** accuracy at base commit is
47.0% (deduce), 0.0% (guess), 90.1% (bit) — see `coverage_analysis.md` §2.
This pool's verification never uses anchoring: the embedded ground truth is
known by construction and the solver must find it blind.

## Boxed-extraction constraint (`}` answers)

The official metric extracts the last non-empty `\boxed{[^}]*}` group, so an
answer containing the digit symbol `}` cannot be represented in boxed format
at all (91/823 official cryptarithm problems have such answers, and the
existing harvest pipeline silently drops them via its `rule_found` gate —
0 of 635 harvested cryptarithm traces have a `}` answer). This pool applies
the same gate explicitly: rows whose completion the official extractor would
mis-read are rejected with verifier status `boxed_extraction_mismatch`.

## Unsupported semantics intentionally NOT generated

- decimal/hex bit prompts, signed arithmetic, bit-count/parity question
  forms: the benchmark uses a single fixed 8-bit binary template and
  8-char binary answers only;
- cryptarithm equation shapes other than `XX op YY = OUT` (the benchmark is
  fixed at 5-char inputs), and answer positions/formats other than the
  encrypted result string.

Diversity is therefore expressed inside the supported space: operator/rule
families, preprocess branches, operand/result lengths, carry/borrow signs,
exposure of digits, example counts, boundary values, consensus shapes and
difficulty tiers (see `manifest.json` breakdowns).

## Reproduction

```bash
uv run --frozen python data_candidate_pools/diverse_reasoning_v1/tools/build_pool.py
uv run --frozen python scripts/build_verified_safe_mix.py \
  --target-pool data_candidate_pools/diverse_reasoning_v1/accepted_verified.jsonl \
  --existing-replay-pool . \
  --output-dir data_candidate_pools/diverse_reasoning_v1/safe_mix_preview \
  --total-train-rows 1600 --selection-seed 20260611
uv run --frozen python -m pytest tests/test_diverse_reasoning_pool_v1.py
```
