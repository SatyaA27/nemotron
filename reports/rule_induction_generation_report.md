# Rule Induction Generation Report

Generated count: 2300
Total attempted rows: 5627
Accepted rows: 2300
Train count: 2000
Validation count: 300
Validation transfer count: 30
Rejected count: 3327
Normalization rejection count: 92
Identity-collapse rejection count: 135
Ambiguity rejection count: 314
Low-output-entropy rejection count: 127
Branch-coverage rejection count: 0
Shortcut rejection count: 101
Duplicate rejection count: 0
Average number of fitting hypotheses before filtering: 1.09

## Rule-family counts

- arithmetic: 341
- bit_style: 454
- composition: 484
- conditional: 227
- digit_wise: 454
- symbolic_mapping: 340

## Difficulty counts

- easy: 454
- hard: 794
- medium: 1022
- transfer: 30

## Lengths

- Average prompt length: 292.2 chars
- Average completion length: 952.9 chars
- Average trace length: 185.8 tokens
- Token-length p50: 240.0
- Token-length p90: 293.0
- Token-length p99: 336.0
- Completion token-length p50: 184.0
- Completion token-length p90: 237.0
- Completion token-length p99: 278.0

## Normalization

- Normalized graph lengths: 1=454, 2=1236, 3=595, 4=15
- Difficulty labels before -> after: easy->easy=454, hard->hard=794, medium->medium=1022, transfer->transfer=30
- Correct-candidate positions: 1=738, 2=734, 3=430, 4=272, 5=126

## Train/validation leakage check

- Passed: True
- Prompt hash overlap: 0
- Validation transfer templates seen in train: 0
- Transfer primitives covered individually: True
- Transfer primitives covered in other training compositions: True
- Transfer primitives: count_set_bits, digit_product, digit_sum, mask_bits, multiply, reverse_digits, xor

## Rejections

- ambiguous: 314
- coverage_query_stage_noop: 2
- identity_collapse: 135
- input_sampling_failed: 32
- low_output_entropy: 127
- normalization_redundant: 82
- normalization_shorter_equivalent: 10
- normalized_difficulty_mismatch: 1749
- query_stage_noop: 315
- query_stage_removable: 460
- shortcut: 101

## Config Snapshot

```json
{
  "difficulty_blend": {
    "easy": 0.2,
    "hard": 0.35,
    "medium": 0.45
  },
  "family_blend": {
    "arithmetic": 0.15,
    "bit_style": 0.2,
    "composition": 0.2,
    "conditional": 0.1,
    "digit_wise": 0.2,
    "symbolic_mapping": 0.15
  },
  "max_attempt_multiplier": 200,
  "max_completion_chars": 1800,
  "max_prompt_chars": 4200,
  "seed": 20260603,
  "train_count": 2000,
  "validation_count": 300,
  "validation_transfer_fraction": 0.1
}
```
