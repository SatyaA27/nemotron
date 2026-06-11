# Coverage-gap analysis — diverse_reasoning_v1

Branch: `mythos-diverse-data-v1` · Base commit: `c3214bcae0` · Date: 2026-06-11

Target categories: `bit_manipulation`, `cryptarithm_guess`, `cryptarithm_deduce`.

## 1. Sources inspected

| Artifact | Role |
|---|---|
| `problems/*.jsonl` (9,502 files) | Official benchmark problems (prompt, examples, question, stored answer) |
| `problems.jsonl` | Per-problem solve status index (`rule_found` / `hypothesis_formed` / `rule_unknown`) |
| `reasoning/*.txt` | Harvested deterministic reasoning traces (SFT completions) |
| `corpus.jsonl` + `corpus/<id>/synthetic.jsonl` | Tokenized SFT corpus index (masked/unmasked token counts) |
| `reasoners/cryptarithm_v2.py` | Improved cryptarithm solver/verifier (commit `c3214bcae0`) |
| `reasoners/bit_manipulation.py` | Improved bit reasoner (commit `e5d02ff537`) |
| `artifacts/cryptarithm_v2_benchmark.json`, `artifacts/cryptarithm_mining_phase*.jsonl`, `artifacts/cryptarithm_classify2.json` | Prior evaluation/mining artifacts |
| `scripts/eval_cryptarithm_quick.py`, `scripts/benchmark_cryptarithm_v2.py` | Existing evaluation harnesses |
| `tests/test_cryptarithm_v2.py` | Existing reasoner tests |

## 2. Reported vs locally reproduced reasoner accuracy

Reported (collaborator): cryptarithm_guess ≈ 70%, cryptarithm_deduce ≈ 70%, bit_manipulation ≈ +5 pp.

Recorded in `problems.jsonl` (status == `rule_found`, i.e. a harvested trace whose
\boxed answer passes the official verifier — **answer-anchored harvesting is allowed here**):

| category | rule_found | total | rate |
|---|---|---|---|
| bit_manipulation | 1443 | 1602 | 90.1% |
| cryptarithm_deduce | 515 | 659 | 78.1% |
| cryptarithm_guess | 120 | 164 | 73.2% |

Locally reproduced **blind** accuracy (solver run with `expected_answer=None`,
no anchored fallback, no expected-answer disambiguation; verifier =
`official_verify` / `compare_answer` against the stored answer; full official
problem sets; 5 s timeout per problem; this session, commit `c3214bcae0`):

| category | evaluated | correct | incorrect-solved | ambiguous | unsolved | timeout | blind accuracy |
|---|---|---|---|---|---|---|---|
| bit_manipulation (`reasoning_bit_manipulation`) | 1602 | 1443 | 159 (trace produced, wrong/unverified) | — | — | — | **90.1%** |
| cryptarithm_deduce (`solve_v2`) | 659 | 310 | 28 | 220 | 99 | 2 | **47.0%** |
| cryptarithm_guess (`solve_v2`) | 164 | 0 | 0 | 144 | 19 | 1 | **0.0%** |

Conclusion: the reported ~70% figures for the cryptarithm categories are
**rule_found (anchored-harvest) rates, not blind solve rates**. The anchored
fallback (`_solve_anchored`) and expected-answer disambiguation in
`solve_v2` consume the stored ground-truth answer; they are legitimate for
SFT-trace harvesting but must not be confused with reasoner accuracy.
`cryptarithm_guess` is *intrinsically* ambiguous blind (the query operator
symbol never appears in the examples), so blind `solve_v2` abstains on
essentially every guess problem. The bit_manipulation 90.1% reproduces
exactly and is blind (no anchoring in that code path).

Implication for data generation: for synthetic rows the ground-truth answer
is known **by construction**, so the unanchored solver can be used as a
genuinely independent verifier: a row is accepted only when the blind solve
finds the same answer the generator embedded.

## 3. Existing corpus rows for target categories

All rows below are in `corpus.jsonl` with `included: true` (verified harvested traces are the supervision source).

| category | corpus rows | exact prompt dups | normalized-prompt dups | conflicting prompt→answer pairs |
|---|---|---|---|---|
| bit_manipulation | 1602 | 0 | 0 | 0 |
| cryptarithm_deduce | 659 | 0 | 0 | 0 |
| cryptarithm_guess | 164 | 0 | 0 | 0 |

Note: of these corpus rows only the `rule_found` subset (1443 / 515 / 120)
has verified completions; the rest carry older traces.

Token-length distributions (tokenizer.json tokens, from `corpus.jsonl`):

| category | prompt (masked) min/med/max | completion (unmasked) min/med/max | answer chars min/med/max |
|---|---|---|---|
| bit_manipulation | 240 / 278 / 297 | 5893 / 6721 / 7702 | 8 / 8 / 8 |
| cryptarithm_deduce | 88 / 101 / 116 | 489 / 623 / 757 | 1 / 3 / 4 |
| cryptarithm_guess | 87 / 100 / 114 | 490 / 621 / 753 | 1 / 3 / 4 |

## 4. Structural distributions (official problems)

### cryptarithm_deduce (659) / cryptarithm_guess (164)

Prompt template is a single fixed family (verified by exact reconstruction on
823/823 problems): header + `IN = OUT` example lines + query line.
Digit symbols come from the punctuation alphabet `!"#$%&'()*+/:<>?@[\]^`{|}`;
operator symbols additionally include `-`; a leading `-` in an output is a
literal sign.

| feature | deduce | guess |
|---|---|---|
| examples per problem 3 / 4 / 5 | 180 / 241 / 238 | 56 / 60 / 48 |
| distinct operator symbols in examples 1 / 2 / 3 | 13 / 272 / 374 | 30 / 134 / 0 |
| query operator seen in examples | 659 (100%) | 0 (0%) — defining feature |
| query operand symbols all seen | 511 | 123 |
| answer length 1 / 2 / 3 / 4 | 51 / 222 / 164 / 222 | 14 / 46 / 51 / 53 |
| negative answers | 52 (7.9%) | 16 (9.8%) |
| ≥1 negative example output | 173 | 37 |
| ≥1 four-digit example output | 545 | 103 |

Operator families in **solved traces** (multiple ops per problem possible);
this reflects both true benchmark distribution and solver reach:

- deduce (572 traces): mul 307, add 261, sub 250, concat_nopad 118, add+1 72, rsub 70, add-1 66, mul+1 65, mul-1 57, maxmod 50, abs_sub 45, concat 27, neg_abs 27, tag_absdiff 14, rconcat 7, rconcat_nopad 4, lcm 1, **gcd 0, amodb 0, bmoda 0**
- guess (142 traces): add 66, sub 65, mul 64, concat_nopad 33, rsub 24, mul-1 23, add+1 23, add-1 16, mul+1 15, abs_sub 13, lcm 10, tag_absdiff 10, maxmod 7, concat 6, neg_abs 5, rconcat 3, bmoda 3, rconcat_nopad 2, **gcd 0, amodb 0**
- preprocess branches in traces: deduce — none 337, revswap 231, rev 2, **swap 0**; guess — none 95, revswap 44, **rev 0, swap 0**

### bit_manipulation (1602)

Single fixed prompt family (1602/1602 exact reconstruction). 7–10 examples
per problem (392/407/408/395), always 8-bit binary inputs/outputs, answer is
always an 8-char binary string.

Per-bit rule families in the 1493 harvested traces with a `Selected` section
(109 older/composite-style traces excluded):

- I (identity/permutation) 4624, C (constants) 1537, AND 1198, XOR 1033, OR-NOT 961, XOR-NOT 933, OR 599, NOT 446, AND-NOT 328, `default` fallback rules 285, **CH 0, MAJ 0**

Top per-problem family combos: (I,XOR) 322, (C,I) 209, (AND,C) 152, (I,OR) 124, (OR-NOT,XOR-NOT) 119, (NOT,OR-NOT,XOR-NOT) 92, (I,) 90.

## 5. Identified coverage gaps

### Underrepresented / absent structures

cryptarithm (both kinds):
1. **gcd, amodb, bmoda** operators: zero or near-zero solved coverage.
2. **lcm** in deduce (1 trace), **rconcat / rconcat_nopad** (≤7).
3. **swap** preprocess branch: zero solved traces in either category; **rev** nearly zero (2). The solver supports both.
4. Single-operator-symbol problems (deduce 13, guess 30) and 3-distinct-op deduce problems with rare ops.
5. Negative answers (~8–10%) and negative example outputs are thin.
6. guess problems with 5 examples and unseen query operands (the hardest cell: 41 problems total).
7. Length-1 answers (zero-result borrow/mod patterns) are the rarest answer shape.

bit_manipulation:
1. **CH and MAJ ternary rules: completely absent** from solved supervision despite being named in the prompt and supported by the reasoner.
2. **AND-NOT** (328) and **NOT** (446) light relative to I/C.
3. Composite/rotation-style global transforms (SHL/SHR/ROL + mask combos) have only legacy-style coverage (109 traces, older format).
4. Boundary inputs (00000000 / 11111111 / single-bit values) appear only incidentally in example sets.

### Overrepresented structures

- bit: identity/permutation (I) columns dominate (~40% of all selected per-bit rules); (I,XOR)-style problems are the modal family.
- cryptarithm: add/sub/mul account for ~60% of operator slots; branch `none` dominates.

## 6. Generation plan implied by the gaps

- Cryptarithm: stratified operator sampling that up-weights gcd/amodb/bmoda/lcm/rconcat*/neg_abs/tag_absdiff/maxmod while keeping the add/sub/mul core present; all four preprocess branches with swap/rev forced into a meaningful minority; controlled mix of example counts (3–5), operator-symbol counts (1–3), negative outputs, 4-digit outputs, answer lengths 1–4, seen/unseen query operands; guess rows constructed so the blind consensus equals the embedded ground truth (otherwise rejected as ambiguous).
- Bit: stratified per-bit rule sampling that guarantees CH/MAJ, AND-NOT, NOT representation; permutation/rotation-flavoured I-rules; constant columns; boundary values injected among the 7–10 examples; query inputs forced away from example inputs; every row re-verified by (a) an independent exhaustive per-bit consistency checker proving the query output is uniquely determined by the examples within the supported rule space, and (b) the production reasoner reproducing the embedded answer blind.

All generated rows preserve the exact official prompt templates so they are
distribution-compatible with the benchmark prompts.

### Additional finding: `}` answers are unscoreable in boxed format

The official answer extraction (`reasoning.extract_answer`, regex
`\\boxed\{([^}]*)(?:\}|$)` with last-non-empty selection) cannot represent
answers containing the digit symbol `}`. 91/823 official cryptarithm answers
contain `}`; 0/635 harvested cryptarithm traces do — the existing
`rule_found` gate silently drops them. The new pool rejects such rows
explicitly (`boxed_extraction_mismatch`) so no training row teaches an
answer format the metric cannot parse.
