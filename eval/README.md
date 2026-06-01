# Nemotron local evaluation harness: v1

This first layer is CPU-only. It validates that we can:

1. export a deterministic, stratified prompt set from the public repository;
2. score model-output JSONL files;
3. print accuracy by exact category and merged family;
4. track answer-parsing failures separately from reasoning failures.

## Important limitation

`eval/data/public_diagnostic.jsonl` is deliberately named a **public diagnostic** set.
It is not a true held-out benchmark. Public adapters may have trained on reasoning
traces derived from the public repository problems.

Use it to validate plumbing and to inspect behavior. Do not treat its score as an
unbiased estimate of hidden Kaggle accuracy.

The next layer will add a genuinely held-out synthetic benchmark.

## Install into your cloned repository

From `~/Developer/nemotron`:

```bash
unzip ~/Downloads/nemotron_eval_harness_v1.zip
```

The archive creates an `eval/` directory.

## CPU-only smoke test

```bash
cd ~/Developer/nemotron

python3 eval/export_public_diagnostic.py --per-category 50 --seed 20260601

python3 eval/make_smoke_predictions.py \
  --benchmark eval/data/public_diagnostic.jsonl \
  --output eval/results/oracle_predictions.jsonl \
  --mode oracle

python3 eval/score_outputs.py \
  --benchmark eval/data/public_diagnostic.jsonl \
  --predictions eval/results/oracle_predictions.jsonl \
  --name oracle_smoke
```

Expected result: 100% overall accuracy and 100% parsed rate.

Then test that failures are visible:

```bash
python3 eval/make_smoke_predictions.py \
  --benchmark eval/data/public_diagnostic.jsonl \
  --output eval/results/one_wrong_predictions.jsonl \
  --mode one_wrong

python3 eval/score_outputs.py \
  --benchmark eval/data/public_diagnostic.jsonl \
  --predictions eval/results/one_wrong_predictions.jsonl \
  --name one_wrong_smoke
```

Expected result: exactly one incorrect answer.

## Prediction JSONL schema

When we later run the base model or a LoRA adapter, write one JSON object per line:

```json
{"id": "problem-id", "output": "model response ending in \\boxed{answer}"}
```

Accepted output keys: `output`, `raw_text`, `text`, `response`, or `generated_text`.

## Kaggle LoRA inference

`kaggle_inference.py` runs the GPU inference layer. It:

1. safely extracts a LoRA `submission.zip`;
2. verifies that the archive contains one PEFT adapter and that its rank fits the
   configured vLLM limit;
3. loads the attached NVIDIA base model with vLLM;
4. applies the LoRA adapter with `LoRARequest`;
5. evaluates the public diagnostic prompts; and
6. writes `predictions.jsonl` for `score_outputs.py`.

The script defaults to the base-model location used by the competition metric:

```text
/kaggle/input/models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default/1
```

Attach the base model, your adapter archive, and this repository or an uploaded
copy of `eval/data/public_diagnostic.jsonl` as Kaggle notebook inputs. Then run:

```bash
python3 eval/kaggle_inference.py \
  --submission /kaggle/input/YOUR-ADAPTER/submission.zip \
  --benchmark eval/data/public_diagnostic.jsonl \
  --output /kaggle/working/predictions.jsonl
```

If the competition Kaggle image needs the packaged metric runtime copied into
`/tmp`, add `--prepare-metric-runtime`. This mirrors the setup in
`notebook_tinker.py`. Omit it when `vllm` is already importable.

Before loading the 30B model, validate archive and benchmark wiring cheaply:

```bash
python3 eval/kaggle_inference.py \
  --submission /kaggle/input/YOUR-ADAPTER/submission.zip \
  --benchmark eval/data/public_diagnostic.jsonl \
  --validate-only
```

For a short GPU plumbing check, use `--limit 2`. To run one exact category, use
`--category bit_manipulation`. The option can be repeated.

Score the exported responses with:

```bash
python3 eval/score_outputs.py \
  --benchmark eval/data/public_diagnostic.jsonl \
  --predictions /kaggle/working/predictions.jsonl \
  --name adapter_public_diagnostic
```
