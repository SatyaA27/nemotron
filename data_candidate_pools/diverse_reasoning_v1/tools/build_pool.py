"""Build the diverse_reasoning_v1 verified candidate pool.

Pipeline per candidate:
  generate -> dedup (problem identity, normalized prompt) -> existing-corpus
  overlap check -> independent blind verification -> accept/reject.

Independent verifiers (separate from the generators):
- cryptarithm_*: ``reasoners.cryptarithm_v2.solve_v2`` run BLIND
  (``expected_answer=None``); accepted only when the blind solve returns
  status == "solved" and exactly the generator's embedded answer. For
  cryptarithm_deduce a consensus-derived answer is rejected as ambiguous;
  for cryptarithm_guess consensus is the category's intrinsic mechanism and
  is accepted (documented in the README).
- bit_manipulation: (a) exhaustive per-bit rule-space consistency checker
  proving the query output is uniquely determined by the examples, and
  (b) the production reasoner ``reasoning_bit_manipulation`` blindly
  reproducing the embedded answer.

Usage:
  uv run --frozen python data_candidate_pools/diverse_reasoning_v1/tools/build_pool.py \
      [--quota-guess 1200 --quota-deduce 1200 --quota-bit 600 --seed 20260611]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from pool_common import (  # noqa: E402
    POOL_DIR,
    REPO_ROOT,
    git_head_commit,
    load_existing_corpus_keys,
    make_problem_id,
    normalize_answer,
    problem_identity,
    prompt_hash,
    write_jsonl,
)

import generate_bit  # noqa: E402
import generate_cryptarithm  # noqa: E402

GENERATOR_VERSION = "diverse_reasoning_v1/tools rev1"


# ---------------------------------------------------------------------------
# Verification workers (run in subprocesses)
# ---------------------------------------------------------------------------


def _verify_cryptarithm(payload: dict) -> dict:
    from reasoners.cryptarithm_v2 import render_trace, solve_v2
    from reasoners.store_types import Problem

    problem = Problem.from_payload(payload["problem"])
    t0 = time.perf_counter()
    result = solve_v2(problem, expected_answer=None, timeout_s=6.0)
    elapsed = time.perf_counter() - t0
    out = {
        "index": payload["index"],
        "status": result.status,
        "blind_answer": result.final_answer,
        "solve_seconds": round(elapsed, 3),
        "consensus_used": "answer_consensus" in result.rejection_summary,
        "completion": None,
    }
    if result.status != "solved":
        return out
    if result.final_answer != payload["expected"]:
        out["status"] = "blind_answer_mismatch"
        return out
    if payload["category"] == "cryptarithm_deduce" and out["consensus_used"]:
        out["status"] = "consensus_not_unique"
        return out
    # verified: blind answer equals the construction ground truth
    result.verification_status = "passed"
    completion = render_trace(result)
    # The official metric extracts the LAST non-empty \boxed{[^}]*} group, so
    # answers containing '}' cannot be represented in boxed format (the
    # existing harvest pipeline drops these the same way via its rule_found
    # gate). Reject anything the official extractor would mis-read.
    from reasoners.cryptarithm_v2 import official_verify
    from reasoning import extract_answer

    if not official_verify(payload["expected"], extract_answer(completion)):
        out["status"] = "boxed_extraction_mismatch"
        return out
    out["completion"] = completion
    return out


def _verify_bit(payload: dict) -> dict:
    from reasoners.bit_manipulation import reasoning_bit_manipulation
    from reasoners.store_types import Problem

    sys.path.insert(0, str(TOOLS))
    from generate_bit import independent_verify
    from reasoning import extract_answer

    examples = [tuple(e) for e in payload["examples"]]
    check = independent_verify(examples, payload["question"], payload["expected"])
    out = {
        "index": payload["index"],
        "status": check,
        "blind_answer": None,
        "completion": None,
        "consensus_used": False,
    }
    if check != "ok":
        return out
    problem = Problem.from_payload(payload["problem"])
    t0 = time.perf_counter()
    try:
        text = reasoning_bit_manipulation(problem)
    except Exception:
        text = None
    out["solve_seconds"] = round(time.perf_counter() - t0, 3)
    if text is None:
        out["status"] = "reasoner_no_trace"
        return out
    blind = extract_answer(text)
    out["blind_answer"] = blind
    if blind != payload["expected"]:
        out["status"] = "reasoner_answer_mismatch"
        return out
    out["status"] = "ok"
    out["completion"] = text
    return out


def _worker(payload: dict) -> dict:
    if payload["category"] == "bit_manipulation":
        return _verify_bit(payload)
    return _verify_cryptarithm(payload)


def _worker_init() -> None:
    import os

    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(TOOLS))


# ---------------------------------------------------------------------------
# Candidate -> row plumbing
# ---------------------------------------------------------------------------


def _candidate_row(cand, category: str, source_commit: str) -> dict:
    prompt = cand.prompt()
    examples = [list(e) for e in cand.examples]
    row = {
        "problem_id": make_problem_id(category, prompt),
        "category": category,
        "prompt": prompt,
        "examples": examples,
        "question": cand.question,
        "answer": cand.answer,
        "normalized_answer": normalize_answer(cand.answer),
        "difficulty": cand.difficulty,
        "template_family": cand.template_family,
        "operator_family": cand.operator_family(),
        "source_generator": GENERATOR_VERSION,
        "source_commit": source_commit,
        "features": cand.features,
        "identity": problem_identity(category, cand.examples, cand.question),
        "prompt_hash": prompt_hash(prompt),
    }
    if category.startswith("cryptarithm"):
        row["provenance"] = {
            "branch": cand.branch,
            "digit_mapping": {str(d): s for d, s in cand.mapping.items()},
            "operator_assignment": cand.ops,
        }
    else:
        row["provenance"] = {"rule_vector": [list(r) for r in cand.rules]}
    return row


def _to_problem_payload(row: dict) -> dict:
    return {
        "id": row["problem_id"],
        "category": row["category"],
        "prompt": row["prompt"],
        "answer": row["answer"],
        "examples": [{"input_value": i, "output_value": o} for i, o in row["examples"]],
        "question": row["question"],
    }


def _quartiles(values: list[int]) -> dict:
    if not values:
        return {}
    vs = sorted(values)

    def pick(p: float) -> int:
        return vs[min(len(vs) - 1, int(len(vs) * p))]

    return {
        "min": vs[0],
        "p25": pick(0.25),
        "median": pick(0.5),
        "p75": pick(0.75),
        "max": vs[-1],
        "mean": round(sum(vs) / len(vs), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota-guess", type=int, default=1200)
    ap.add_argument("--quota-deduce", type=int, default=1200)
    ap.add_argument("--quota-bit", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20260611)
    ap.add_argument("--max-attempt-factor", type=float, default=6.0)
    ap.add_argument("--processes", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=400)
    args = ap.parse_args()

    source_commit = git_head_commit()
    print(f"source commit: {source_commit}")
    print("loading existing-corpus keys ...")
    corpus_keys = load_existing_corpus_keys()

    quotas = {
        "cryptarithm_guess": args.quota_guess,
        "cryptarithm_deduce": args.quota_deduce,
        "bit_manipulation": args.quota_bit,
    }

    candidates: list[dict] = []
    accepted: list[dict] = []
    rejected: list[dict] = []
    stats: dict[str, Counter] = {c: Counter() for c in quotas}
    seen_identity: set[str] = set()
    seen_prompt: dict[str, str] = {}

    pool = Pool(args.processes, initializer=_worker_init)
    try:
        for category, quota in quotas.items():
            rng = random.Random(args.seed + hash(category) % 100000)
            max_attempts = int(quota * args.max_attempt_factor)
            attempts = 0
            n_accepted = 0
            while n_accepted < quota and attempts < max_attempts:
                batch: list[dict] = []
                while (
                    len(batch) < args.batch_size
                    and attempts < max_attempts
                    and (n_accepted + len(batch) < quota * 1.15 or len(batch) < 20)
                ):
                    attempts += 1
                    try:
                        if category == "bit_manipulation":
                            cand = generate_bit.generate(rng)
                        else:
                            cand = generate_cryptarithm.generate(rng, category)
                    except Exception:
                        stats[category]["generator_error"] += 1
                        continue
                    row = _candidate_row(cand, category, source_commit)
                    stats[category]["generated"] += 1
                    candidates.append(
                        {k: v for k, v in row.items() if k not in ("provenance",)}
                        | {"provenance": row["provenance"]}
                    )
                    # cheap rejections before verification
                    if row["identity"] in seen_identity:
                        row["rejection_reason"] = "duplicate_problem_id"
                        rejected.append(row)
                        stats[category]["duplicate_problem_id"] += 1
                        continue
                    if row["prompt_hash"] in seen_prompt:
                        prev_ans = seen_prompt[row["prompt_hash"]]
                        reason = (
                            "conflicting_answer"
                            if prev_ans != row["normalized_answer"]
                            else "duplicate_normalized_prompt"
                        )
                        row["rejection_reason"] = reason
                        rejected.append(row)
                        stats[category][reason] += 1
                        continue
                    if (
                        row["prompt_hash"] in corpus_keys["prompt_hashes"]
                        or row["identity"] in corpus_keys["identities"]
                    ):
                        row["rejection_reason"] = "existing_corpus_overlap"
                        row["existing_corpus_overlap"] = True
                        rejected.append(row)
                        stats[category]["existing_corpus_overlap"] += 1
                        continue
                    seen_identity.add(row["identity"])
                    seen_prompt[row["prompt_hash"]] = row["normalized_answer"]
                    batch.append(row)
                if not batch:
                    continue
                payloads = [
                    {
                        "index": i,
                        "category": category,
                        "expected": row["answer"],
                        "problem": _to_problem_payload(row),
                        "examples": row["examples"],
                        "question": row["question"],
                    }
                    for i, row in enumerate(batch)
                ]
                results = pool.map(_worker, payloads)
                for row, res in zip(batch, results):
                    status = res["status"]
                    row["blind_solver_status"] = status
                    if status == "ok" or (status == "solved" and res["completion"]):
                        if n_accepted >= quota:
                            # quota filled within the batch; surplus verified rows
                            # are still recorded as candidates but not accepted
                            row["rejection_reason"] = "quota_filled_surplus"
                            rejected.append(row)
                            stats[category]["quota_filled_surplus"] += 1
                            continue
                        row["completion"] = res["completion"]
                        row["verification_status"] = "passed_independent"
                        row["verifier_name"] = (
                            "bitspace_exhaustive+reasoning_bit_manipulation_blind"
                            if category == "bit_manipulation"
                            else "cryptarithm_v2.solve_v2_blind"
                        )
                        row["existing_corpus_overlap"] = False
                        accepted.append(row)
                        n_accepted += 1
                        stats[category]["accepted"] += 1
                        if res.get("consensus_used"):
                            stats[category]["accepted_via_consensus"] += 1
                    else:
                        reason = {
                            "ambiguous": "ambiguous",
                            "consensus_not_unique": "ambiguous",
                            "conflict": "verification_failure",
                            "blind_answer_mismatch": "verification_failure",
                            "boxed_extraction_mismatch": "verification_failure",
                            "reasoner_answer_mismatch": "verification_failure",
                            "reasoner_no_trace": "unsolved",
                            "unsolved": "unsolved",
                            "timeout": "unsolved",
                            "parse_error": "malformed",
                        }.get(status, "verification_failure")
                        row["rejection_reason"] = reason
                        rejected.append(row)
                        stats[category][reason] += 1
                        stats[category][f"verifier_status:{status}"] += 1
                print(f"[{category}] attempts={attempts} accepted={n_accepted}/{quota}")
            stats[category]["attempts"] = attempts
    finally:
        pool.close()
        pool.join()

    # token statistics with the local tokenizer
    print("tokenizing accepted rows ...")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(REPO_ROOT / "tokenizer.json"))
    for row in accepted:
        row["prompt_tokens"] = len(tok.encode(row["prompt"]).ids)
        row["completion_tokens"] = len(tok.encode(row["completion"]).ids)

    # ------------------------------------------------------------------
    # manifest
    # ------------------------------------------------------------------
    manifest: dict = {
        "pool": "diverse_reasoning_v1",
        "source_commit": source_commit,
        "generator": GENERATOR_VERSION,
        "seed": args.seed,
        "verifiers": {
            "cryptarithm_guess": "cryptarithm_v2.solve_v2 blind (expected_answer=None); consensus accepted (intrinsic to category)",
            "cryptarithm_deduce": "cryptarithm_v2.solve_v2 blind; consensus-derived answers rejected as ambiguous",
            "bit_manipulation": "exhaustive per-bit rule-space uniqueness check + reasoning_bit_manipulation blind",
        },
        "categories": {},
        "existing_corpus_overlap": {},
    }
    for category in quotas:
        cat_acc = [r for r in accepted if r["category"] == category]
        s = stats[category]
        verified_total = s["accepted"] + sum(
            s[k]
            for k in (
                "ambiguous",
                "unsolved",
                "malformed",
                "verification_failure",
            )
        )
        manifest["categories"][category] = {
            "generated_candidates": s["generated"],
            "generator_errors": s["generator_error"],
            "accepted_verified_rows": s["accepted"],
            "accepted_via_consensus": s["accepted_via_consensus"],
            "rejected_ambiguous": s["ambiguous"],
            "rejected_unsolved": s["unsolved"],
            "rejected_malformed": s["malformed"],
            "rejected_verification_failure": s["verification_failure"],
            "duplicates_removed": s["duplicate_problem_id"]
            + s["duplicate_normalized_prompt"],
            "conflicts_removed": s["conflicting_answer"],
            "existing_corpus_overlap_removed": s["existing_corpus_overlap"],
            "quota_filled_surplus": s["quota_filled_surplus"],
            "verification_acceptance_rate": round(s["accepted"] / verified_total, 4)
            if verified_total
            else None,
            "unique_template_families": len({r["template_family"] for r in cat_acc}),
            "template_family_breakdown": dict(
                Counter(r["template_family"] for r in cat_acc).most_common()
            ),
            "operator_family_breakdown": dict(
                Counter(r["operator_family"] for r in cat_acc).most_common(40)
            ),
            "difficulty_breakdown": dict(Counter(r["difficulty"] for r in cat_acc)),
            "prompt_length_chars": _quartiles([len(r["prompt"]) for r in cat_acc]),
            "prompt_length_tokens": _quartiles([r["prompt_tokens"] for r in cat_acc]),
            "completion_length_tokens": _quartiles(
                [r["completion_tokens"] for r in cat_acc]
            ),
            "answer_length_breakdown": dict(
                Counter(len(r["answer"].lstrip("-")) for r in cat_acc)
            ),
            "verifier_status_detail": {
                k.split(":", 1)[1]: v
                for k, v in s.items()
                if k.startswith("verifier_status:")
            },
        }

    # overlap audit of the ACCEPTED pool against the existing corpus
    acc_prompt_hashes = {r["prompt_hash"] for r in accepted}
    acc_identities = {r["identity"] for r in accepted}
    acc_exact_prompts = {r["prompt"] for r in accepted}
    existing_prompts = set()
    for line in open(REPO_ROOT / "problems.jsonl"):
        d = json.loads(line)
        p = json.loads(open(REPO_ROOT / "problems" / f"{d['id']}.jsonl").readline())
        existing_prompts.add(p["prompt"])
    existing_families = {"official_benchmark_template"}
    manifest["existing_corpus_overlap"] = {
        "exact_prompt_overlap": len(acc_exact_prompts & existing_prompts),
        "normalized_prompt_overlap": len(
            acc_prompt_hashes & corpus_keys["prompt_hashes"]
        ),
        "problem_identity_overlap": len(acc_identities & corpus_keys["identities"]),
        "template_family_overlap_note": (
            "all rows intentionally reuse the two official prompt templates "
            "(cryptarithm equation list / bit examples list) for benchmark "
            "distribution compatibility; problem CONTENT overlap is zero as "
            "reported above"
        ),
        "existing_template_families": sorted(existing_families),
    }

    out_dir = POOL_DIR
    write_jsonl(out_dir / "candidates.jsonl", candidates)
    write_jsonl(out_dir / "accepted_verified.jsonl", accepted)
    write_jsonl(out_dir / "rejected.jsonl", rejected)
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("\nwrote", out_dir)
    for category in quotas:
        m = manifest["categories"][category]
        print(
            f"  {category}: accepted={m['accepted_verified_rows']} "
            f"rate={m['verification_acceptance_rate']}"
        )


if __name__ == "__main__":
    main()
