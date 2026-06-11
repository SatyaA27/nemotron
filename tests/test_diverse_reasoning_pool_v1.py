"""Data-only tests for the diverse_reasoning_v1 pool and the safe-mix builder.

No trainer / RL / Kaggle packaging code is imported or touched.
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "data_candidate_pools" / "diverse_reasoning_v1" / "tools"
POOL = ROOT / "data_candidate_pools" / "diverse_reasoning_v1"

sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


safe_mix = _load_module(
    "build_verified_safe_mix", ROOT / "scripts" / "build_verified_safe_mix.py"
)
generate_bit = _load_module("generate_bit_t", TOOLS / "generate_bit.py")
generate_cryptarithm = _load_module(
    "generate_cryptarithm_t", TOOLS / "generate_cryptarithm.py"
)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _mk_rows(category: str, n: int, *, prompt_tokens=100, completion_tokens=600):
    rows = []
    for i in range(n):
        rows.append(
            {
                "problem_id": f"{category}_{i:05d}",
                "category": category,
                "prompt": f"prompt {category} {i}",
                "completion": f"completion {category} {i}",
                "answer": f"a{i}",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
        )
    return rows


@pytest.fixture
def fixture_pools():
    target = {
        "bit_manipulation": _mk_rows(
            "bit_manipulation", 250, prompt_tokens=280, completion_tokens=6700
        ),
        "cryptarithm_guess": _mk_rows("cryptarithm_guess", 400),
        "cryptarithm_deduce": _mk_rows("cryptarithm_deduce", 400),
    }
    replay = (
        _mk_rows("cipher", 400, completion_tokens=2400)
        + _mk_rows("gravity", 300, completion_tokens=1500)
        + _mk_rows("numeral", 200, completion_tokens=800)
        + _mk_rows("unit_conversion", 150, completion_tokens=900)
        + _mk_rows("equation_numeric_deduce", 80)
    )
    return target, replay


# ---------------------------------------------------------------------------
# independent verification + ambiguity / conflict rejection (bit)
# ---------------------------------------------------------------------------


class TestIndependentVerificationBit:
    @staticmethod
    def _fixture():
        cand = generate_bit.generate(random.Random(3))
        return cand.examples, cand.question, cand.answer

    def test_correct_rule_verifies_ok(self):
        examples, q, ans = self._fixture()
        assert generate_bit.independent_verify(examples, q, ans) == "ok"

    def test_wrong_answer_conflicts(self):
        examples, q, ans = self._fixture()
        wrong = ("1" if ans[0] == "0" else "0") + ans[1:]
        assert generate_bit.independent_verify(examples, q, wrong) == "conflict"

    def test_ambiguous_examples_rejected(self):
        # one example cannot pin down a rule; many rules disagree on the query
        examples = [("00000000", "00000000")]
        assert (
            generate_bit.independent_verify(examples, "10000000", "00000001")
            == "ambiguous"
        )

    def test_generated_candidates_verify(self):
        rng = random.Random(7)
        for _ in range(5):
            cand = generate_bit.generate(rng)
            assert (
                generate_bit.independent_verify(
                    cand.examples, cand.question, cand.answer
                )
                == "ok"
            )


class TestIndependentVerificationCryptarithm:
    def test_generated_deduce_is_internally_consistent(self):
        rng = random.Random(11)
        cand = generate_cryptarithm.generate(rng, "cryptarithm_deduce")
        # independent re-evaluation from provenance
        inv = {s: d for d, s in cand.mapping.items()}
        for inp, out in cand.examples + [(cand.question, cand.answer)]:
            left, op_sym, right = inp[:2], inp[2], inp[3:]
            if cand.branch in ("rev", "revswap"):
                left, right = left[::-1], right[::-1]
            a = inv[left[0]] * 10 + inv[left[1]]
            b = inv[right[0]] * 10 + inv[right[1]]
            op = cand.ops[op_sym]
            c = inv.get(op_sym)
            raw = generate_cryptarithm.op_eval(op, a, b, c)
            expect = generate_cryptarithm.apply_branch_to_result(raw, cand.branch)
            sign = "-" if expect.startswith("-") else ""
            body = expect[1:] if sign else expect
            assert out == sign + "".join(cand.mapping[int(ch)] for ch in body)

    def test_guess_consensus_prefilter_matches_answer(self):
        rng = random.Random(13)
        cand = generate_cryptarithm.generate(rng, "cryptarithm_guess")
        sim = generate_cryptarithm.simulate_blind_query_answers(cand)
        assert generate_cryptarithm.consensus_answer(sim) == cand.answer


# ---------------------------------------------------------------------------
# pool-file invariants (run only when the pool has been built)
# ---------------------------------------------------------------------------

ACCEPTED = POOL / "accepted_verified.jsonl"


@pytest.mark.skipif(not ACCEPTED.exists(), reason="pool not built yet")
class TestPoolFiles:
    @pytest.fixture(scope="class")
    def accepted(self):
        return [json.loads(line) for line in open(ACCEPTED)]

    def test_no_duplicate_identities_or_prompts(self, accepted):
        ids = [r["problem_id"] for r in accepted]
        identities = [r["identity"] for r in accepted]
        prompts = [r["prompt_hash"] for r in accepted]
        assert len(ids) == len(set(ids))
        assert len(identities) == len(set(identities))
        assert len(prompts) == len(set(prompts))

    def test_no_conflicting_prompt_answer_pairs(self, accepted):
        by_prompt = {}
        for r in accepted:
            by_prompt.setdefault(r["prompt_hash"], set()).add(r["normalized_answer"])
        assert all(len(v) == 1 for v in by_prompt.values())

    def test_metadata_complete(self, accepted):
        required = (
            "problem_id",
            "category",
            "prompt",
            "completion",
            "normalized_answer",
            "difficulty",
            "template_family",
            "operator_family",
            "source_generator",
            "source_commit",
            "verification_status",
            "verifier_name",
            "existing_corpus_overlap",
        )
        for r in accepted:
            for field in required:
                assert field in r, field
            assert r["verification_status"] == "passed_independent"
            assert r["existing_corpus_overlap"] is False

    def test_no_overlap_with_existing_corpus(self, accepted):
        from pool_common import load_existing_corpus_keys

        keys = load_existing_corpus_keys()
        assert not ({r["prompt_hash"] for r in accepted} & keys["prompt_hashes"])
        assert not ({r["identity"] for r in accepted} & keys["identities"])

    def test_completion_boxed_answer_matches(self, accepted):
        # exactly the official metric's extraction (reasoning.extract_answer)
        import re

        for r in accepted:
            matches = re.findall(r"\\boxed\{([^}]*)(?:\}|$)", r["completion"])
            assert matches
            non_empty = [m.strip() for m in matches if m.strip()]
            extracted = non_empty[-1] if non_empty else matches[-1].strip()
            assert extracted.lower() == r["answer"].strip().lower()

    def test_spot_reverify_bit_rows(self, accepted):
        rows = [r for r in accepted if r["category"] == "bit_manipulation"][:10]
        for r in rows:
            examples = [tuple(e) for e in r["examples"]]
            assert (
                generate_bit.independent_verify(examples, r["question"], r["answer"])
                == "ok"
            )


# ---------------------------------------------------------------------------
# safe-mix builder
# ---------------------------------------------------------------------------

FRACTIONS = {
    "bit_manipulation": 0.10,
    "cryptarithm_guess": 0.20,
    "cryptarithm_deduce": 0.20,
    "replay_other": 0.50,
}


class TestFractionsAndRounding:
    def test_fraction_validation_rejects_bad_sum(self):
        with pytest.raises(safe_mix.MixError):
            safe_mix.validate_fractions({"a": 0.5, "b": 0.6})

    def test_fraction_validation_rejects_out_of_range(self):
        with pytest.raises(safe_mix.MixError):
            safe_mix.validate_fractions({"a": -0.1, "b": 1.1})

    def test_largest_remainder_sums_exactly(self):
        for total in (1, 7, 100, 1600, 1601, 333):
            counts = safe_mix.largest_remainder(total, FRACTIONS)
            assert sum(counts.values()) == total

    def test_expected_1600_counts(self):
        counts = safe_mix.largest_remainder(1600, FRACTIONS)
        assert counts == {
            "bit_manipulation": 160,
            "cryptarithm_guess": 320,
            "cryptarithm_deduce": 320,
            "replay_other": 800,
        }


class TestSafeMixSelection:
    def test_1600_row_mix_counts(self, fixture_pools):
        target, replay = fixture_pools
        selected, manifest = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 1)
        counts = Counter(r["mix_bucket"] for r in selected)
        assert counts["bit_manipulation"] == 160
        assert counts["cryptarithm_guess"] == 320
        assert counts["cryptarithm_deduce"] == 320
        assert counts["replay_other"] == 800
        assert len(selected) == 1600
        assert manifest["selected_row_counts"]["replay_other"] == 800

    def test_no_silent_duplication(self, fixture_pools):
        target, replay = fixture_pools
        selected, _ = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 1)
        ids = [r["problem_id"] for r in selected]
        assert len(ids) == len(set(ids))

    def test_deterministic_same_seed(self, fixture_pools):
        target, replay = fixture_pools
        a, _ = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 42)
        b, _ = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 42)
        assert [r["problem_id"] for r in a] == [r["problem_id"] for r in b]

    def test_different_seed_varies_but_valid(self, fixture_pools):
        target, replay = fixture_pools
        a, _ = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 42)
        b, _ = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 43)
        assert [r["problem_id"] for r in a] != [r["problem_id"] for r in b]
        counts = Counter(r["mix_bucket"] for r in b)
        assert counts["bit_manipulation"] == 160
        assert counts["replay_other"] == 800

    def test_replay_excludes_target_categories(self, fixture_pools):
        target, replay = fixture_pools
        poisoned = replay + _mk_rows("cryptarithm_guess", 50)
        # loader-level exclusion is tested separately; build_mix-level check:
        selected, _ = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 7)
        replay_cats = {
            r["category"] for r in selected if r["mix_bucket"] == "replay_other"
        }
        assert not replay_cats & set(safe_mix.TARGET_CATEGORIES)
        # loader drops target-category rows from a replay jsonl
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for row in poisoned:
                f.write(json.dumps(row) + "\n")
        loaded = safe_mix.load_replay_pool(Path(f.name))
        assert not {r["category"] for r in loaded} & set(safe_mix.TARGET_CATEGORIES)

    def test_insufficient_rows_fail_with_report(self, fixture_pools):
        target, replay = fixture_pools
        target["bit_manipulation"] = target["bit_manipulation"][:10]
        with pytest.raises(safe_mix.MixError) as exc:
            safe_mix.build_mix(target, replay, 1600, FRACTIONS, 1)
        msg = str(exc.value)
        assert "bit_manipulation" in msg
        assert '"requested_rows": 160' in msg
        assert '"available_unique_verified_rows": 10' in msg
        assert '"shortfall": 150' in msg

    def test_duplicate_and_conflict_rejection(self):
        rows = _mk_rows("cipher", 5)
        dup = dict(rows[0])  # exact duplicate prompt, same answer
        conflict = dict(rows[1])
        conflict["answer"] = "DIFFERENT"
        unique, dups, conflicts = safe_mix.dedup_rows(rows + [dup, conflict])
        assert dups == 2
        assert conflicts == 1
        assert len(unique) == 4  # conflicting prompt dropped entirely

    def test_replay_allocation_proportional_and_complete(self):
        alloc = safe_mix.allocate_replay(
            800, {"cipher": 400, "gravity": 300, "numeral": 200, "unit_conversion": 150}
        )
        assert sum(alloc.values()) == 800
        assert all(
            alloc[c] <= n
            for c, n in {
                "cipher": 400,
                "gravity": 300,
                "numeral": 200,
                "unit_conversion": 150,
            }.items()
        )
        assert set(alloc) == {"cipher", "gravity", "numeral", "unit_conversion"}
        assert alloc["cipher"] > alloc["unit_conversion"]


class TestDistributionReporting:
    def test_row_token_and_supervised_reporting(self, fixture_pools):
        target, replay = fixture_pools
        selected, manifest = safe_mix.build_mix(target, replay, 1600, FRACTIONS, 5)
        # row-level
        assert manifest["requested_row_fractions"] == FRACTIONS
        assert sum(manifest["selected_row_counts"].values()) == 1600
        assert abs(sum(manifest["realized_row_fractions"].values()) - 1.0) < 1e-6
        # token-level
        expected_tokens = {
            b: sum(
                r["prompt_tokens"] + r["completion_tokens"]
                for r in selected
                if r["mix_bucket"] == b
            )
            for b in manifest["selected_token_counts"]
        }
        assert manifest["selected_token_counts"] == expected_tokens
        assert abs(sum(manifest["realized_token_fractions"].values()) - 1.0) < 1e-4
        # supervised-token-level
        expected_sup = {
            b: sum(r["supervised_tokens"] for r in selected if r["mix_bucket"] == b)
            for b in manifest["selected_supervised_token_counts"]
        }
        assert manifest["selected_supervised_token_counts"] == expected_sup
        assert (
            abs(sum(manifest["realized_supervised_token_fractions"].values()) - 1.0)
            < 1e-4
        )
        # token fractions must differ from row fractions when lengths differ
        assert (
            manifest["realized_token_fractions"]["bit_manipulation"]
            > manifest["realized_row_fractions"]["bit_manipulation"]
        )


# ---------------------------------------------------------------------------
# isolation: protected trainer / loader files untouched
# ---------------------------------------------------------------------------

PROTECTED = [
    "kaggle_packages/",
    "scripts/kaggle_train_lora.py",
    "scripts/adapter_roundtrip_audit.py",
    "scripts/rl_common.py",
    "scripts/run_training_step.py",
    "scripts/run_rollout_step.py",
    "scripts/run_rl_loop.py",
    "KAGGLE_CELLS.md",
    "corpus.jsonl",
    "train.csv",
]


def test_protected_files_unchanged():
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    touched = []
    for line in status:
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        for protected in PROTECTED:
            if path == protected or path.startswith(protected):
                touched.append(path)
    assert not touched, f"protected files modified: {touched}"
