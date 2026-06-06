from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from augmenters import rule_induction as ri
from corpus import parse_augmentation_text


def test_deterministic_output_with_fixed_seed() -> None:
    first = ri.generate_dataset(train_count=8, validation_count=3, seed=123)
    second = ri.generate_dataset(train_count=8, validation_count=3, seed=123)
    assert [e.prompt for e in first.train] == [e.prompt for e in second.train]
    assert [e.completion for e in first.validation] == [
        e.completion for e in second.validation
    ]


def test_rule_graph_execution() -> None:
    graph = {
        "input_arity": 2,
        "steps": [
            {"kind": "binary", "op": "xor", "params": {}},
            {"kind": "unary", "op": "mask_bits", "params": {"mask": 7}},
            {"kind": "unary", "op": "left_shift", "params": {"shift": 1}},
        ],
    }
    assert ri.execute_rule_graph(graph, (10, 3)) == str(((10 ^ 3) & 7) << 1)


def test_boxed_answer_verification() -> None:
    spec = ri.RuleSpec(
        family="arithmetic",
        difficulty="easy",
        graph={
            "input_arity": 1,
            "steps": [{"kind": "unary", "op": "affine", "params": {"a": 2, "b": 3}}],
        },
        template="affine",
    )
    demo_inputs = [1, 2, 3, 4]
    demo_outputs = [ri.execute_rule_graph(spec.graph, x) for x in demo_inputs]
    completion = ri.build_completion(spec, demo_inputs, demo_outputs, 5, "13")
    example = ri.Example(
        id="boxed",
        category=ri.CATEGORY,
        prompt=ri.build_prompt(spec, demo_inputs, demo_outputs, 5),
        completion=completion,
        metadata={
            "rule_graph": spec.graph,
            "query_input": 5,
            "answer": "13",
        },
    )
    assert ri.parse_boxed_answer(completion) == "13"
    assert ri.validate_example(example) is None


def test_ambiguity_rejection(monkeypatch) -> None:
    true_spec = ri.RuleSpec(
        family="arithmetic",
        difficulty="easy",
        graph={
            "input_arity": 1,
            "steps": [{"kind": "unary", "op": "affine", "params": {"a": 2, "b": 0}}],
        },
        template="double",
    )
    conflicting = ri.RuleSpec(
        family="arithmetic",
        difficulty="easy",
        graph={
            "input_arity": 1,
            "steps": [{"kind": "unary", "op": "square_offset", "params": {"b": 0}}],
        },
        template="square",
    )
    monkeypatch.setattr(
        ri, "candidate_specs", lambda spec, split: [true_spec, conflicting]
    )
    assert ri.is_ambiguous(true_spec, [0, 2], ["0", "4"], 3, "6", "train")


def test_duplicate_rejection() -> None:
    spec = ri.make_plain_primitive(random.Random(4), "arithmetic", "train")
    seen: set[str] = set()
    example, failure = ri.make_example(spec, random.Random(5), "train", seen)
    assert example is not None
    assert failure is None
    duplicate, duplicate_failure = ri.make_example(
        spec, random.Random(5), "train", seen
    )
    assert duplicate is None
    assert duplicate_failure == "duplicate"


def test_reverse_digits_twice_is_rejected_or_identity() -> None:
    graph = {
        "input_arity": 1,
        "steps": [
            {"kind": "unary", "op": "reverse_digits", "params": {}},
            {"kind": "unary", "op": "reverse_digits", "params": {}},
        ],
    }
    simplified, reason = ri.normalize_rule_graph(graph)
    assert simplified["steps"] == []
    assert reason == "identity_collapse_empty_graph"


def test_swap_then_reverse_is_rejected_when_identity_like() -> None:
    graph = {
        "input_arity": 1,
        "steps": [
            {"kind": "unary", "op": "swap_digits", "params": {}},
            {"kind": "unary", "op": "reverse_digits", "params": {}},
        ],
    }
    simplified, reason = ri.normalize_rule_graph(graph)
    assert simplified["steps"] == []
    assert reason == "identity_collapse_swap_digits_reverse_digits"


def test_low_entropy_demonstrations_are_rejected() -> None:
    assert ri.too_many_identical_outputs(["8", "8", "8", "4", "8"])
    assert ri.output_entropy(["8", "8", "8", "8"]) == 0


def test_conditional_prompts_exercise_every_branch() -> None:
    rng = random.Random(9)
    spec = ri.make_conditional(rng, "medium", "train")
    for _ in range(20):
        example, failure = ri.make_example(spec, rng, "train", set())
        if example is not None:
            counts = example.metadata["branch_coverage_counts"]
            assert counts["true"] >= 2
            assert counts["false"] >= 2
            return
        assert failure in {
            "ambiguous",
            "low_output_entropy",
            "normalized_difficulty_mismatch",
            "query_trivial",
            "branch_coverage",
        }
    raise AssertionError("conditional example was not generated")


def test_conditional_completion_specifies_both_branches() -> None:
    rng = random.Random(10)
    spec = ri.make_conditional(rng, "medium", "train")
    for _ in range(30):
        example, _ = ri.make_example(spec, rng, "train", set())
        if example is not None:
            assert "if " in example.completion.lower()
            assert "otherwise" in example.completion.lower()
            return
    raise AssertionError("conditional example was not generated")


def test_rejected_candidates_cite_genuinely_failing_demo() -> None:
    result = ri.generate_dataset(train_count=10, validation_count=4, seed=44)
    example = result.train[0]
    lines = [line for line in example.completion.splitlines() if "fails:" in line]
    assert lines
    for line in lines:
        assert "would map to" in line
        assert "but the demonstration output is" in line


def test_winning_rules_include_three_concrete_checks() -> None:
    result = ri.generate_dataset(train_count=10, validation_count=4, seed=45)
    checks = [
        line
        for line in result.train[0].completion.splitlines()
        if line.strip().startswith("-") and ": " in line and "output" in line
    ]
    assert len(checks) >= 3


def test_correct_candidate_position_is_not_concentrated() -> None:
    result = ri.generate_dataset(train_count=60, validation_count=20, seed=2468)
    positions = Counter(
        e.metadata["correct_candidate_position"]
        for e in result.train + result.validation
    )
    total = sum(positions.values())
    assert len(positions) >= 3
    assert max(positions.values()) / total < 0.7


def test_conditional_post_branch_trace_matches_executor_stages() -> None:
    graph = {
        "input_arity": 1,
        "steps": [
            {
                "kind": "branch",
                "predicate": "odd",
                "params": {},
                "true_steps": [{"kind": "unary", "op": "reverse_digits", "params": {}}],
                "false_steps": [{"kind": "unary", "op": "swap_digits", "params": {}}],
            },
            {"kind": "unary", "op": "affine", "params": {"a": 4, "b": 9}},
        ],
    }
    value = 135
    stages = ri.query_stage_activation(graph, value)
    assert stages[0]["stage"].startswith("if x is odd then reverse digits")
    assert "otherwise swap digits" in stages[0]["stage"]
    assert stages[0]["output"] == "531"
    assert stages[1]["stage"] == "affine a=4, b=9"
    assert stages[1]["output"] == ri.execute_rule_graph(graph, value)
    rendered = "\n".join(ri.evaluation_steps(graph, value))
    assert "use reverse digits" in rendered
    assert "4*531 + 9 = 2133" in rendered
    assert ri.execute_rule_graph(graph, value) == "2133"


def test_query_stage_activation_rejects_digit_sum_reverse_noop() -> None:
    graph = {
        "input_arity": 1,
        "steps": [
            {"kind": "unary", "op": "digit_sum", "params": {}},
            {"kind": "unary", "op": "reverse_digits", "params": {}},
        ],
    }
    activation = ri.query_stage_activation(graph, 123)
    assert activation[0]["active"]
    assert not activation[1]["active"]
    assert ri.graph_without_stage_same_output(
        graph, 123, ri.execute_rule_graph(graph, 123)
    )


def test_query_stage_activation_rejects_other_noop_composition() -> None:
    graph = {
        "input_arity": 1,
        "steps": [
            {"kind": "unary", "op": "digit_sum", "params": {}},
            {"kind": "unary", "op": "digit_product", "params": {}},
        ],
    }
    activation = ri.query_stage_activation(graph, 1002)
    assert activation[0]["output"] == "3"
    assert not activation[1]["active"]


def test_distractors_are_near_misses_and_concrete() -> None:
    result = ri.generate_dataset(train_count=20, validation_count=6, seed=1357)
    example = next(e for e in result.train if e.metadata["normalized_graph_length"] > 1)
    assert 2 <= example.metadata["candidate_count"] <= 5
    correct = example.metadata["correct_candidate_position"]
    assert 1 <= correct <= example.metadata["candidate_count"]
    failures = [line for line in example.completion.splitlines() if "fails:" in line]
    assert failures
    assert all("would map to" in line for line in failures)


def test_held_out_composition_separation() -> None:
    config = {
        "validation_transfer_fraction": 1.0,
    }
    result = ri.generate_dataset(
        train_count=40, validation_count=8, seed=99, config=config
    )
    train_templates = {
        e.metadata["template"]
        for e in result.train
        if e.metadata["rule_family"] == "composition"
    }
    validation_templates = {
        e.metadata["template"]
        for e in result.validation
        if e.metadata["difficulty"] == "transfer"
    }
    assert validation_templates == ri.VALIDATION_HELDOUT_TEMPLATES
    assert not (train_templates & validation_templates)


def test_transfer_is_validation_only() -> None:
    result = ri.generate_dataset(train_count=50, validation_count=20, seed=88)
    assert all(e.metadata["difficulty"] != "transfer" for e in result.train)
    assert any(e.metadata["difficulty"] == "transfer" for e in result.validation)
    assert all(
        e.metadata["rule_family"] == "composition"
        for e in result.validation
        if e.metadata["difficulty"] == "transfer"
    )


def test_transfer_primitives_are_covered_in_training() -> None:
    result = ri.generate_dataset(train_count=80, validation_count=30, seed=77)
    coverage = ri.transfer_primitive_coverage(result.train, result.validation)
    assert coverage["transfer_primitives"]
    assert coverage["missing_individual"] == []
    assert coverage["missing_composition"] == []


def test_train_validation_leakage_prevention() -> None:
    result = ri.generate_dataset(train_count=12, validation_count=5, seed=456)
    leak = ri.leakage_report(result.train, result.validation)
    assert leak["passed"]
    assert leak["prompt_hash_overlap"] == []


def test_category_blend_tolerance() -> None:
    result = ri.generate_dataset(train_count=80, validation_count=20, seed=789)
    counts = Counter(e.metadata["rule_family"] for e in result.train)
    total = sum(counts.values())
    for family, expected in ri.FAMILY_BLEND.items():
        actual = counts[family] / total
        assert abs(actual - expected) <= 0.08


def test_difficulty_blend_tolerance() -> None:
    result = ri.generate_dataset(train_count=60, validation_count=20, seed=987)
    counts = Counter(e.metadata["difficulty"] for e in result.train)
    total = sum(counts.values())
    for difficulty, expected in ri.DIFFICULTY_BLEND.items():
        actual = counts[difficulty] / total
        assert abs(actual - expected) <= 0.08
    assert "transfer" not in counts


def test_normalized_difficulty_labels_are_correct() -> None:
    easy = ri.RuleSpec(
        "arithmetic",
        "easy",
        {"input_arity": 2, "steps": [{"kind": "binary", "op": "add", "params": {}}]},
        "add",
    )
    medium = ri.RuleSpec(
        "composition",
        "medium",
        {
            "input_arity": 1,
            "steps": [
                {"kind": "unary", "op": "digit_sum", "params": {}},
                {"kind": "unary", "op": "affine", "params": {"a": 2, "b": 1}},
            ],
        },
        "digit_sum_then_affine",
    )
    hard = ri.RuleSpec(
        "composition",
        "hard",
        {
            "input_arity": 2,
            "steps": [
                {"kind": "binary", "op": "xor", "params": {}},
                {"kind": "unary", "op": "mask_bits", "params": {"mask": 7}},
                {"kind": "unary", "op": "count_set_bits", "params": {}},
            ],
        },
        "xor_mask_count",
    )
    assert ri.normalized_difficulty(easy.graph, easy) == "easy"
    assert ri.normalized_difficulty(medium.graph, medium) == "medium"
    assert ri.normalized_difficulty(hard.graph, hard) == "hard"


def test_corpus_compatibility() -> None:
    result = ri.generate_dataset(train_count=1, validation_count=1, seed=7)
    example = result.train[0]
    text = f"[category]\n{example.category}\n[prompt]\n{example.prompt}\n[completion]\n{example.completion}\n"
    category, prompt, completion = parse_augmentation_text(text)
    assert category == ri.CATEGORY
    assert prompt == example.prompt
    assert completion == example.completion


def test_maximum_token_length() -> None:
    result = ri.generate_dataset(train_count=20, validation_count=5, seed=321)
    for example in result.train + result.validation:
        assert len((example.prompt + "\n" + example.completion).split()) < 8192
        assert ri.validate_example(example) is None
