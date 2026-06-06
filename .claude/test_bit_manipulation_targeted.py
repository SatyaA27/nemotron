from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from augmenters.bit_manipulation_targeted import (  # noqa: E402
    AND,
    INPUT,
    MIN_TRUTH_TABLE_UNIQUE_OUTPUTS,
    NOT,
    OR,
    ROT_LEFT,
    SHL,
    SHR,
    XOR,
    BitExpr,
    build_atomic_transforms,
    build_retained_rule_catalog,
    enumerate_raw_rules,
)


def test_identity() -> None:
    assert INPUT().evaluate(0b10101010) == 0b10101010


def test_8_bit_not() -> None:
    assert NOT(INPUT()).evaluate(0b00001111) == 0b11110000


def test_left_shift_masks_overflow() -> None:
    assert SHL(INPUT(), 1).evaluate(0b10000001) == 0b00000010
    assert SHL(INPUT(), 4).evaluate(0b11110001) == 0b00010000


def test_right_shift() -> None:
    assert SHR(INPUT(), 3).evaluate(0b10001000) == 0b00010001


def test_shifts_greater_than_or_equal_to_width_return_zero() -> None:
    assert SHL(INPUT(), 8).evaluate(0b11111111) == 0
    assert SHR(INPUT(), 8).evaluate(0b11111111) == 0
    assert SHL(INPUT(), 12).evaluate(0b11111111) == 0
    assert SHR(INPUT(), 12).evaluate(0b11111111) == 0


def test_rotate_left_wraparound_and_width_multiple() -> None:
    assert ROT_LEFT(INPUT(), 1).evaluate(0b10000001) == 0b00000011
    assert ROT_LEFT(INPUT(), 8).evaluate(0b10110001) == 0b10110001
    assert ROT_LEFT(INPUT(), 9).evaluate(0b10000001) == 0b00000011


def test_parallel_xor_shift_expression() -> None:
    expr = XOR(SHL(INPUT(), 1), SHR(INPUT(), 3))
    assert expr.expression() == "XOR(SHL(INPUT,1),SHR(INPUT,3))"
    assert expr.evaluate(0b00001011) == 0b00010111


def test_nested_sequential_expression() -> None:
    expr = NOT(ROT_LEFT(SHL(INPUT(), 1), 2))
    assert expr.evaluate(0b10000001) == 0b11110111


def test_invalid_input_rejection() -> None:
    with pytest.raises(ValueError):
        INPUT().evaluate(-1)
    with pytest.raises(ValueError):
        INPUT().evaluate(256)
    with pytest.raises(TypeError):
        INPUT().evaluate("00000000")  # type: ignore[arg-type]


def test_negative_shift_or_rotation_rejection() -> None:
    with pytest.raises(ValueError):
        SHL(INPUT(), -1)
    with pytest.raises(ValueError):
        SHR(INPUT(), -1)
    with pytest.raises(ValueError):
        ROT_LEFT(INPUT(), -1)


def test_json_serializable_metadata_round_trip() -> None:
    expr = XOR(SHL(INPUT(), 1), SHR(NOT(INPUT()), 3))
    payload = expr.to_metadata()
    encoded = json.dumps(payload, sort_keys=True)
    decoded = json.loads(encoded)
    rebuilt = BitExpr.from_metadata(decoded)
    assert rebuilt.to_metadata() == payload
    assert rebuilt.evaluate(0b00001011) == expr.evaluate(0b00001011)


def test_canonical_equivalence_for_swapped_commutative_children() -> None:
    first = XOR(SHL(INPUT(), 1), SHR(INPUT(), 3))
    second = XOR(SHR(INPUT(), 3), SHL(INPUT(), 1))
    assert first.expression() != second.expression()
    assert first.canonical() == second.canonical()


def test_distinct_canonical_forms_for_different_trees() -> None:
    xor_expr = XOR(SHL(INPUT(), 1), SHR(INPUT(), 3))
    or_expr = OR(SHL(INPUT(), 1), SHR(INPUT(), 3))
    nested_expr = XOR(SHL(INPUT(), 1), SHR(NOT(INPUT()), 3))
    assert xor_expr.canonical() != or_expr.canonical()
    assert xor_expr.canonical() != nested_expr.canonical()


def test_compact_trace() -> None:
    expr = XOR(SHL(INPUT(), 1), SHR(INPUT(), 3))
    assert expr.trace(0b00001011).splitlines() == [
        "SHL(INPUT,1): 00001011 -> 00010110",
        "SHR(INPUT,3): 00001011 -> 00000001",
        "XOR(SHL(INPUT,1),SHR(INPUT,3)): 00010110 XOR 00000001 -> 00010111",
        "Answer: 00010111",
    ]


def test_and_operator_is_available_without_constants() -> None:
    assert AND(INPUT(), NOT(INPUT())).evaluate(0b01010101) == 0


def test_direct_malformed_children_are_rejected_immediately() -> None:
    with pytest.raises(ValueError, match="children must contain only BitExpr"):
        BitExpr("NOT", ("bad",))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="children must contain only BitExpr"):
        BitExpr("XOR", (INPUT(), "bad"))  # type: ignore[arg-type]


def test_mutable_child_container_is_frozen_at_construction() -> None:
    children = [INPUT()]
    expr = BitExpr("NOT", children)  # type: ignore[arg-type]
    children.clear()
    assert expr.evaluate(0) == 255


def test_rotation_parameters_are_stored_normalized() -> None:
    rot_9 = ROT_LEFT(INPUT(), 9)
    rot_1 = ROT_LEFT(INPUT(), 1)
    assert rot_9.to_metadata() == rot_1.to_metadata()
    assert rot_9.expression() == rot_1.expression()
    assert rot_9.canonical() == rot_1.canonical()

    rot_8 = ROT_LEFT(INPUT(), 8)
    rot_0 = ROT_LEFT(INPUT(), 0)
    assert rot_8.to_metadata() == rot_0.to_metadata()
    assert rot_8.expression() == rot_0.expression()
    assert rot_8.canonical() == rot_0.canonical()


def test_shift_parameters_are_stored_normalized_but_direction_remains_distinct() -> (
    None
):
    shl_9 = SHL(INPUT(), 9)
    shl_8 = SHL(INPUT(), 8)
    assert shl_9.to_metadata() == shl_8.to_metadata()
    assert shl_9.expression() == shl_8.expression()
    assert shl_9.canonical() == shl_8.canonical()

    shr_9 = SHR(INPUT(), 9)
    shr_8 = SHR(INPUT(), 8)
    assert shr_9.to_metadata() == shr_8.to_metadata()
    assert shr_9.expression() == shr_8.expression()
    assert shr_9.canonical() == shr_8.canonical()

    assert shl_8.to_metadata() != shr_8.to_metadata()
    assert shl_8.expression() != shr_8.expression()
    assert shl_8.canonical() != shr_8.canonical()


def test_atomic_transform_catalog_count_and_unique_canonical_strings() -> None:
    atoms = build_atomic_transforms()
    canonicals = [atom.canonical() for atom in atoms]
    assert len(atoms) == 44
    assert len(canonicals) == len(set(canonicals))


def test_raw_rule_counts() -> None:
    raw = enumerate_raw_rules()
    counts = Counter(rule.rule_form for rule in raw)
    assert counts == {"single": 44, "XOR": 946, "AND": 946, "OR": 946}
    assert len(raw) == 2882


def test_semantic_signatures_are_deterministic() -> None:
    first = {
        rule.rule_canonical: rule.semantic_signature_sha256
        for rule in enumerate_raw_rules()
    }
    second = {
        rule.rule_canonical: rule.semantic_signature_sha256
        for rule in enumerate_raw_rules()
    }
    assert first == second


def test_catalog_removes_constants_identity_not_and_low_output_rules() -> None:
    raw = enumerate_raw_rules()
    retained = build_retained_rule_catalog(raw)
    retained_signatures = {rule.semantic_signature_sha256 for rule in retained}

    identity = _raw_rule(raw, INPUT())
    bit_not = _raw_rule(raw, NOT(INPUT()))
    all_zero = _raw_rule(raw, AND(INPUT(), NOT(INPUT())))
    all_ones = _raw_rule(raw, XOR(INPUT(), NOT(INPUT())))
    low_output = _raw_rule(raw, SHL(INPUT(), 7))

    assert identity.semantic_signature_sha256 not in retained_signatures
    assert bit_not.semantic_signature_sha256 not in retained_signatures
    assert all_zero.semantic_signature_sha256 not in retained_signatures
    assert all_ones.semantic_signature_sha256 not in retained_signatures
    assert low_output.truth_table_unique_outputs < MIN_TRUTH_TABLE_UNIQUE_OUTPUTS
    assert low_output.semantic_signature_sha256 not in retained_signatures
    assert all(
        rule.truth_table_unique_outputs >= MIN_TRUTH_TABLE_UNIQUE_OUTPUTS
        for rule in retained
    )
    assert all(len(set(rule.truth_table)) > 1 for rule in retained)


def test_retained_catalog_has_one_rule_per_semantic_signature() -> None:
    retained = build_retained_rule_catalog()
    signatures = [rule.semantic_signature_sha256 for rule in retained]
    assert len(signatures) == len(set(signatures))


def test_duplicate_group_uses_explicit_ranking_not_enumeration_order() -> None:
    raw = list(enumerate_raw_rules())
    target = _raw_rule(raw, SHL(INPUT(), 4))
    duplicate_group = [
        rule
        for rule in raw
        if rule.semantic_signature_sha256 == target.semantic_signature_sha256
    ]
    assert len(duplicate_group) > 1

    retained_from_reversed_group = build_retained_rule_catalog(
        list(reversed(duplicate_group))
    )
    assert [rule.rule_canonical for rule in retained_from_reversed_group] == [
        "SHL(INPUT,4)"
    ]


def test_reversing_raw_rules_produces_same_catalog() -> None:
    raw = list(enumerate_raw_rules())
    forward = build_retained_rule_catalog(raw)
    reversed_catalog = build_retained_rule_catalog(list(reversed(raw)))
    assert [
        (rule.rule_canonical, rule.semantic_signature_sha256) for rule in forward
    ] == [
        (rule.rule_canonical, rule.semantic_signature_sha256)
        for rule in reversed_catalog
    ]


def test_retained_catalog_size_and_family_counts() -> None:
    retained = build_retained_rule_catalog()
    assert len(retained) == 1458
    assert Counter(rule.rule_family for rule in retained) == {
        "parallel_and": 513,
        "parallel_or": 513,
        "parallel_xor": 402,
        "single_transform": 30,
    }


def test_duplicate_semantic_groups_exist_in_raw_rules() -> None:
    by_signature = defaultdict(list)
    for rule in enumerate_raw_rules():
        by_signature[rule.semantic_signature_sha256].append(rule.rule_canonical)
    duplicate_groups = [group for group in by_signature.values() if len(group) > 1]
    assert duplicate_groups
    assert any("SHL(INPUT,4)" in group for group in duplicate_groups)


def _raw_rule(raw_rules, expr: BitExpr):
    canonical = expr.canonical()
    matches = [rule for rule in raw_rules if rule.rule_canonical == canonical]
    assert len(matches) == 1
    return matches[0]
