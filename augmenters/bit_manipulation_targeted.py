"""Exact 8-bit executor for targeted bit-manipulation rules.

This module intentionally contains only a structured rule representation and
deterministic execution helpers. It does not generate examples or prompts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

MASK_8 = 0xFF
MIN_TRUTH_TABLE_UNIQUE_OUTPUTS = 16
TRUTH_TABLE_INPUTS = tuple(range(256))

UnaryOp: TypeAlias = Literal["NOT", "ROT_LEFT", "SHL", "SHR"]
BinaryOp: TypeAlias = Literal["XOR", "AND", "OR"]
Op: TypeAlias = Literal["INPUT", "NOT", "ROT_LEFT", "SHL", "SHR", "XOR", "AND", "OR"]
RuleForm: TypeAlias = Literal["single", "XOR", "AND", "OR"]
RuleFamily: TypeAlias = Literal[
    "single_transform", "parallel_xor", "parallel_and", "parallel_or"
]

UNARY_OPS: frozenset[str] = frozenset({"NOT", "ROT_LEFT", "SHL", "SHR"})
BINARY_OPS: frozenset[str] = frozenset({"XOR", "AND", "OR"})
COMMUTATIVE_OPS: frozenset[str] = frozenset({"XOR", "AND", "OR"})
SHIFT_OPS: frozenset[str] = frozenset({"ROT_LEFT", "SHL", "SHR"})
RULE_FORM_RANK: dict[str, int] = {"single": 0, "XOR": 1, "AND": 2, "OR": 3}
RULE_FAMILIES: dict[str, RuleFamily] = {
    "single": "single_transform",
    "XOR": "parallel_xor",
    "AND": "parallel_and",
    "OR": "parallel_or",
}


@dataclass(frozen=True)
class BitExpr:
    """Structured expression tree for exact 8-bit bit programs."""

    op: Op
    children: tuple["BitExpr", ...] = ()
    k: int | None = None

    def __post_init__(self) -> None:
        try:
            children = tuple(self.children)
        except TypeError as exc:
            raise ValueError("children must be an iterable of BitExpr") from exc
        for child in children:
            if not isinstance(child, BitExpr):
                raise ValueError("children must contain only BitExpr instances")
        object.__setattr__(self, "children", children)

        if self.op == "INPUT":
            if self.children or self.k is not None:
                raise ValueError("INPUT does not accept children or k")
            return

        if self.op in UNARY_OPS:
            if len(self.children) != 1:
                raise ValueError(f"{self.op} requires exactly one child")
        elif self.op in BINARY_OPS:
            if len(self.children) != 2:
                raise ValueError(f"{self.op} requires exactly two children")
        else:
            raise ValueError(f"Unsupported op {self.op!r}")

        if self.op in SHIFT_OPS:
            if self.k is None:
                raise ValueError(f"{self.op} requires k")
            if self.k < 0:
                raise ValueError(f"{self.op} requires non-negative k")
            if self.op == "ROT_LEFT":
                object.__setattr__(self, "k", self.k % 8)
            else:
                object.__setattr__(self, "k", min(self.k, 8))
        elif self.k is not None:
            raise ValueError(f"{self.op} does not accept k")

    def evaluate(self, value: int) -> int:
        """Evaluate the expression for one unsigned 8-bit input."""
        value = _validate_input(value)
        return self._evaluate_validated(value)

    def _evaluate_validated(self, value: int) -> int:
        if self.op == "INPUT":
            return value & MASK_8

        if self.op == "NOT":
            return (~self.children[0]._evaluate_validated(value)) & MASK_8

        if self.op == "ROT_LEFT":
            child = self.children[0]._evaluate_validated(value)
            assert self.k is not None
            k = self.k % 8
            return ((child << k) | (child >> (8 - k))) & MASK_8

        if self.op == "SHL":
            child = self.children[0]._evaluate_validated(value)
            assert self.k is not None
            return (child << self.k) & MASK_8

        if self.op == "SHR":
            child = self.children[0]._evaluate_validated(value)
            assert self.k is not None
            return (child >> self.k) & MASK_8

        left = self.children[0]._evaluate_validated(value)
        right = self.children[1]._evaluate_validated(value)
        if self.op == "XOR":
            return (left ^ right) & MASK_8
        if self.op == "AND":
            return (left & right) & MASK_8
        if self.op == "OR":
            return (left | right) & MASK_8

        raise ValueError(f"Unsupported op {self.op!r}")

    def to_metadata(self) -> dict[str, Any]:
        """Return a stable JSON-serializable representation."""
        payload: dict[str, Any] = {"op": self.op}
        if self.children:
            payload["children"] = [child.to_metadata() for child in self.children]
        if self.k is not None:
            payload["k"] = self.k
        return payload

    @classmethod
    def from_metadata(cls, payload: dict[str, Any]) -> "BitExpr":
        """Rebuild an expression from :meth:`to_metadata` output."""
        op = payload.get("op")
        if op not in {"INPUT", "NOT", "ROT_LEFT", "SHL", "SHR", "XOR", "AND", "OR"}:
            raise ValueError(f"Unsupported op {op!r}")
        children = tuple(
            cls.from_metadata(child) for child in payload.get("children", [])
        )
        k = payload.get("k")
        if k is not None and not isinstance(k, int):
            raise ValueError("k must be an integer")
        return cls(op=op, children=children, k=k)

    def expression(self) -> str:
        """Return a stable human-readable expression string."""
        if self.op == "INPUT":
            return "INPUT"
        if self.op in SHIFT_OPS:
            assert self.k is not None
            return f"{self.op}({self.children[0].expression()},{self.k})"
        if self.op == "NOT":
            return f"NOT({self.children[0].expression()})"
        return (
            f"{self.op}("
            f"{self.children[0].expression()},{self.children[1].expression()}"
            ")"
        )

    def canonical(self) -> str:
        """Return a stable deduplication key.

        Only commutative child ordering is normalized. This intentionally avoids
        algebraic simplification such as XOR(INPUT,INPUT) -> 0.
        """
        if self.op == "INPUT":
            return "INPUT"
        if self.op in SHIFT_OPS:
            assert self.k is not None
            return f"{self.op}({self.children[0].canonical()},{self.k})"
        if self.op == "NOT":
            return f"NOT({self.children[0].canonical()})"

        parts = [self.children[0].canonical(), self.children[1].canonical()]
        if self.op in COMMUTATIVE_OPS:
            parts.sort()
        return f"{self.op}({parts[0]},{parts[1]})"

    def trace(self, value: int) -> str:
        """Return a compact evaluation trace for one input."""
        value = _validate_input(value)
        result, lines = self._trace_validated(value)
        lines.append(f"Answer: {_bits(result)}")
        return "\n".join(lines)

    def _trace_validated(self, value: int) -> tuple[int, list[str]]:
        if self.op == "INPUT":
            return value & MASK_8, []

        if self.op == "NOT":
            child, lines = self.children[0]._trace_validated(value)
            result = (~child) & MASK_8
            lines.append(f"{self.expression()}: NOT {_bits(child)} -> {_bits(result)}")
            return result, lines

        if self.op in SHIFT_OPS:
            child, lines = self.children[0]._trace_validated(value)
            assert self.k is not None
            result = self._evaluate_validated(value)
            lines.append(f"{self.expression()}: {_bits(child)} -> {_bits(result)}")
            return result, lines

        left, left_lines = self.children[0]._trace_validated(value)
        right, right_lines = self.children[1]._trace_validated(value)
        result = self._evaluate_validated(value)
        lines = left_lines + right_lines
        lines.append(
            f"{self.expression()}: {_bits(left)} {self.op} {_bits(right)}"
            f" -> {_bits(result)}"
        )
        return result, lines


@dataclass(frozen=True)
class BitRule:
    """Catalog record for one public-task-shaped hidden bit rule."""

    expr: BitExpr
    rule_form: RuleForm
    rule_family: RuleFamily
    rule_expression: str
    rule_canonical: str
    semantic_signature_sha256: str
    truth_table_unique_outputs: int
    truth_table: tuple[int, ...]


def INPUT() -> BitExpr:
    return BitExpr("INPUT")


def NOT(expr: BitExpr) -> BitExpr:
    return BitExpr("NOT", (expr,))


def ROT_LEFT(expr: BitExpr, k: int) -> BitExpr:
    return BitExpr("ROT_LEFT", (expr,), k)


def SHL(expr: BitExpr, k: int) -> BitExpr:
    return BitExpr("SHL", (expr,), k)


def SHR(expr: BitExpr, k: int) -> BitExpr:
    return BitExpr("SHR", (expr,), k)


def XOR(left: BitExpr, right: BitExpr) -> BitExpr:
    return BitExpr("XOR", (left, right))


def AND(left: BitExpr, right: BitExpr) -> BitExpr:
    return BitExpr("AND", (left, right))


def OR(left: BitExpr, right: BitExpr) -> BitExpr:
    return BitExpr("OR", (left, right))


def build_atomic_transforms() -> tuple[BitExpr, ...]:
    """Build the deterministic v1 library of 44 canonical atomic transforms."""
    raw_atoms: list[BitExpr] = [INPUT(), NOT(INPUT())]
    for ctor in (ROT_LEFT, SHL, SHR):
        raw_atoms.extend(ctor(INPUT(), k) for k in range(1, 8))
    for ctor in (ROT_LEFT, SHL, SHR):
        raw_atoms.extend(NOT(ctor(INPUT(), k)) for k in range(1, 8))

    atoms_by_canonical: dict[str, BitExpr] = {}
    for atom in raw_atoms:
        atoms_by_canonical.setdefault(atom.canonical(), atom)
    return tuple(atoms_by_canonical[key] for key in sorted(atoms_by_canonical))


def enumerate_raw_rules(
    atoms: tuple[BitExpr, ...] | None = None,
) -> tuple[BitRule, ...]:
    """Enumerate all v1 syntactic rules before semantic filtering."""
    atoms = atoms if atoms is not None else build_atomic_transforms()
    rules: list[BitRule] = []
    for atom in atoms:
        rules.append(_make_rule(atom, "single"))
    for form, ctor in (("XOR", XOR), ("AND", AND), ("OR", OR)):
        for i, atom_a in enumerate(atoms):
            for atom_b in atoms[i + 1 :]:
                if atom_a.canonical() == atom_b.canonical():
                    continue
                rules.append(_make_rule(ctor(atom_a, atom_b), form))
    return tuple(rules)


def build_retained_rule_catalog(
    raw_rules: tuple[BitRule, ...] | list[BitRule] | None = None,
) -> tuple[BitRule, ...]:
    """Build the filtered, globally semantic-deduplicated v1 rule catalog."""
    rules = tuple(raw_rules) if raw_rules is not None else enumerate_raw_rules()
    identity_signature = _semantic_signature(INPUT())[1]
    not_signature = _semantic_signature(NOT(INPUT()))[1]
    by_signature: dict[str, list[BitRule]] = {}

    for rule in rules:
        if len(set(rule.truth_table)) == 1:
            continue
        if rule.semantic_signature_sha256 in {identity_signature, not_signature}:
            continue
        if rule.truth_table_unique_outputs < MIN_TRUTH_TABLE_UNIQUE_OUTPUTS:
            continue
        by_signature.setdefault(rule.semantic_signature_sha256, []).append(rule)

    retained = [min(duplicates, key=_rule_rank) for duplicates in by_signature.values()]
    return tuple(sorted(retained, key=lambda rule: rule.rule_canonical))


def _make_rule(expr: BitExpr, rule_form: RuleForm) -> BitRule:
    truth_table, signature = _semantic_signature(expr)
    return BitRule(
        expr=expr,
        rule_form=rule_form,
        rule_family=RULE_FAMILIES[rule_form],
        rule_expression=expr.expression(),
        rule_canonical=expr.canonical(),
        semantic_signature_sha256=signature,
        truth_table_unique_outputs=len(set(truth_table)),
        truth_table=truth_table,
    )


def _semantic_signature(expr: BitExpr) -> tuple[tuple[int, ...], str]:
    truth_table = tuple(expr.evaluate(value) for value in TRUTH_TABLE_INPUTS)
    signature = hashlib.sha256(bytes(truth_table)).hexdigest()
    return truth_table, signature


def _rule_rank(rule: BitRule) -> tuple[int, int, int, str]:
    return (
        _node_count(rule.expr),
        _not_count(rule.expr),
        RULE_FORM_RANK[rule.rule_form],
        rule.rule_canonical,
    )


def _node_count(expr: BitExpr) -> int:
    return 1 + sum(_node_count(child) for child in expr.children)


def _not_count(expr: BitExpr) -> int:
    return (1 if expr.op == "NOT" else 0) + sum(
        _not_count(child) for child in expr.children
    )


def _validate_input(value: int) -> int:
    if not isinstance(value, int):
        raise TypeError("8-bit input value must be an integer")
    if value < 0 or value > MASK_8:
        raise ValueError("8-bit input value must be in 0..255")
    return value


def _bits(value: int) -> str:
    return format(value & MASK_8, "08b")


__all__ = [
    "AND",
    "BitExpr",
    "BitRule",
    "INPUT",
    "MIN_TRUTH_TABLE_UNIQUE_OUTPUTS",
    "NOT",
    "OR",
    "ROT_LEFT",
    "SHL",
    "SHR",
    "XOR",
    "build_atomic_transforms",
    "build_retained_rule_catalog",
    "enumerate_raw_rules",
]
