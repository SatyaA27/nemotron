"""Synthetic hidden-rule induction augmenter.

The generator creates compact demonstrations where a deterministic hidden rule
must be inferred, tested, applied to a query, and verified.  Each generated row
is mechanically checked before it is returned or written.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

CATEGORY = "rule_induction"
ROOT = Path(__file__).parent.parent
OUTPUT_ROOT = ROOT / "augmentations_rule_induction"
REPORTS_DIR = ROOT / "reports"

DIFFICULTY_BLEND = {
    "easy": 0.20,
    "medium": 0.45,
    "hard": 0.35,
}

FAMILY_BLEND = {
    "arithmetic": 0.15,
    "digit_wise": 0.20,
    "bit_style": 0.20,
    "symbolic_mapping": 0.15,
    "conditional": 0.10,
    "composition": 0.20,
}

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 20260603,
    "train_count": 4000,
    "validation_count": 600,
    "difficulty_blend": DIFFICULTY_BLEND,
    "family_blend": FAMILY_BLEND,
    "validation_transfer_fraction": 0.10,
    "max_prompt_chars": 4200,
    "max_completion_chars": 1800,
    "max_attempt_multiplier": 200,
}

ARITHMETIC_UNARY = ["affine", "square_offset"]
ARITHMETIC_BINARY = ["add", "multiply", "abs_diff", "mod"]
DIGIT_UNARY = ["reverse_digits", "swap_digits", "digit_sum", "digit_product"]
DIGIT_BINARY = ["digit_sum_pair", "digit_product_pair"]
BIT_UNARY = ["left_shift", "right_shift", "mask_bits", "count_set_bits", "reverse_bits"]
BIT_BINARY = ["xor", "and", "or"]
UNARY_OPS = ARITHMETIC_UNARY + DIGIT_UNARY + BIT_UNARY
BINARY_OPS = ARITHMETIC_BINARY + DIGIT_BINARY + BIT_BINARY

VALIDATION_HELDOUT_TEMPLATES = {
    "xor_mask_count",
    "reverse_multiply_reverse",
    "conditional_digit_concat",
}

SYMBOL_POOL = ["@", "#", "%", "&", "?", "~", "^", "$", ":"]
HELDOUT_SYMBOLS = ["%", "~", ":"]


Value = int | tuple[int, int] | str


@dataclass(frozen=True)
class RuleSpec:
    family: str
    difficulty: str
    graph: dict[str, Any]
    template: str
    prompt_style: str = "plain"
    symbols: tuple[str, ...] = ()

    @property
    def input_arity(self) -> int:
        return int(self.graph["input_arity"])


@dataclass
class Example:
    id: str
    category: str
    prompt: str
    completion: str
    metadata: dict[str, Any]

    def as_problem(self) -> dict[str, str]:
        return {
            "id": self.id,
            "category": self.category,
            "prompt": self.prompt,
            "completion": self.completion,
        }


@dataclass
class GenerationResult:
    train: list[Example]
    validation: list[Example]
    rejected: Counter[str]
    samples: dict[str, list[Example]]
    config: dict[str, Any]
    attempted_rows: int = 0


@dataclass(frozen=True)
class CandidateRule:
    label: str
    graph: dict[str, Any]
    near_miss: bool = False


@dataclass
class AmbiguityCheck:
    ambiguous: bool
    reason: str
    fitting_graphs: list[CandidateRule]
    fitting_summaries: list[str]
    average_fitting_count: float


@dataclass
class CandidatePresentation:
    candidates: list[CandidateRule]
    correct_position: int
    correct_label: str


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    total = sum(weights.values())
    pick = rng.random() * total
    upto = 0.0
    for key, weight in weights.items():
        upto += weight
        if pick <= upto:
            return key
    return next(reversed(weights))


def digits(n: int) -> list[int]:
    return [int(c) for c in str(abs(n))]


def from_digits(ds: list[int]) -> int:
    if not ds:
        return 0
    return int("".join(str(abs(d) % 10) for d in ds))


def reverse_digits(n: int) -> int:
    sign = -1 if n < 0 else 1
    return sign * int(str(abs(n))[::-1])


def swap_digits(n: int) -> int:
    sign = -1 if n < 0 else 1
    chars = list(str(abs(n)))
    if len(chars) > 1:
        chars[0], chars[-1] = chars[-1], chars[0]
    return sign * int("".join(chars))


def digit_sum(n: int) -> int:
    return sum(digits(n))


def digit_product(n: int) -> int:
    out = 1
    for d in digits(n):
        out *= d
    return out


def digit_combine(a: int, b: int, *, mode: str) -> int:
    ad = digits(a)
    bd = digits(b)
    width = max(len(ad), len(bd))
    ad = [0] * (width - len(ad)) + ad
    bd = [0] * (width - len(bd)) + bd
    if mode == "sum":
        return from_digits([(x + y) % 10 for x, y in zip(ad, bd, strict=True)])
    if mode == "product":
        return from_digits([(x * y) % 10 for x, y in zip(ad, bd, strict=True)])
    raise ValueError(mode)


def reverse_bits(n: int, width: int) -> int:
    bits = format(n & ((1 << width) - 1), f"0{width}b")
    return int(bits[::-1], 2)


def apply_unary(op: str, value: int, params: dict[str, Any]) -> int:
    if op == "affine":
        return params["a"] * value + params["b"]
    if op == "square_offset":
        return value * value + params["b"]
    if op == "reverse_digits":
        return reverse_digits(value)
    if op == "swap_digits":
        return swap_digits(value)
    if op == "digit_sum":
        return digit_sum(value)
    if op == "digit_product":
        return digit_product(value)
    if op == "left_shift":
        return value << params["shift"]
    if op == "right_shift":
        return value >> params["shift"]
    if op == "mask_bits":
        return value & params["mask"]
    if op == "count_set_bits":
        width = params.get("width", 8)
        return (value & ((1 << width) - 1)).bit_count()
    if op == "reverse_bits":
        return reverse_bits(value, params["width"])
    raise ValueError(f"unknown unary op: {op}")


def apply_binary(op: str, value: tuple[int, int], params: dict[str, Any]) -> int:
    a, b = value
    if op == "add":
        return a + b
    if op == "multiply":
        return a * b
    if op == "abs_diff":
        return abs(a - b)
    if op == "mod":
        divisor = b if b != 0 else 1
        return a % divisor
    if op == "digit_sum_pair":
        return digit_combine(a, b, mode="sum")
    if op == "digit_product_pair":
        return digit_combine(a, b, mode="product")
    if op == "xor":
        return a ^ b
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    raise ValueError(f"unknown binary op: {op}")


def predicate_matches(predicate: str, value: Value, params: dict[str, Any]) -> bool:
    if isinstance(value, tuple):
        a, b = value
        if predicate == "a_gt_b":
            return a > b
        if predicate == "a_even":
            return a % 2 == 0
        if predicate == "same_digit_length":
            return len(str(abs(a))) == len(str(abs(b)))
    elif isinstance(value, int):
        if predicate == "odd":
            return value % 2 != 0
        if predicate == "nonnegative":
            return value >= 0
        if predicate == "digit_length":
            return len(str(abs(value))) >= params["min_len"]
        if predicate == "even":
            return value % 2 == 0
    raise ValueError(f"predicate {predicate} cannot inspect {value!r}")


def execute_steps(value: Value, steps: list[dict[str, Any]]) -> Value:
    current = value
    for step in steps:
        kind = step["kind"]
        if kind == "unary":
            if not isinstance(current, int):
                raise TypeError(f"unary step got {current!r}")
            current = apply_unary(step["op"], current, step.get("params", {}))
        elif kind == "binary":
            if not isinstance(current, tuple):
                raise TypeError(f"binary step got {current!r}")
            current = apply_binary(step["op"], current, step.get("params", {}))
        elif kind == "map_pair":
            if not isinstance(current, tuple):
                raise TypeError(f"map_pair step got {current!r}")
            current = (
                apply_unary(step["op"], current[0], step.get("params", {})),
                apply_unary(step["op"], current[1], step.get("params", {})),
            )
        elif kind == "branch":
            branch_steps = (
                step["true_steps"]
                if predicate_matches(step["predicate"], current, step.get("params", {}))
                else step["false_steps"]
            )
            current = execute_steps(current, branch_steps)
        elif kind == "concat":
            parts: list[str] = []
            for expr in step["parts"]:
                if expr == "current":
                    parts.append(format_value(current))
                elif expr == "original":
                    parts.append(format_value(value))
                elif expr.startswith("op:"):
                    if not isinstance(current, int):
                        raise TypeError(f"concat op got {current!r}")
                    parts.append(
                        str(apply_unary(expr[3:], current, step.get("params", {})))
                    )
                else:
                    parts.append(expr)
            current = "".join(parts)
        else:
            raise ValueError(f"unknown step kind: {kind}")
    return current


def execute_rule_graph(graph: dict[str, Any], value: Value) -> str:
    if graph.get("input_arity") == 2 and isinstance(value, list):
        value = (int(value[0]), int(value[1]))
    result = execute_steps(value, graph["steps"])
    return format_value(result)


def normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: params[k] for k in sorted(params)}


def normalize_step(step: dict[str, Any]) -> dict[str, Any] | None:
    step = deepcopy(step)
    kind = step["kind"]
    if kind in {"unary", "binary", "map_pair"}:
        step["params"] = normalize_params(step.get("params", {}))
        op = step["op"]
        params = step["params"]
        if op == "affine" and params.get("a") == 1 and params.get("b") == 0:
            return None
        if op in {"left_shift", "right_shift"} and params.get("shift") == 0:
            return None
        if op == "mask_bits" and params.get("all_bits"):
            return {"kind": "reject", "reason": "identity_collapse_mask_bits_all_bits"}
        return step
    if kind == "branch":
        step["params"] = normalize_params(step.get("params", {}))
        true_steps, true_reason = normalize_steps(step["true_steps"])
        false_steps, false_reason = normalize_steps(step["false_steps"])
        if true_reason.startswith(("identity_collapse", "redundant_repeated")):
            return {"kind": "reject", "reason": true_reason}
        if false_reason.startswith(("identity_collapse", "redundant_repeated")):
            return {"kind": "reject", "reason": false_reason}
        step["true_steps"] = true_steps
        step["false_steps"] = false_steps
        return step
    if kind == "concat":
        step["params"] = normalize_params(step.get("params", {}))
        return step
    return step


def normalize_steps(steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    normalized: list[dict[str, Any]] = []
    reason = "unchanged"
    for raw_step in steps:
        step = normalize_step(raw_step)
        if step is None:
            reason = "removed_noop"
            continue
        if step.get("kind") == "reject":
            return [], step["reason"]
        if normalized:
            prev = normalized[-1]
            if (
                prev.get("kind") == "unary"
                and prev.get("op") == "mask_bits"
                and step.get("kind") == "unary"
                and step.get("op") == "count_set_bits"
            ):
                step = deepcopy(step)
                step["params"] = {}
                reason = "canonicalized_count_width_after_mask"
            if (
                prev.get("kind") == "unary"
                and step.get("kind") == "unary"
                and prev.get("op") == step.get("op") == "reverse_digits"
            ):
                normalized.pop()
                reason = "identity_collapse_reverse_digits_twice"
                continue
            if (
                prev.get("kind") == "unary"
                and step.get("kind") == "unary"
                and {prev.get("op"), step.get("op")}
                == {"swap_digits", "reverse_digits"}
            ):
                return [], "identity_collapse_swap_digits_reverse_digits"
            if prev == step and step.get("kind") in {"unary", "map_pair"}:
                return [], f"redundant_repeated_{step.get('op')}"
            if (
                prev.get("kind") == "unary"
                and prev.get("op") == "count_set_bits"
                and step.get("kind") == "unary"
                and step.get("op") in {"digit_sum", "digit_product"}
            ):
                reason = f"removed_redundant_{step.get('op')}_after_count_set_bits"
                continue
        normalized.append(step)
    if not normalized:
        return [], "identity_collapse_empty_graph"
    return normalized, reason


def normalize_rule_graph(graph: dict[str, Any]) -> tuple[dict[str, Any], str]:
    steps, reason = normalize_steps(graph["steps"])
    simplified = {"input_arity": graph["input_arity"], "steps": steps}
    if reason == "unchanged" and canonical_graph_key(simplified) != canonical_graph_key(
        graph
    ):
        reason = "canonicalized"
    return simplified, reason


def canonical_graph_key(graph: dict[str, Any]) -> str:
    return json.dumps(graph, sort_keys=True, separators=(",", ":"))


def graph_length(graph: dict[str, Any]) -> int:
    total = 0
    for step in graph["steps"]:
        if step["kind"] == "branch":
            total += 1 + max(
                graph_length(
                    {"input_arity": graph["input_arity"], "steps": step["true_steps"]}
                ),
                graph_length(
                    {"input_arity": graph["input_arity"], "steps": step["false_steps"]}
                ),
            )
        elif step["kind"] == "concat":
            total += 1 + sum(
                1
                for part in step.get("parts", [])
                if isinstance(part, str) and part.startswith("op:")
            )
        else:
            total += 1
    return total


def count_branches(graph: dict[str, Any]) -> int:
    count = 0
    for step in graph["steps"]:
        if step["kind"] == "branch":
            count += 1
            count += count_branches(
                {"input_arity": graph["input_arity"], "steps": step["true_steps"]}
            )
            count += count_branches(
                {"input_arity": graph["input_arity"], "steps": step["false_steps"]}
            )
    return count


def normalized_difficulty(
    graph: dict[str, Any], spec: RuleSpec, fitting_count: int = 1
) -> str:
    length = graph_length(graph)
    branches = count_branches(graph)
    if spec.difficulty == "transfer":
        return "transfer"
    if (
        spec.prompt_style == "symbol_sequence"
        or branches > 0
        and length >= 3
        or length >= 3
    ):
        return "hard"
    if spec.prompt_style.startswith("symbol") and length >= 2:
        return "hard"
    if length == 2 or branches == 1 or fitting_count > 3:
        return "medium"
    return "easy"


def difficulty_rank(difficulty: str) -> int:
    return {"easy": 1, "medium": 2, "hard": 3, "transfer": 4}[difficulty]


def predicate_label(step: dict[str, Any]) -> str:
    predicate = step["predicate"]
    params = step.get("params", {})
    if predicate == "odd":
        return "x is odd"
    if predicate == "even":
        return "x is even"
    if predicate == "nonnegative":
        return "x is nonnegative"
    if predicate == "digit_length":
        return f"x has at least {params['min_len']} digits"
    if predicate == "a_gt_b":
        return "a is greater than b"
    if predicate == "same_digit_length":
        return "a and b have the same digit length"
    if predicate == "a_even":
        return "a is even"
    return predicate.replace("_", " ")


def step_label(step: dict[str, Any]) -> str:
    kind = step["kind"]
    params = step.get("params", {})
    if kind in {"unary", "binary", "map_pair"}:
        bits = [step["op"].replace("_", " ")]
        if params:
            bits.append(", ".join(f"{k}={v}" for k, v in sorted(params.items())))
        if kind == "map_pair":
            return "apply " + " ".join(bits) + " to each input"
        return " ".join(bits)
    if kind == "branch":
        return (
            f"if {predicate_label(step)} then {graph_label({'input_arity': 1, 'steps': step['true_steps']})}; "
            f"otherwise {graph_label({'input_arity': 1, 'steps': step['false_steps']})}"
        )
    if kind == "concat":
        return "concatenate intermediate values"
    return kind


def graph_label(graph: dict[str, Any]) -> str:
    return " -> ".join(step_label(s) for s in graph["steps"])


def format_value(value: Value) -> str:
    if isinstance(value, tuple):
        return f"({value[0]}, {value[1]})"
    return str(value)


def format_input(value: Value, spec: RuleSpec) -> str:
    if spec.prompt_style == "symbol_unary":
        return f"{format_value(value)} {spec.symbols[0]}"
    if spec.prompt_style == "symbol_binary":
        assert isinstance(value, tuple)
        return f"{value[0]} {spec.symbols[0]} {value[1]}"
    if spec.prompt_style == "symbol_sequence":
        return f"{format_value(value)} {' '.join(spec.symbols)}"
    return format_value(value)


def parse_boxed_answer(completion: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^}]*)\}", completion)
    if not matches:
        return None
    return matches[-1].strip()


def primitive_step(op: str, rng: random.Random, *, split: str) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if op == "affine":
        params = {"a": rng.choice([2, 3, 4, 5, -2]), "b": rng.choice([-7, -3, 1, 4, 9])}
        if split == "validation":
            params["b"] = rng.choice([11, -9, 13])
    elif op == "square_offset":
        params = {"b": rng.choice([-5, -2, 3, 7] if split == "train" else [9, -8, 12])}
    elif op in {"left_shift", "right_shift"}:
        params = {"shift": rng.choice([1, 2] if split == "train" else [3])}
    elif op == "mask_bits":
        params = {"mask": rng.choice([3, 5, 7, 15] if split == "train" else [11, 13])}
    elif op == "count_set_bits":
        params = {"width": rng.choice([5, 6, 8])}
    elif op == "reverse_bits":
        params = {"width": rng.choice([4, 5, 6] if split == "train" else [7])}
    kind = "unary" if op in UNARY_OPS else "binary"
    return {"kind": kind, "op": op, "params": params}


def make_plain_primitive(rng: random.Random, family: str, split: str) -> RuleSpec:
    if family == "arithmetic":
        op = rng.choice(ARITHMETIC_UNARY + ARITHMETIC_BINARY)
    elif family == "digit_wise":
        op = rng.choice(DIGIT_UNARY + DIGIT_BINARY)
    elif family == "bit_style":
        op = rng.choice(BIT_UNARY + BIT_BINARY)
    else:
        op = rng.choice(UNARY_OPS + BINARY_OPS)
    step = primitive_step(op, rng, split=split)
    graph = {"input_arity": 1 if step["kind"] == "unary" else 2, "steps": [step]}
    return RuleSpec(family=family, difficulty="easy", graph=graph, template=op)


def make_symbolic(rng: random.Random, difficulty: str, split: str) -> RuleSpec:
    heldout = split == "validation" and rng.random() < 0.55
    symbol_choices = (
        HELDOUT_SYMBOLS
        if heldout
        else [s for s in SYMBOL_POOL if s not in HELDOUT_SYMBOLS]
    )
    if difficulty in {"medium", "hard", "transfer"} and rng.random() < 0.45:
        op1 = rng.choice(DIGIT_UNARY + ["affine"])
        op2 = rng.choice(["digit_sum", "reverse_digits", "mask_bits"])
        s1, s2 = rng.sample(symbol_choices, 2)
        graph = {
            "input_arity": 1,
            "steps": [
                primitive_step(op1, rng, split=split),
                primitive_step(op2, rng, split=split),
            ],
        }
        return RuleSpec(
            family="symbolic_mapping",
            difficulty=difficulty,
            graph=graph,
            template=f"symbol_sequence_{op1}_{op2}",
            prompt_style="symbol_sequence",
            symbols=(s1, s2),
        )
    if rng.random() < 0.5:
        op = rng.choice(ARITHMETIC_UNARY + DIGIT_UNARY)
        symbol = rng.choice(symbol_choices)
        graph = {"input_arity": 1, "steps": [primitive_step(op, rng, split=split)]}
        return RuleSpec(
            family="symbolic_mapping",
            difficulty=difficulty,
            graph=graph,
            template=f"symbol_unary_{op}",
            prompt_style="symbol_unary",
            symbols=(symbol,),
        )
    op = rng.choice(ARITHMETIC_BINARY)
    symbol = rng.choice(symbol_choices)
    graph = {"input_arity": 2, "steps": [primitive_step(op, rng, split=split)]}
    return RuleSpec(
        family="symbolic_mapping",
        difficulty=difficulty,
        graph=graph,
        template=f"symbol_binary_{op}",
        prompt_style="symbol_binary",
        symbols=(symbol,),
    )


def make_conditional(rng: random.Random, difficulty: str, split: str) -> RuleSpec:
    post_steps: list[dict[str, Any]] = []
    if rng.random() < 0.7:
        predicate = rng.choice(["odd", "nonnegative", "digit_length"])
        params = {"min_len": rng.choice([2, 3])} if predicate == "digit_length" else {}
        true_op = rng.choice(["affine", "reverse_digits", "digit_sum", "left_shift"])
        false_op = rng.choice(
            ["square_offset", "swap_digits", "digit_product", "right_shift"]
        )
        graph = {
            "input_arity": 1,
            "steps": [
                {
                    "kind": "branch",
                    "predicate": predicate,
                    "params": params,
                    "true_steps": [primitive_step(true_op, rng, split=split)],
                    "false_steps": [primitive_step(false_op, rng, split=split)],
                }
            ],
        }
        template = f"conditional_{predicate}_{true_op}_{false_op}"
    else:
        predicate = rng.choice(["a_gt_b", "same_digit_length"])
        true_op = rng.choice(["add", "multiply", "xor"])
        false_op = rng.choice(["abs_diff", "mod", "or"])
        graph = {
            "input_arity": 2,
            "steps": [
                {
                    "kind": "branch",
                    "predicate": predicate,
                    "params": {},
                    "true_steps": [primitive_step(true_op, rng, split=split)],
                    "false_steps": [primitive_step(false_op, rng, split=split)],
                }
            ],
        }
        template = f"conditional_{predicate}_{true_op}_{false_op}"
    if difficulty == "hard":
        post_steps = [
            primitive_step(rng.choice(["affine", "digit_sum"]), rng, split=split)
        ]
        graph["steps"].extend(post_steps)
        template = f"{template}_then_{post_steps[0]['op']}"
    return RuleSpec(
        family="conditional",
        difficulty=difficulty,
        graph=graph,
        template=template,
    )


def make_composition(
    rng: random.Random,
    difficulty: str,
    split: str,
    template_override: str | None = None,
) -> RuleSpec:
    validation_transfer = split == "validation" and difficulty == "transfer"
    if template_override is not None:
        template = template_override
    elif validation_transfer:
        template = rng.choice(sorted(VALIDATION_HELDOUT_TEMPLATES))
    elif difficulty == "medium":
        template = rng.choice(
            ["digit_sum_then_affine", "xor_then_mask", "reverse_then_square"]
        )
    elif split == "train":
        template = rng.choice(
            [
                "digit_sum_affine_offset",
                "xor_then_mask",
                "reverse_then_square",
            ]
        )
    else:
        template = rng.choice(
            [
                "digit_sum_affine_offset",
                "xor_then_mask",
                "reverse_then_square",
            ]
        )

    if template == "reverse_multiply_reverse":
        graph = {
            "input_arity": 2,
            "steps": [
                {"kind": "map_pair", "op": "reverse_digits", "params": {}},
                {"kind": "binary", "op": "multiply", "params": {}},
                {"kind": "unary", "op": "reverse_digits", "params": {}},
            ],
        }
    elif template == "xor_mask_count":
        graph = {
            "input_arity": 2,
            "steps": [
                {"kind": "binary", "op": "xor", "params": {}},
                primitive_step("mask_bits", rng, split=split),
                primitive_step("count_set_bits", rng, split=split),
            ],
        }
    elif template == "digit_sum_affine_offset":
        graph = {
            "input_arity": 1,
            "steps": [
                {"kind": "unary", "op": "digit_sum", "params": {}},
                primitive_step("affine", rng, split=split),
                {
                    "kind": "unary",
                    "op": "affine",
                    "params": {"a": 1, "b": rng.choice([3, 6, -4])},
                },
            ],
        }
    elif template == "conditional_digit_concat":
        graph = {
            "input_arity": 1,
            "steps": [
                {
                    "kind": "branch",
                    "predicate": "odd",
                    "params": {},
                    "true_steps": [
                        {"kind": "unary", "op": "reverse_digits", "params": {}}
                    ],
                    "false_steps": [{"kind": "unary", "op": "digit_sum", "params": {}}],
                },
                {
                    "kind": "concat",
                    "parts": ["current", "|", "op:digit_product"],
                    "params": {},
                },
            ],
        }
    elif template == "xor_then_mask":
        graph = {
            "input_arity": 2,
            "steps": [
                {"kind": "binary", "op": "xor", "params": {}},
                primitive_step("mask_bits", rng, split=split),
            ],
        }
    elif template == "mask_then_left_shift":
        graph = {
            "input_arity": 1,
            "steps": [
                primitive_step("mask_bits", rng, split=split),
                primitive_step("left_shift", rng, split=split),
            ],
        }
    elif template == "mask_then_count":
        graph = {
            "input_arity": 1,
            "steps": [
                primitive_step("mask_bits", rng, split=split),
                primitive_step("count_set_bits", rng, split=split),
            ],
        }
    elif template == "multiply_then_digit_sum":
        graph = {
            "input_arity": 2,
            "steps": [
                {"kind": "binary", "op": "multiply", "params": {}},
                {"kind": "unary", "op": "digit_sum", "params": {}},
            ],
        }
    elif template == "digit_product_then_affine":
        graph = {
            "input_arity": 1,
            "steps": [
                {"kind": "unary", "op": "digit_product", "params": {}},
                primitive_step("affine", rng, split=split),
            ],
        }
    elif template == "reverse_then_square":
        graph = {
            "input_arity": 1,
            "steps": [
                {"kind": "unary", "op": "reverse_digits", "params": {}},
                primitive_step("square_offset", rng, split=split),
            ],
        }
    else:
        graph = {
            "input_arity": 1,
            "steps": [
                {"kind": "unary", "op": "digit_sum", "params": {}},
                primitive_step("affine", rng, split=split),
            ],
        }
    return RuleSpec(
        family="composition",
        difficulty=difficulty,
        graph=graph,
        template=template,
    )


def make_medium_composition(rng: random.Random, family: str, split: str) -> RuleSpec:
    if family in {"composition", "conditional"}:
        return make_composition(rng, "medium", split)
    if family == "symbolic_mapping":
        return make_symbolic(rng, "medium", split)
    if rng.random() < 0.5:
        first = rng.choice(DIGIT_UNARY + BIT_UNARY)
        second = rng.choice(ARITHMETIC_UNARY + DIGIT_UNARY + BIT_UNARY)
        graph = {
            "input_arity": 1,
            "steps": [
                primitive_step(first, rng, split=split),
                primitive_step(second, rng, split=split),
            ],
        }
        template = f"{first}_then_{second}"
    else:
        first = rng.choice(BINARY_OPS)
        second = rng.choice(ARITHMETIC_UNARY + BIT_UNARY + DIGIT_UNARY)
        graph = {
            "input_arity": 2,
            "steps": [
                primitive_step(first, rng, split=split),
                primitive_step(second, rng, split=split),
            ],
        }
        template = f"{first}_then_{second}"
    return RuleSpec(family=family, difficulty="medium", graph=graph, template=template)


def make_hard_family(
    rng: random.Random, family: str, difficulty: str, split: str
) -> RuleSpec:
    if family == "arithmetic":
        first = rng.choice(["add", "multiply", "abs_diff"])
        second = rng.choice(["affine", "square_offset"])
        third = rng.choice(["affine", "digit_sum"])
        graph = {
            "input_arity": 2,
            "steps": [
                primitive_step(first, rng, split=split),
                primitive_step(second, rng, split=split),
                primitive_step(third, rng, split=split),
            ],
        }
    elif family == "digit_wise":
        graph = {
            "input_arity": 1,
            "steps": [
                primitive_step(
                    rng.choice(["reverse_digits", "swap_digits"]), rng, split=split
                ),
                primitive_step(
                    rng.choice(["digit_sum", "digit_product"]), rng, split=split
                ),
                primitive_step("affine", rng, split=split),
            ],
        }
    elif family == "bit_style":
        first = rng.choice(["xor", "and", "or"])
        graph = {
            "input_arity": 2,
            "steps": [
                primitive_step(first, rng, split=split),
                primitive_step("mask_bits", rng, split=split),
                primitive_step(
                    rng.choice(["left_shift", "right_shift", "count_set_bits"]),
                    rng,
                    split=split,
                ),
            ],
        }
    else:
        return make_composition(rng, difficulty, split)
    template = "_then_".join(step["op"] for step in graph["steps"] if "op" in step)
    return RuleSpec(
        family=family, difficulty=difficulty, graph=graph, template=template
    )


def make_rule_spec(
    rng: random.Random, family: str, difficulty: str, split: str
) -> RuleSpec:
    if family == "symbolic_mapping":
        return make_symbolic(rng, difficulty, split)
    if family == "conditional":
        return make_conditional(rng, difficulty, split)
    if family == "composition":
        return make_composition(rng, difficulty, split)
    if difficulty == "easy":
        return make_plain_primitive(rng, family, split)
    if difficulty == "medium":
        return make_medium_composition(rng, family, split)
    return make_hard_family(rng, family, difficulty, split)


def random_input(rng: random.Random, arity: int, family: str, split: str) -> Value:
    if family == "bit_style":
        lo, hi = (0, 127) if split == "train" else (64, 191)
    elif family == "digit_wise":
        lo, hi = (1000, 9876) if split == "train" else (12000, 54321)
    elif family == "conditional":
        lo, hi = (-45, 99) if split == "train" else (-90, 150)
    else:
        lo, hi = (2, 98) if split == "train" else (101, 280)
    if arity == 1:
        return rng.randint(lo, hi)
    a = rng.randint(max(1, lo), hi)
    b = rng.randint(1, min(hi, max(2, abs(hi // 2))))
    return (a, b)


def branch_outcome(graph: dict[str, Any], value: Value) -> str | None:
    for step in graph["steps"]:
        if step["kind"] == "branch":
            return (
                "true"
                if predicate_matches(step["predicate"], value, step.get("params", {}))
                else "false"
            )
    return None


def branch_coverage_counts(
    graph: dict[str, Any], inputs: list[Value]
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for value in inputs:
        outcome = branch_outcome(graph, value)
        if outcome is not None:
            counts[outcome] += 1
    return dict(counts)


def output_entropy(outputs: list[str]) -> float:
    counts = Counter(outputs)
    total = len(outputs)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def too_many_identical_outputs(outputs: list[str]) -> bool:
    if not outputs:
        return True
    most_common = Counter(outputs).most_common(1)[0][1]
    return most_common > max(2, math.ceil(len(outputs) * 0.5))


def is_query_trivial(
    query_input: Value,
    query_output: str,
    demo_inputs: list[Value],
    demo_outputs: list[str],
) -> bool:
    return (
        format_value(query_input) in {format_value(value) for value in demo_inputs}
        or query_output in demo_outputs
        and len(set(demo_outputs)) <= 2
    )


def choose_informative_subset(
    spec: RuleSpec, pool: list[Value], rng: random.Random
) -> list[Value]:
    target_count = rng.randint(4, 7)
    if any(step["kind"] == "branch" for step in spec.graph["steps"]):
        true_values = [
            value for value in pool if branch_outcome(spec.graph, value) == "true"
        ]
        false_values = [
            value for value in pool if branch_outcome(spec.graph, value) == "false"
        ]
        if len(true_values) < 2 or len(false_values) < 2:
            raise ValueError("branch_coverage")
        rng.shuffle(true_values)
        rng.shuffle(false_values)
        selected = true_values[:2] + false_values[:2]
    else:
        selected = []

    remaining = [value for value in pool if value not in selected]
    while len(selected) < target_count and remaining:
        best = max(
            remaining,
            key=lambda value: (
                len({execute_rule_graph(spec.graph, x) for x in selected + [value]}),
                output_entropy(
                    [execute_rule_graph(spec.graph, x) for x in selected + [value]]
                ),
                stable_id(format_value(value)),
            ),
        )
        selected.append(best)
        remaining.remove(best)
    rng.shuffle(selected)
    return selected


def sample_io(
    spec: RuleSpec, rng: random.Random, split: str
) -> tuple[list[Value], Value, list[str], str]:
    pool: list[Value] = []
    seen: set[str] = set()
    attempts = 0
    while len(pool) < 36 and attempts < 500:
        attempts += 1
        value = random_input(rng, spec.input_arity, spec.family, split)
        key = format_value(value)
        if key in seen:
            continue
        try:
            out = execute_rule_graph(spec.graph, value)
        except Exception:
            continue
        if len(out) > 32:
            continue
        seen.add(key)
        pool.append(value)
    if len(pool) < 10:
        raise ValueError("could not sample stable inputs")
    demo_inputs = choose_informative_subset(spec, pool, rng)
    remaining = [value for value in pool if value not in demo_inputs]
    if not remaining:
        raise ValueError("could not sample query")
    query_input = max(
        remaining,
        key=lambda value: (
            execute_rule_graph(spec.graph, value)
            not in {execute_rule_graph(spec.graph, x) for x in demo_inputs},
            stable_id(format_value(value)),
        ),
    )
    demo_outputs = [execute_rule_graph(spec.graph, x) for x in demo_inputs]
    query_output = execute_rule_graph(spec.graph, query_input)
    return demo_inputs, query_input, demo_outputs, query_output


def candidate_specs(spec: RuleSpec, split: str) -> list[RuleSpec]:
    rng = random.Random(stable_id(json.dumps(spec.graph, sort_keys=True) + split))
    out: list[RuleSpec] = [spec]

    families = sorted(
        set([spec.family, "arithmetic", "digit_wise", "bit_style", "composition"])
    )
    for family in families:
        for difficulty in ["easy", "medium", "hard"]:
            for _ in range(22):
                try:
                    cand = make_rule_spec(rng, family, difficulty, split)
                    simplified, reason = normalize_rule_graph(cand.graph)
                except Exception:
                    continue
                if reason.startswith("identity_collapse") or not simplified["steps"]:
                    continue
                if cand.input_arity == spec.input_arity:
                    out.append(
                        RuleSpec(
                            family=cand.family,
                            difficulty=normalized_difficulty(simplified, cand),
                            graph=simplified,
                            template=cand.template,
                            prompt_style=cand.prompt_style,
                            symbols=cand.symbols,
                        )
                    )

    if spec.input_arity == 1:
        for graph, template in [
            (
                {
                    "input_arity": 1,
                    "steps": [{"kind": "unary", "op": "digit_sum", "params": {}}],
                },
                "digit_sum",
            ),
            (
                {
                    "input_arity": 1,
                    "steps": [{"kind": "unary", "op": "reverse_digits", "params": {}}],
                },
                "reverse_digits",
            ),
            (
                {
                    "input_arity": 1,
                    "steps": [
                        {"kind": "unary", "op": "affine", "params": {"a": 2, "b": 0}}
                    ],
                },
                "double",
            ),
        ]:
            out.append(RuleSpec("arithmetic", "easy", graph, template))
    else:
        for op in ["add", "multiply", "abs_diff", "xor", "and", "or"]:
            out.append(
                RuleSpec(
                    "arithmetic",
                    "easy",
                    {
                        "input_arity": 2,
                        "steps": [{"kind": "binary", "op": op, "params": {}}],
                    },
                    op,
                )
            )

    unique: dict[str, RuleSpec] = {}
    for cand in out:
        try:
            simplified, reason = normalize_rule_graph(cand.graph)
        except Exception:
            continue
        if reason.startswith("identity_collapse") or not simplified["steps"]:
            continue
        key = canonical_graph_key(simplified)
        unique[key] = RuleSpec(
            cand.family,
            cand.difficulty,
            simplified,
            cand.template,
            cand.prompt_style,
            cand.symbols,
        )
    return list(unique.values())


def fitting_candidates(
    spec: RuleSpec,
    demo_inputs: list[Value],
    demo_outputs: list[str],
    split: str,
) -> list[CandidateRule]:
    fitting: dict[str, CandidateRule] = {}
    for cand in candidate_specs(spec, split):
        try:
            outputs = [execute_rule_graph(cand.graph, x) for x in demo_inputs]
        except Exception:
            continue
        if outputs == demo_outputs:
            fitting[canonical_graph_key(cand.graph)] = CandidateRule(
                graph_label(cand.graph), cand.graph
            )
    return list(fitting.values())


def check_ambiguity(
    spec: RuleSpec,
    demo_inputs: list[Value],
    demo_outputs: list[str],
    query_input: Value,
    query_output: str,
    split: str,
) -> AmbiguityCheck:
    fitting = fitting_candidates(spec, demo_inputs, demo_outputs, split)
    query_answers: set[str] = set()
    for cand in fitting:
        try:
            query_answers.add(execute_rule_graph(cand.graph, query_input))
        except Exception:
            continue
    minimal = min((graph_length(cand.graph) for cand in fitting), default=999)
    minimal_fitting = [cand for cand in fitting if graph_length(cand.graph) == minimal]
    ambiguous = len(query_answers) > 1 or (
        split == "train" and len(minimal_fitting) != 1
    )
    reason = ""
    if len(query_answers) > 1:
        reason = "fitting_graphs_disagree_on_query"
    elif split == "train" and len(minimal_fitting) != 1:
        reason = "training_requires_one_minimal_graph"
    return AmbiguityCheck(
        ambiguous=ambiguous,
        reason=reason,
        fitting_graphs=fitting,
        fitting_summaries=[cand.label for cand in fitting[:8]],
        average_fitting_count=float(len(fitting)),
    )


def is_ambiguous(
    spec: RuleSpec,
    demo_inputs: list[Value],
    demo_outputs: list[str],
    query_input: Value,
    query_output: str,
    split: str,
) -> bool:
    return check_ambiguity(
        spec, demo_inputs, demo_outputs, query_input, query_output, split
    ).ambiguous


def build_prompt(
    spec: RuleSpec,
    demo_inputs: list[Value],
    demo_outputs: list[str],
    query_input: Value,
) -> str:
    lines = [
        "Infer the hidden deterministic rule from the demonstrations.",
        "Use the examples to propose rules, test them, reject inconsistent ones, and answer the query.",
    ]
    if spec.prompt_style.startswith("symbol"):
        lines.append(
            "Opaque symbols may stand for operations; infer their meaning from the examples."
        )
    lines.append("")
    lines.append("Demonstrations:")
    for i, (inp, out) in enumerate(zip(demo_inputs, demo_outputs, strict=True), 1):
        lines.append(f"{i}. {format_input(inp, spec)} -> {out}")
    lines.append("")
    lines.append("Query:")
    lines.append(f"{format_input(query_input, spec)} -> ?")
    return "\n".join(lines)


def step_calculation(step: dict[str, Any], before: Value, after: Value) -> str:
    op = step.get("op", step["kind"])
    if step["kind"] == "binary" and isinstance(before, tuple):
        a, b = before
        symbols = {
            "add": "+",
            "multiply": "*",
            "abs_diff": "abs diff",
            "mod": "mod",
            "xor": "xor",
            "and": "and",
            "or": "or",
        }
        symbol = symbols.get(op, op)
        if symbol == "abs diff":
            return f"|{a} - {b}| = {after}"
        return f"{a} {symbol} {b} = {after}"
    if step["kind"] == "unary" and isinstance(before, int):
        if op == "affine":
            params = step.get("params", {})
            return f"{params['a']}*{before} + {params['b']} = {after}"
        if op == "square_offset":
            return f"{before}^2 + {step.get('params', {})['b']} = {after}"
        if op in {"left_shift", "right_shift"}:
            direction = "<<" if op == "left_shift" else ">>"
            return f"{before} {direction} {step.get('params', {})['shift']} = {after}"
        if op == "mask_bits":
            return f"{before} & {step.get('params', {})['mask']} = {after}"
        return f"{op.replace('_', ' ')}({before}) = {after}"
    if step["kind"] == "map_pair" and isinstance(before, tuple):
        return f"{op.replace('_', ' ')} each input: {before} -> {after}"
    return f"{step_label(step)} gives {after}"


def evaluation_steps(graph: dict[str, Any], value: Value) -> list[str]:
    current = value
    lines: list[str] = []
    for step in graph["steps"]:
        if step["kind"] == "branch":
            outcome = predicate_matches(
                step["predicate"], current, step.get("params", {})
            )
            branch_steps = step["true_steps"] if outcome else step["false_steps"]
            lines.append(
                f"{format_value(current)}: {predicate_label(step)} is {outcome}; use {graph_label({'input_arity': graph['input_arity'], 'steps': branch_steps})}"
            )
            nested = evaluation_steps(
                {"input_arity": graph["input_arity"], "steps": branch_steps}, current
            )
            lines.extend(nested)
            current = execute_steps(current, branch_steps)
            continue
        before = current
        if step["kind"] == "concat":
            after = execute_steps(current, [step])
        else:
            after = execute_steps(current, [step])
        lines.append(step_calculation(step, before, after))
        current = after
    return lines


def execute_one_stage(
    step: dict[str, Any], current: Value, graph: dict[str, Any]
) -> Value:
    if step["kind"] == "branch":
        branch_steps = (
            step["true_steps"]
            if predicate_matches(step["predicate"], current, step.get("params", {}))
            else step["false_steps"]
        )
        return execute_steps(current, branch_steps)
    return execute_steps(current, [step])


def query_stage_activation(graph: dict[str, Any], value: Value) -> list[dict[str, Any]]:
    current = value
    activations: list[dict[str, Any]] = []
    for index, step in enumerate(graph["steps"]):
        before = current
        after = execute_one_stage(step, current, graph)
        active = format_value(before) != format_value(after)
        entry: dict[str, Any] = {
            "stage_index": index,
            "stage": step_label(step),
            "input": format_value(before),
            "output": format_value(after),
            "active": active,
        }
        if step["kind"] == "branch":
            outcome = predicate_matches(
                step["predicate"], before, step.get("params", {})
            )
            entry["branch_taken"] = "true" if outcome else "false"
        activations.append(entry)
        current = after
    return activations


def graph_without_stage_same_output(
    graph: dict[str, Any], value: Value, expected: str
) -> bool:
    if len(graph["steps"]) <= 1:
        return False
    for index in range(len(graph["steps"])):
        reduced = {
            "input_arity": graph["input_arity"],
            "steps": graph["steps"][:index] + graph["steps"][index + 1 :],
        }
        if not reduced["steps"]:
            continue
        try:
            if execute_rule_graph(reduced, value) == expected:
                return True
        except Exception:
            continue
    return False


def failing_counterexample(
    candidate: CandidateRule, demo_inputs: list[Value], demo_outputs: list[str]
) -> str | None:
    for value, expected in zip(demo_inputs, demo_outputs, strict=True):
        try:
            predicted = execute_rule_graph(candidate.graph, value)
        except Exception:
            predicted = "<invalid>"
        if predicted != expected:
            return f"{format_value(value)} would map to {predicted}, but the demonstration output is {expected}"
    return None


def mutate_step_options(step: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    kind = step["kind"]
    if kind in {"unary", "map_pair"}:
        op = step["op"]
        replacements = [
            "reverse_digits",
            "swap_digits",
            "digit_sum",
            "digit_product",
            "affine",
            "mask_bits",
            "count_set_bits",
        ]
        for repl in replacements:
            if repl != op:
                params: dict[str, Any] = {}
                if repl == "affine":
                    params = {"a": 2, "b": 1}
                elif repl == "mask_bits":
                    params = {"mask": 7}
                elif repl == "count_set_bits":
                    params = {"width": 8}
                out.append({"kind": kind, "op": repl, "params": params})
        if op == "affine":
            params = dict(step.get("params", {}))
            params["b"] = params.get("b", 0) + 1
            out.append({"kind": kind, "op": op, "params": params})
        if op == "mask_bits":
            params = dict(step.get("params", {}))
            params["mask"] = max(1, params.get("mask", 7) ^ 3)
            out.append({"kind": kind, "op": op, "params": params})
    elif kind == "binary":
        for repl in ["add", "multiply", "abs_diff", "mod", "xor", "and", "or"]:
            if repl != step["op"]:
                out.append({"kind": "binary", "op": repl, "params": {}})
    elif kind == "branch":
        predicates = [
            "odd",
            "nonnegative",
            "digit_length",
            "a_gt_b",
            "same_digit_length",
        ]
        for predicate in predicates:
            if predicate != step["predicate"]:
                params = {"min_len": 2} if predicate == "digit_length" else {}
                out.append({**deepcopy(step), "predicate": predicate, "params": params})
        swapped = deepcopy(step)
        swapped["true_steps"], swapped["false_steps"] = (
            swapped["false_steps"],
            swapped["true_steps"],
        )
        out.append(swapped)
    return out


def near_miss_specs(spec: RuleSpec) -> list[RuleSpec]:
    out: list[RuleSpec] = []
    for index, step in enumerate(spec.graph["steps"]):
        for replacement in mutate_step_options(step):
            graph = deepcopy(spec.graph)
            graph["steps"][index] = replacement
            try:
                simplified, reason = normalize_rule_graph(graph)
            except Exception:
                continue
            if reason.startswith(("identity_collapse", "redundant_repeated")):
                continue
            if graph_length(simplified) == 0:
                continue
            if abs(graph_length(simplified) - graph_length(spec.graph)) <= 1:
                out.append(
                    RuleSpec(
                        spec.family,
                        spec.difficulty,
                        simplified,
                        f"near_miss_{spec.template}",
                        spec.prompt_style,
                        spec.symbols,
                    )
                )
    if len(spec.graph["steps"]) >= 2:
        for index in range(len(spec.graph["steps"]) - 1):
            graph = deepcopy(spec.graph)
            graph["steps"][index], graph["steps"][index + 1] = (
                graph["steps"][index + 1],
                graph["steps"][index],
            )
            try:
                simplified, reason = normalize_rule_graph(graph)
            except Exception:
                continue
            if not reason.startswith(("identity_collapse", "redundant_repeated")):
                out.append(
                    RuleSpec(
                        spec.family,
                        spec.difficulty,
                        simplified,
                        f"reordered_{spec.template}",
                        spec.prompt_style,
                        spec.symbols,
                    )
                )
    unique: dict[str, RuleSpec] = {}
    for cand in out:
        if cand.input_arity == spec.input_arity:
            unique[canonical_graph_key(cand.graph)] = cand
    return list(unique.values())


def trace_candidates(
    spec: RuleSpec,
    demo_inputs: list[Value],
    demo_outputs: list[str],
    split: str,
    rng: random.Random,
) -> CandidatePresentation | None:
    target_key = canonical_graph_key(spec.graph)
    distractors: list[CandidateRule] = []
    near = near_miss_specs(spec)
    rng.shuffle(near)
    fallback = candidate_specs(spec, split)
    rng.shuffle(fallback)
    for cand in near + fallback:
        key = canonical_graph_key(cand.graph)
        if key == target_key:
            continue
        is_near = (
            cand in near
            or abs(graph_length(cand.graph) - graph_length(spec.graph)) <= 1
        )
        rule = CandidateRule(graph_label(cand.graph), cand.graph, near_miss=is_near)
        if failing_counterexample(rule, demo_inputs, demo_outputs):
            if canonical_graph_key(rule.graph) not in {
                canonical_graph_key(existing.graph) for existing in distractors
            }:
                distractors.append(rule)
        if len(distractors) >= 4:
            break
    if not distractors:
        return None
    target_count = rng.randint(2, 5)
    selected = distractors[: max(1, target_count - 1)]
    if graph_length(spec.graph) > 1 and not any(c.near_miss for c in selected):
        return None
    candidates = selected + [
        CandidateRule(graph_label(spec.graph), spec.graph, near_miss=True)
    ]
    rng.shuffle(candidates)
    correct_position = next(
        index
        for index, candidate in enumerate(candidates, 1)
        if canonical_graph_key(candidate.graph) == target_key
    )
    return CandidatePresentation(
        candidates=candidates,
        correct_position=correct_position,
        correct_label=graph_label(spec.graph),
    )


def build_completion(
    spec: RuleSpec,
    demo_inputs: list[Value],
    demo_outputs: list[str],
    query_input: Value,
    query_output: str,
    split: str = "train",
    presentation: CandidatePresentation | None = None,
    rng: random.Random | None = None,
) -> str:
    if presentation is None:
        presentation = trace_candidates(
            spec, demo_inputs, demo_outputs, split, rng or random.Random(0)
        )
    if presentation is None:
        raise ValueError("could not build candidate presentation")
    candidates = presentation.candidates
    lines = [
        "Observations:",
        f"- Outputs vary across {len(set(demo_outputs))} values, so a constant shortcut is not enough.",
        "- A rule must match every demonstration before it is used on the query.",
        "",
        "Candidate rules:",
    ]
    for index, candidate in enumerate(candidates, 1):
        lines.append(f"{index}. {candidate.label}.")
    lines.extend(["", "Testing:"])
    for index, candidate in enumerate(candidates, 1):
        if index == presentation.correct_position:
            lines.append(f"- Candidate {index} checks:")
            for value, expected in list(zip(demo_inputs, demo_outputs, strict=True))[
                :3
            ]:
                calc = "; ".join(evaluation_steps(candidate.graph, value)[-2:])
                lines.append(f"  - {format_value(value)}: {calc}; output {expected}.")
            lines.append("  - Matches every demonstration.")
            continue
        failure = failing_counterexample(candidate, demo_inputs, demo_outputs)
        if failure is None:
            failure = "fits these demonstrations but is not minimal"
        lines.append(f"- Candidate {index} fails: {failure}.")
    lines.extend(["", "Apply:"])
    for calc in evaluation_steps(spec.graph, query_input):
        lines.append(f"- {calc}.")
    lines.append(
        f"- Therefore {format_input(query_input, spec)} maps to {query_output}."
    )
    lines.extend(["", "Verify:"])
    verify_lines = evaluation_steps(spec.graph, query_input)
    if verify_lines:
        lines.append(f"- Independent stage check: {'; '.join(verify_lines[-2:])}.")
    lines.append(f"- The boxed answer is {query_output}.")
    lines.extend(["", f"\\boxed{{{query_output}}}"])
    return "\n".join(lines)


def validate_example(example: Example) -> str | None:
    metadata = example.metadata
    boxed = parse_boxed_answer(example.completion)
    if boxed is None:
        return "missing_boxed_answer"
    computed = execute_rule_graph(metadata["rule_graph"], metadata["query_input"])
    if boxed != computed:
        return "boxed_answer_mismatch"
    if metadata["answer"] != computed:
        return "stored_answer_mismatch"
    if len(example.prompt) > DEFAULT_CONFIG["max_prompt_chars"]:
        return "prompt_too_long"
    if len(example.completion) > DEFAULT_CONFIG["max_completion_chars"]:
        return "completion_too_long"
    return None


def graph_primitives(graph: dict[str, Any]) -> set[str]:
    primitives: set[str] = set()

    def visit_steps(steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if "op" in step:
                primitives.add(step["op"])
            if step["kind"] == "branch":
                visit_steps(step["true_steps"])
                visit_steps(step["false_steps"])
            if step["kind"] == "concat":
                for part in step.get("parts", []):
                    if isinstance(part, str) and part.startswith("op:"):
                        primitives.add(part[3:])

    visit_steps(graph["steps"])
    return primitives


def has_single_primitive_graph(example: Example, primitive: str) -> bool:
    graph = example.metadata["rule_graph"]
    return len(graph["steps"]) == 1 and graph_primitives(graph) == {primitive}


def has_other_composition(
    example: Example, primitive: str, held_out_templates: set[str]
) -> bool:
    metadata = example.metadata
    graph = metadata["rule_graph"]
    return (
        metadata["rule_family"] == "composition"
        and metadata["template"] not in held_out_templates
        and len(graph["steps"]) >= 2
        and primitive in graph_primitives(graph)
    )


def transfer_primitive_coverage(
    train: list[Example], validation: list[Example]
) -> dict[str, list[str]]:
    transfer_primitives: set[str] = set()
    for example in validation:
        if example.metadata["difficulty"] == "transfer":
            transfer_primitives.update(graph_primitives(example.metadata["rule_graph"]))

    missing_individual = sorted(
        primitive
        for primitive in transfer_primitives
        if not any(has_single_primitive_graph(example, primitive) for example in train)
    )
    missing_composition = sorted(
        primitive
        for primitive in transfer_primitives
        if not any(
            has_other_composition(example, primitive, VALIDATION_HELDOUT_TEMPLATES)
            for example in train
        )
    )
    return {
        "transfer_primitives": sorted(transfer_primitives),
        "missing_individual": missing_individual,
        "missing_composition": missing_composition,
    }


def coverage_rule_specs() -> list[RuleSpec]:
    single_specs = [
        RuleSpec(
            family="bit_style",
            difficulty="easy",
            graph={
                "input_arity": 2,
                "steps": [{"kind": "binary", "op": "xor", "params": {}}],
            },
            template="xor",
        ),
        RuleSpec(
            family="bit_style",
            difficulty="easy",
            graph={
                "input_arity": 1,
                "steps": [{"kind": "unary", "op": "mask_bits", "params": {"mask": 7}}],
            },
            template="mask_bits",
        ),
        RuleSpec(
            family="bit_style",
            difficulty="easy",
            graph={
                "input_arity": 1,
                "steps": [
                    {"kind": "unary", "op": "count_set_bits", "params": {"width": 8}}
                ],
            },
            template="count_set_bits",
        ),
        RuleSpec(
            family="digit_wise",
            difficulty="easy",
            graph={
                "input_arity": 1,
                "steps": [{"kind": "unary", "op": "reverse_digits", "params": {}}],
            },
            template="reverse_digits",
        ),
        RuleSpec(
            family="arithmetic",
            difficulty="easy",
            graph={
                "input_arity": 2,
                "steps": [{"kind": "binary", "op": "multiply", "params": {}}],
            },
            template="multiply",
        ),
        RuleSpec(
            family="digit_wise",
            difficulty="easy",
            graph={
                "input_arity": 1,
                "steps": [{"kind": "unary", "op": "digit_sum", "params": {}}],
            },
            template="digit_sum",
        ),
        RuleSpec(
            family="digit_wise",
            difficulty="easy",
            graph={
                "input_arity": 1,
                "steps": [{"kind": "unary", "op": "digit_product", "params": {}}],
            },
            template="digit_product",
        ),
    ]
    composition_specs = [
        ("xor_then_mask", 11),
        ("mask_then_count", 12),
        ("reverse_then_square", 13),
        ("multiply_then_digit_sum", 14),
        ("digit_product_then_affine", 15),
    ]
    rng = random.Random(20260603)
    out = list(single_specs)
    for template, offset in composition_specs:
        local_rng = random.Random(rng.randint(1, 10_000_000) + offset)
        out.append(
            make_composition(local_rng, "medium", "train", template_override=template)
        )
    return out


def validation_transfer_specs() -> list[RuleSpec]:
    specs: list[RuleSpec] = []
    for index, template in enumerate(sorted(VALIDATION_HELDOUT_TEMPLATES)):
        rng = random.Random(20260603 + index)
        specs.append(
            make_composition(rng, "transfer", "validation", template_override=template)
        )
    return specs


def make_example(
    spec: RuleSpec, rng: random.Random, split: str, seen_prompts: set[str]
) -> tuple[Example | None, str | None]:
    original_graph = deepcopy(spec.graph)
    simplified_graph, simplification_reason = normalize_rule_graph(original_graph)
    if simplification_reason.startswith("identity_collapse"):
        return None, "identity_collapse"
    if simplification_reason.startswith("redundant_repeated"):
        return None, "normalization_redundant"
    if simplification_reason == "removed_noop" or graph_length(
        simplified_graph
    ) < graph_length(original_graph):
        return None, "normalization_shorter_equivalent"
    spec = RuleSpec(
        family=spec.family,
        difficulty=spec.difficulty,
        graph=simplified_graph,
        template=spec.template,
        prompt_style=spec.prompt_style,
        symbols=spec.symbols,
    )
    recalculated = normalized_difficulty(spec.graph, spec)
    if spec.difficulty != "transfer" and recalculated != spec.difficulty:
        return None, "normalized_difficulty_mismatch"
    try:
        demo_inputs, query_input, demo_outputs, query_output = sample_io(
            spec, rng, split
        )
    except ValueError:
        return None, "input_sampling_failed"
    if too_many_identical_outputs(demo_outputs) or output_entropy(demo_outputs) < 1.2:
        return None, "low_output_entropy"
    if is_query_trivial(query_input, query_output, demo_inputs, demo_outputs):
        return None, "query_trivial"
    branch_counts = branch_coverage_counts(spec.graph, demo_inputs)
    if branch_counts and (
        branch_counts.get("true", 0) < 2 or branch_counts.get("false", 0) < 2
    ):
        return None, "branch_coverage"
    ambiguity = check_ambiguity(
        spec, demo_inputs, demo_outputs, query_input, query_output, split
    )
    if ambiguity.ambiguous:
        return None, "ambiguous"
    if graph_length(spec.graph) > 1:
        primitive_fit = [
            cand
            for cand in ambiguity.fitting_graphs
            if graph_length(cand.graph) == 1
            and canonical_graph_key(cand.graph) != canonical_graph_key(spec.graph)
        ]
        if primitive_fit:
            return None, "shortcut"
        try:
            activation = query_stage_activation(spec.graph, query_input)
        except Exception:
            return None, "query_stage_activation_failed"
        if any(not stage["active"] for stage in activation):
            return None, "query_stage_noop"
        if graph_without_stage_same_output(spec.graph, query_input, query_output):
            return None, "query_stage_removable"
    else:
        activation = query_stage_activation(spec.graph, query_input)
    recalculated = normalized_difficulty(
        spec.graph, spec, len(ambiguity.fitting_graphs)
    )
    if spec.difficulty != "transfer" and recalculated != spec.difficulty:
        return None, "normalized_difficulty_mismatch"
    prompt = build_prompt(spec, demo_inputs, demo_outputs, query_input)
    prompt_hash = stable_id(prompt)
    if prompt_hash in seen_prompts:
        return None, "duplicate"
    presentation = trace_candidates(spec, demo_inputs, demo_outputs, split, rng)
    if presentation is None:
        return None, "distractor_quality"
    completion = build_completion(
        spec,
        demo_inputs,
        demo_outputs,
        query_input,
        query_output,
        split,
        presentation,
        rng,
    )
    metadata = {
        "category": CATEGORY,
        "split": split,
        "rule_family": spec.family,
        "requested_difficulty": spec.difficulty,
        "difficulty": recalculated,
        "template": spec.template,
        "prompt_style": spec.prompt_style,
        "symbols": list(spec.symbols),
        "rule_graph": spec.graph,
        "original_rule_graph": original_graph,
        "simplified_rule_graph": simplified_graph,
        "simplification_reason": simplification_reason,
        "rule_primitives": sorted(graph_primitives(spec.graph)),
        "rule_graph_label": graph_label(spec.graph),
        "normalized_graph_length": graph_length(spec.graph),
        "original_graph_length": graph_length(original_graph),
        "branch_coverage_counts": branch_counts,
        "query_stage_activation": activation,
        "ambiguity_reason": ambiguity.reason,
        "number_of_fitting_graphs": len(ambiguity.fitting_graphs),
        "fitting_graph_summaries": ambiguity.fitting_summaries,
        "candidate_count": len(presentation.candidates),
        "correct_candidate_position": presentation.correct_position,
        "candidate_rule_summaries": [
            candidate.label for candidate in presentation.candidates
        ],
        "demonstration_inputs": list(demo_inputs),
        "demonstration_outputs": demo_outputs,
        "query_input": query_input,
        "answer": query_output,
        "prompt_hash": prompt_hash,
    }
    eid = stable_id(f"{split}:{prompt}:{completion}")
    example = Example(eid, CATEGORY, prompt, completion, metadata)
    failure = validate_example(example)
    if failure:
        return None, failure
    seen_prompts.add(prompt_hash)
    return example, None


def target_counts(total: int, blend: dict[str, float]) -> Counter[str]:
    raw = {k: total * v / sum(blend.values()) for k, v in blend.items()}
    counts = Counter({k: int(math.floor(v)) for k, v in raw.items()})
    remainder = total - sum(counts.values())
    for key, _ in sorted(
        raw.items(), key=lambda item: item[1] - math.floor(item[1]), reverse=True
    )[:remainder]:
        counts[key] += 1
    return counts


def choose_under_target(
    rng: random.Random,
    counts: Counter[str],
    targets: Counter[str],
    blend: dict[str, float],
) -> str:
    remaining = {k: max(0, targets[k] - counts[k]) for k in targets}
    if sum(remaining.values()) > 0:
        return weighted_choice(rng, {k: v for k, v in remaining.items() if v > 0})
    return weighted_choice(rng, blend)


def generate_from_specs(
    specs: list[RuleSpec],
    count: int,
    rng: random.Random,
    split: str,
    seen_prompts: set[str],
    rejected: Counter[str],
) -> list[Example]:
    examples: list[Example] = []
    for spec in specs[:count]:
        example = None
        for _ in range(80):
            example, failure = make_example(spec, rng, split, seen_prompts)
            if failure:
                rejected[f"coverage_{failure}"] += 1
                continue
            break
        if example is None:
            raise RuntimeError(
                f"could not generate coverage example for {spec.template}"
            )
        examples.append(example)
    return examples


def generate_split(
    count: int,
    rng: random.Random,
    split: str,
    config: dict[str, Any],
    seen_prompts: set[str],
    rejected: Counter[str],
    *,
    seed_specs: list[RuleSpec] | None = None,
) -> list[Example]:
    examples: list[Example] = []
    if seed_specs:
        examples.extend(
            generate_from_specs(seed_specs, count, rng, split, seen_prompts, rejected)
        )

    difficulty_blend = dict(config["difficulty_blend"])
    if split == "train":
        difficulty_blend.pop("transfer", None)
    if not difficulty_blend:
        difficulty_blend = dict(DIFFICULTY_BLEND)
    family_targets = target_counts(count, config["family_blend"])
    difficulty_targets = target_counts(count, difficulty_blend)
    family_counts: Counter[str] = Counter(e.metadata["rule_family"] for e in examples)
    difficulty_counts: Counter[str] = Counter(
        e.metadata["difficulty"] for e in examples
    )
    max_attempts = max(1000, count * int(config.get("max_attempt_multiplier", 200)))
    attempts = 0
    failure_streak = 0
    while len(examples) < count and attempts < max_attempts:
        attempts += 1
        if failure_streak < 40:
            family = choose_under_target(
                rng, family_counts, family_targets, config["family_blend"]
            )
        else:
            family = weighted_choice(rng, config["family_blend"])
        difficulty = choose_under_target(
            rng, difficulty_counts, difficulty_targets, difficulty_blend
        )
        spec = make_rule_spec(rng, family, difficulty, split)
        example, failure = make_example(spec, rng, split, seen_prompts)
        if failure:
            rejected[failure] += 1
            failure_streak += 1
            continue
        assert example is not None
        examples.append(example)
        family_counts[example.metadata["rule_family"]] += 1
        difficulty_counts[example.metadata["difficulty"]] += 1
        failure_streak = 0
    if len(examples) < count:
        raise RuntimeError(
            f"only generated {len(examples)} / {count} {split} examples after {attempts} attempts"
        )
    return examples


def generate_validation_split(
    count: int,
    rng: random.Random,
    config: dict[str, Any],
    seen_prompts: set[str],
    rejected: Counter[str],
) -> list[Example]:
    if count <= 0:
        return []
    fraction = float(config.get("validation_transfer_fraction", 0.10))
    transfer_count = max(1, round(count * fraction)) if fraction > 0 else 0
    transfer_count = min(count, transfer_count)
    ordinary_count = count - transfer_count

    ordinary_config = dict(config)
    ordinary_config["difficulty_blend"] = dict(config["difficulty_blend"])
    ordinary_config["difficulty_blend"].pop("transfer", None)
    if not ordinary_config["difficulty_blend"]:
        ordinary_config["difficulty_blend"] = dict(DIFFICULTY_BLEND)
    ordinary = generate_split(
        ordinary_count, rng, "validation", ordinary_config, seen_prompts, rejected
    )

    transfer_config = dict(config)
    transfer_config["family_blend"] = {"composition": 1.0}
    transfer_config["difficulty_blend"] = {"transfer": 1.0}
    seed_specs = (
        validation_transfer_specs()
        if transfer_count >= len(VALIDATION_HELDOUT_TEMPLATES)
        else []
    )
    transfer = generate_split(
        transfer_count,
        rng,
        "validation",
        transfer_config,
        seen_prompts,
        rejected,
        seed_specs=seed_specs,
    )
    return ordinary + transfer


def leakage_report(train: list[Example], validation: list[Example]) -> dict[str, Any]:
    train_hashes = {e.metadata["prompt_hash"] for e in train}
    validation_hashes = {e.metadata["prompt_hash"] for e in validation}
    train_templates = {
        e.metadata["template"]
        for e in train
        if e.metadata["rule_family"] == "composition"
    }
    validation_transfer_templates = {
        e.metadata["template"]
        for e in validation
        if e.metadata["difficulty"] == "transfer"
        and e.metadata["rule_family"] == "composition"
    }
    leaked_prompts = sorted(train_hashes & validation_hashes)
    leaked_transfer_templates = sorted(train_templates & validation_transfer_templates)
    return {
        "prompt_hash_overlap": leaked_prompts,
        "validation_transfer_templates_seen_in_train": leaked_transfer_templates,
        "passed": not leaked_prompts and not leaked_transfer_templates,
    }


def generate_dataset(
    train_count: int = 4000,
    validation_count: int = 600,
    seed: int = 20260603,
    config: dict[str, Any] | None = None,
) -> GenerationResult:
    merged = dict(DEFAULT_CONFIG)
    if config:
        for key, value in config.items():
            if key in {"family_blend", "difficulty_blend"}:
                merged[key] = value
            elif isinstance(value, dict) and isinstance(merged.get(key), dict):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value
    merged["seed"] = seed
    merged["train_count"] = train_count
    merged["validation_count"] = validation_count

    rejected: Counter[str] = Counter()
    seen_prompts: set[str] = set()
    train_rng = random.Random(seed)
    validation_rng = random.Random(seed + 1)
    required_coverage_specs = coverage_rule_specs()
    seed_specs = (
        required_coverage_specs if train_count >= len(required_coverage_specs) else []
    )
    train = generate_split(
        train_count,
        train_rng,
        "train",
        merged,
        seen_prompts,
        rejected,
        seed_specs=seed_specs,
    )
    validation = generate_validation_split(
        validation_count, validation_rng, merged, seen_prompts, rejected
    )
    leak = leakage_report(train, validation)
    coverage = transfer_primitive_coverage(train, validation)
    if not leak["passed"]:
        rejected["leakage"] += len(leak["prompt_hash_overlap"]) + len(
            leak["validation_transfer_templates_seen_in_train"]
        )
        raise RuntimeError(f"train/validation leakage detected: {leak}")
    if seed_specs and (
        coverage["missing_individual"] or coverage["missing_composition"]
    ):
        raise RuntimeError(f"transfer primitive coverage missing: {coverage}")
    samples: dict[str, list[Example]] = defaultdict(list)
    for example in train + validation:
        family = example.metadata["rule_family"]
        if len(samples[family]) < 3:
            samples[family].append(example)
    return GenerationResult(
        train=train,
        validation=validation,
        rejected=rejected,
        samples=dict(samples),
        config=merged,
        attempted_rows=len(train) + len(validation) + sum(rejected.values()),
    )


def write_examples(examples: list[Example], out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for example in examples:
        path = out_dir / f"{example.id}.txt"
        path.write_text(
            f"[category]\n{example.category}\n[prompt]\n{example.prompt}\n[completion]\n{example.completion}\n"
        )
        (out_dir / f"{example.id}.json").write_text(
            json.dumps(example.metadata, indent=2, sort_keys=True) + "\n"
        )


def write_dataset(result: GenerationResult, output_root: Path = OUTPUT_ROOT) -> None:
    write_examples(result.train, output_root / "train")
    write_examples(result.validation, output_root / "validation")
    write_reports(result)


def count_metadata(examples: list[Example], key: str) -> Counter[str]:
    return Counter(str(e.metadata[key]) for e in examples)


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    index = (len(values) - 1) * pct / 100
    lo = math.floor(index)
    hi = math.ceil(index)
    if lo == hi:
        return float(values[lo])
    return values[lo] * (hi - index) + values[hi] * (index - lo)


def write_reports(result: GenerationResult, reports_dir: Path = REPORTS_DIR) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    all_examples = result.train + result.validation
    leakage = leakage_report(result.train, result.validation)
    coverage = transfer_primitive_coverage(result.train, result.validation)

    family_counts = count_metadata(all_examples, "rule_family")
    difficulty_counts = count_metadata(all_examples, "difficulty")
    prompt_lengths = [len(e.prompt) for e in all_examples]
    completion_lengths = [len(e.completion) for e in all_examples]
    token_lengths = [
        len((e.prompt + "\n" + e.completion).split()) for e in all_examples
    ]
    completion_token_lengths = [len(e.completion.split()) for e in all_examples]
    fitting_counts = [
        int(e.metadata.get("number_of_fitting_graphs", 0)) for e in all_examples
    ]
    normalized_lengths = Counter(
        int(e.metadata.get("normalized_graph_length", 0)) for e in all_examples
    )
    difficulty_before_after = Counter(
        (
            e.metadata.get("requested_difficulty", e.metadata["difficulty"]),
            e.metadata["difficulty"],
        )
        for e in all_examples
    )
    correct_positions = Counter(
        int(e.metadata.get("correct_candidate_position", 0)) for e in all_examples
    )
    average_trace_length = (
        mean(completion_token_lengths) if completion_token_lengths else 0
    )

    with (reports_dir / "rule_induction_category_counts.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["split", "rule_family", "difficulty", "count"])
        for split, examples in [
            ("train", result.train),
            ("validation", result.validation),
        ]:
            grouped: Counter[tuple[str, str]] = Counter(
                (e.metadata["rule_family"], e.metadata["difficulty"]) for e in examples
            )
            for (family, difficulty), count in sorted(grouped.items()):
                writer.writerow([split, family, difficulty, count])

    with (reports_dir / "rule_induction_rejections.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reason", "count"])
        for reason, count in sorted(result.rejected.items()):
            writer.writerow([reason, count])

    with (reports_dir / "rule_induction_samples.md").open("w") as f:
        for family in sorted(result.samples):
            f.write(f"## {family}\n\n")
            for example in result.samples[family]:
                f.write(f"### {example.id} ({example.metadata['difficulty']})\n\n")
                f.write("Prompt:\n\n")
                f.write("```text\n" + example.prompt + "\n```\n\n")
                f.write("Completion:\n\n")
                f.write("```text\n" + example.completion + "\n```\n\n")

    config_snapshot = json.dumps(result.config, indent=2, sort_keys=True)
    report = [
        "# Rule Induction Generation Report",
        "",
        f"Generated count: {len(all_examples)}",
        f"Total attempted rows: {result.attempted_rows}",
        f"Accepted rows: {len(all_examples)}",
        f"Train count: {len(result.train)}",
        f"Validation count: {len(result.validation)}",
        f"Validation transfer count: {sum(1 for e in result.validation if e.metadata['difficulty'] == 'transfer')}",
        f"Rejected count: {sum(result.rejected.values())}",
        f"Normalization rejection count: {sum(v for k, v in result.rejected.items() if k.startswith('normalization'))}",
        f"Identity-collapse rejection count: {result.rejected.get('identity_collapse', 0)}",
        f"Ambiguity rejection count: {result.rejected.get('ambiguous', 0)}",
        f"Low-output-entropy rejection count: {result.rejected.get('low_output_entropy', 0)}",
        f"Branch-coverage rejection count: {result.rejected.get('branch_coverage', 0) + result.rejected.get('coverage_branch_coverage', 0)}",
        f"Shortcut rejection count: {result.rejected.get('shortcut', 0)}",
        f"Duplicate rejection count: {result.rejected.get('duplicate', 0)}",
        f"Average number of fitting hypotheses before filtering: {mean(fitting_counts):.2f}",
        "",
        "## Rule-family counts",
        "",
    ]
    report.extend(f"- {k}: {v}" for k, v in sorted(family_counts.items()))
    report.extend(["", "## Difficulty counts", ""])
    report.extend(f"- {k}: {v}" for k, v in sorted(difficulty_counts.items()))
    report.extend(
        [
            "",
            "## Lengths",
            "",
            f"- Average prompt length: {mean(prompt_lengths):.1f} chars",
            f"- Average completion length: {mean(completion_lengths):.1f} chars",
            f"- Average trace length: {average_trace_length:.1f} tokens",
            f"- Token-length p50: {percentile(token_lengths, 50):.1f}",
            f"- Token-length p90: {percentile(token_lengths, 90):.1f}",
            f"- Token-length p99: {percentile(token_lengths, 99):.1f}",
            f"- Completion token-length p50: {percentile(completion_token_lengths, 50):.1f}",
            f"- Completion token-length p90: {percentile(completion_token_lengths, 90):.1f}",
            f"- Completion token-length p99: {percentile(completion_token_lengths, 99):.1f}",
            "",
            "## Normalization",
            "",
            "- Normalized graph lengths: "
            + ", ".join(
                f"{length}={count}"
                for length, count in sorted(normalized_lengths.items())
            ),
            "- Difficulty labels before -> after: "
            + ", ".join(
                f"{before}->{after}={count}"
                for (before, after), count in sorted(difficulty_before_after.items())
            ),
            "- Correct-candidate positions: "
            + ", ".join(
                f"{position}={count}"
                for position, count in sorted(correct_positions.items())
                if position
            ),
            "",
            "## Train/validation leakage check",
            "",
            f"- Passed: {leakage['passed']}",
            f"- Prompt hash overlap: {len(leakage['prompt_hash_overlap'])}",
            f"- Validation transfer templates seen in train: {len(leakage['validation_transfer_templates_seen_in_train'])}",
            f"- Transfer primitives covered individually: {not coverage['missing_individual']}",
            f"- Transfer primitives covered in other training compositions: {not coverage['missing_composition']}",
            f"- Transfer primitives: {', '.join(coverage['transfer_primitives'])}",
            "",
            "## Rejections",
            "",
        ]
    )
    report.extend(f"- {k}: {v}" for k, v in sorted(result.rejected.items()))
    report.extend(["", "## Config Snapshot", "", "```json", config_snapshot, "```", ""])
    (reports_dir / "rule_induction_generation_report.md").write_text("\n".join(report))


def load_generated(
    split: str = "train", root: Path = OUTPUT_ROOT
) -> list[dict[str, str]]:
    out: list[dict[str, Any]] = []
    for path in sorted((root / split).glob("*.txt")):
        text = path.read_text()
        try:
            category = text.split("[category]\n", 1)[1].split("\n[prompt]\n", 1)[0]
            prompt = text.split("[prompt]\n", 1)[1].split("\n[completion]\n", 1)[0]
            completion = text.split("\n[completion]\n", 1)[1].rstrip("\n")
        except IndexError:
            continue
        item: dict[str, Any] = {
            "id": path.stem,
            "category": category,
            "prompt": prompt,
            "completion": completion,
        }
        metadata_path = path.with_suffix(".json")
        if metadata_path.exists():
            item["metadata"] = json.loads(metadata_path.read_text())
        out.append(item)
    return out
