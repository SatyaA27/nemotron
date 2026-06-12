"""Reasoning generator for 8-bit bit-manipulation tasks.

The output follows the legacy trace style used by the existing reasoning files,
with a strict-validity filter for candidate assignment vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from reasoners.store_types import Problem

N_BITS = 8

SYM_FAMILIES = ("XOR", "OR", "AND")
ASYM_FAMILIES = ("AND-NOT", "XOR-NOT", "OR-NOT")
PAIR_FAMILIES = SYM_FAMILIES + ASYM_FAMILIES
TERNARY_FAMILIES = ("CH", "MAJ")
UNARY_FAMILIES = ("I", "NOT")
CONSTANT_FAMILIES = ("0", "1")
DEFAULT_FAMILY: RuleFamily = "DEFAULT"
SECTION_ORDER = (
    "Identity",
    "NOT",
    "Constant",
    "AND",
    "OR",
    "XOR",
    "AND-NOT",
    "OR-NOT",
    "XOR-NOT",
    "CH",
    "MAJ",
)

# Map section names to their constituent family codes.
_SECTION_TO_FAMILIES = {
    "Identity": ("I",),
    "NOT": ("NOT",),
    "Constant": ("0", "1"),
}

# Reverse map: family code → section name.
_FAMILY_TO_SECTION: dict[str, str] = {}
for _section in SECTION_ORDER:
    for _fam in _SECTION_TO_FAMILIES.get(_section, (_section,)):
        _FAMILY_TO_SECTION[_fam] = _section


RuleFamily = Literal[
    "I",
    "NOT",
    "0",
    "1",
    "XOR",
    "OR",
    "AND",
    "AND-NOT",
    "XOR-NOT",
    "OR-NOT",
    "CH",
    "MAJ",
    "DEFAULT",
]


@dataclass(frozen=True)
class RuleCandidate:
    family: RuleFamily
    primary: Optional[int]
    secondary: Optional[int]
    expr: str
    primary_stride: Optional[int] = None  # always +1 (stored as 1)
    secondary_stride: Optional[int] = None  # always +1 (stored as 1)
    primary_offset: Optional[int] = (
        None  # primary at bit 0: primary = (offset + bit * stride) % 8
    )
    secondary_offset: Optional[int] = (
        None  # secondary at bit 0: secondary = (offset + bit * stride) % 8
    )

    @property
    def is_default(self) -> bool:
        return self.family == DEFAULT_FAMILY


@dataclass(frozen=True)
class Record:
    label: str
    col: str
    hash_: str
    matches: Tuple[int, ...]


def _normalize_bits(value: str) -> str:
    bits = "".join(ch for ch in str(value) if ch in {"0", "1"})
    if len(bits) != N_BITS:
        return ""
    return bits


def _column_bits(values: Sequence[str], bit: int) -> str:
    return "".join(v[bit] for v in values)


def _bit_not(bit: str) -> str:
    return "1" if bit == "0" else "0"


def _invert(bits: str) -> str:
    return "".join(_bit_not(b) for b in bits)


def _column_hash(bits: str, total_examples: int) -> str:
    ones = bits.count("1")
    if ones == 0 or ones == total_examples:
        return "a"
    return format(ones, "x")


def _evaluate_binary(a: str, b: str, family: str) -> str:
    if family in ("AND", "AND-NOT"):
        return "1" if a == "1" and b == "1" else "0"
    if family in ("OR", "OR-NOT"):
        return "1" if a == "1" or b == "1" else "0"
    if family in ("XOR", "XOR-NOT"):
        return "1" if a != b else "0"
    raise ValueError(f"Unsupported family {family}")


def _evaluate_ternary(a: str, b: str, c: str, family: str) -> str:
    if family == "CH":
        # choice(a, b, c) = (a & b) | (~a & c) — pick b where a is 1, else c
        return b if a == "1" else c
    if family == "MAJ":
        # majority(a, b, c) = 1 if at least two of three are 1
        cnt = (1 if a == "1" else 0) + (1 if b == "1" else 0) + (1 if c == "1" else 0)
        return "1" if cnt >= 2 else "0"
    raise ValueError(f"Unsupported ternary family {family}")


def _apply_family(
    a_bits: str, b_bits: str, family: str, invert_second: bool = False
) -> str:
    b_eff = _invert(b_bits) if invert_second else b_bits
    out = []
    for x, y in zip(a_bits, b_eff):
        out.append(_evaluate_binary(x, y, family))
    return "".join(out)


def _apply_ternary(a_bits: str, b_bits: str, c_bits: str, family: str) -> str:
    out = []
    for i in range(N_BITS):
        out.append(_evaluate_ternary(a_bits[i], b_bits[i], c_bits[i], family))
    return "".join(out)


def _find_match(
    candidates: List[RuleCandidate], fam: str, ep: Optional[int], es: Optional[int]
) -> Optional[RuleCandidate]:
    """Find candidate matching (fam, ep, es) by direct lookup."""
    for c in candidates:
        if c.family != fam:
            continue
        if c.primary == ep and (fam not in PAIR_FAMILIES or c.secondary == es):
            return c
    return None


def _exists_anywhere(
    all_matches: List[List[RuleCandidate]],
    fam: str,
    ep: Optional[int],
    es: Optional[int],
) -> bool:
    """Check if operand pair (ep, es) exists in any bit position for this family."""
    for bit_cands in all_matches:
        if _find_match(bit_cands, fam, ep, es) is not None:
            return True
    return False


def _fail_suffix(
    all_matches: List[List[RuleCandidate]],
    fam: str,
    ep: Optional[int],
    es: Optional[int],
) -> str:
    """Return 'y' if operand exists somewhere (wrong position), 'x' if nowhere."""
    if _exists_anywhere(all_matches, fam, ep, es):
        return "y"
    return "x"


def _find_all_left_runs(
    all_matches: List[List[RuleCandidate]],
) -> List[Tuple[List[RuleCandidate], Optional[str]]]:
    """All stride-consistent runs from bit 0, all stride combos per starter.

    Returns list of (chain, failed_next_expr) tuples.
    """
    if not all_matches or not all_matches[0]:
        return []
    runs: List[Tuple[List[RuleCandidate], Optional[str]]] = []
    for start_cand in all_matches[0]:
        fam = start_cand.family
        strides = [(1, 1)]
        for p_step, s_step in strides:
            chain = [start_cand]
            # Track expected position independently (don't use found candidate's operands)
            cur_p = start_cand.primary
            cur_s = start_cand.secondary
            failed_next: Optional[str] = None
            for b in range(1, len(all_matches)):
                ep = (cur_p + p_step) % N_BITS if cur_p is not None else None
                es = (cur_s + s_step) % N_BITS if cur_s is not None else None
                found = _find_match(all_matches[b], fam, ep, es)
                if found is None:
                    suffix = _fail_suffix(all_matches, fam, ep, es)
                    if ep is not None and es is not None:
                        failed_next = f"{ep}{es}{suffix}"
                    elif ep is not None:
                        failed_next = f"{ep}{suffix}"
                    break
                chain.append(found)
                cur_p, cur_s = ep, es
            runs.append((chain, failed_next))
    return runs


def _find_all_right_runs(
    all_matches: List[List[RuleCandidate]],
) -> List[Tuple[List[RuleCandidate], Optional[str]]]:
    """All stride-consistent runs ending at last bit, all stride combos per ender.

    Returns list of (chain, failed_next_expr) tuples.
    """
    n = len(all_matches)
    if not all_matches or not all_matches[-1]:
        return []
    runs: List[Tuple[List[RuleCandidate], Optional[str]]] = []
    for end_cand in all_matches[-1]:
        fam = end_cand.family
        strides = [(1, 1)]
        for p_step, s_step in strides:
            chain = [end_cand]
            # Track expected position independently
            cur_p = end_cand.primary
            cur_s = end_cand.secondary
            failed_next: Optional[str] = None
            for k in range(1, n):
                b = n - 1 - k
                pp = (cur_p - p_step) % N_BITS if cur_p is not None else None
                ps = (cur_s - s_step) % N_BITS if cur_s is not None else None
                found = _find_match(all_matches[b], fam, pp, ps)
                if found is None:
                    suffix = _fail_suffix(all_matches, fam, pp, ps)
                    if pp is not None and ps is not None:
                        failed_next = f"{pp}{ps}{suffix}"
                    elif pp is not None:
                        failed_next = f"{pp}{suffix}"
                    break
                chain.insert(0, found)
                cur_p, cur_s = pp, ps
            runs.append((chain, failed_next))
    return runs


def _lr_from_matches(
    all_matches: List[List[RuleCandidate]],
) -> Tuple[List[str], str, List[str], str]:
    """Compute Left/Right from full per-bit match lists.

    Returns (left_all_lines, left_best, right_all_lines, right_best).
    """
    all_left_runs = _find_all_left_runs(all_matches)
    all_right_runs = _find_all_right_runs(all_matches)
    left_run = (
        max(all_left_runs, key=lambda t: len(t[0])) if all_left_runs else ([], None)
    )
    right_run = (
        max(all_right_runs, key=lambda t: len(t[0])) if all_right_runs else ([], None)
    )

    left_lines = (
        [_format_list(chain, failed=failed) for chain, failed in all_left_runs]
        if all_left_runs
        else ["none"]
    )
    left_best = _format_list(left_run[0], with_count=True)
    right_lines = (
        [
            _format_list(list(reversed(chain)), failed=failed)
            for chain, failed in all_right_runs
        ]
        if all_right_runs
        else ["none"]
    )
    right_best = _format_list(list(reversed(right_run[0])), with_count=True)

    return left_lines, left_best, right_lines, right_best


def _format_list(
    cands: List[RuleCandidate],
    with_count: bool = False,
    failed: Optional[str] = None,
) -> str:
    if not cands:
        return "none"
    if with_count:
        parts = []
        for i, c in enumerate(cands):
            if i == 0:
                parts.append(c.expr)
            else:
                parts.append(_compact_rule(c))
        return " ".join(parts) + f": {len(cands)}"
    parts = [_compact_rule(c) for c in cands]
    if failed:
        parts.append(failed)
    return " ".join(parts)


def _compact_rule(c: RuleCandidate) -> str:
    """Compact display: just the operand indices without family prefix."""
    if c.primary is not None and c.secondary is not None:
        return f"{c.primary}{c.secondary}"
    if c.primary is not None:
        return str(c.primary)
    return c.family


def _evaluate_rule(bits: str, rule: RuleCandidate) -> str:
    if rule.family == "DEFAULT":
        return "1"
    if rule.family == "0":
        return "0"
    if rule.family == "1":
        return "1"
    if rule.family == "I":
        assert rule.primary is not None
        return bits[rule.primary]
    if rule.family == "NOT":
        assert rule.primary is not None
        return _bit_not(bits[rule.primary])
    if rule.family in PAIR_FAMILIES:
        assert rule.primary is not None and rule.secondary is not None
        a = bits[rule.primary]
        b = bits[rule.secondary]
        if "-NOT" in rule.family:
            b = _bit_not(b)
        return _evaluate_binary(a, b, rule.family)
    raise ValueError(f"Unknown family {rule.family}")


def _emit_apply(
    lines: List[str], question_bits: str, vector: List[RuleCandidate]
) -> None:
    lines.append(f"Applying to {question_bits}")
    lines.append("Input")
    for i, bit in enumerate(question_bits):
        lines.append(f"{i} {bit}")
    lines.append("Output")

    answer_bits: List[str] = []
    for i, rule in enumerate(vector):
        if rule.family == "DEFAULT":
            lines.append(f"{i} default 1 = 1")
            answer_bits.append("1")
            continue
        if rule.family in CONSTANT_FAMILIES:
            lines.append(f"{i} {rule.expr} = {rule.family}")
            answer_bits.append(rule.family)
            continue
        if rule.family == "I":
            assert rule.primary is not None
            val = question_bits[rule.primary]
            lines.append(f"{i} {rule.expr} = {val}")
            answer_bits.append(val)
            continue
        if rule.family == "NOT":
            assert rule.primary is not None
            val = question_bits[rule.primary]
            nval = _bit_not(val)
            lines.append(f"{i} {rule.expr} = NOT({val}) = {nval}")
            answer_bits.append(nval)
            continue

        assert rule.primary is not None and rule.secondary is not None
        a = question_bits[rule.primary]
        b = question_bits[rule.secondary]
        if rule.family in SYM_FAMILIES:
            result = _evaluate_rule(question_bits, rule)
            lines.append(f"{i} {rule.expr} = {rule.family}({a},{b}) = {result}")
            answer_bits.append(result)
            continue

        base = rule.family.split("-")[0]
        result = _evaluate_rule(question_bits, rule)
        lines.append(f"{i} {rule.expr} = {base}({a},NOT({b})) = {result}")
        answer_bits.append(result)

    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{''.join(answer_bits)}}}")


def _bits_str_to_int(bits: str) -> int:
    return int(bits, 2)


def _int_to_bits_str(val: int) -> str:
    return format(val & 0xFF, "08b")


def _apply_transform(val: int, transform_id: int) -> int:
    """Apply transform 0..21 to an 8-bit value."""
    if transform_id == 0:
        return val & 0xFF
    if 1 <= transform_id <= 7:
        k = transform_id
        return (val << k) & 0xFF
    if 8 <= transform_id <= 14:
        k = transform_id - 7
        return (val >> k) & 0xFF
    # 15..21: ROL(k) for k=1..7
    k = transform_id - 14
    return ((val << k) | (val >> (8 - k))) & 0xFF


def _transform_label(transform_id: int) -> str:
    if transform_id == 0:
        return "x"
    if 1 <= transform_id <= 7:
        return f"SHL({transform_id})"
    if 8 <= transform_id <= 14:
        return f"SHR({transform_id - 7})"
    return f"ROL({transform_id - 14})"


# ---------------------------------------------------------------------------
# Expanded 44-variant composite search (Q1 policy, ported from
# scripts/bit_policy_experiment2.py).  This is the PRIMARY solver in
# reasoning_bit_manipulation; the existing per-bit path is the fallback.
# ---------------------------------------------------------------------------

_N_TRANSFORMS = 22  # identity + SHL(1-7) + SHR(1-7) + ROL(1-7)
_N_VARIANTS = 44  # 0..21 = T(x), 22..43 = NOT(T(x))


def _variant_label(vi: int) -> str:
    """Human-readable label for one of the 44 operand variants."""
    if vi < _N_TRANSFORMS:
        return _transform_label(vi)
    t = vi - _N_TRANSFORMS
    inner = _transform_label(t)
    if inner == "x":
        return "NOT x"
    return f"NOT {inner}"


def _compute_variants_single(val: int) -> List[int]:
    """Return list of 44 variant values for a single 8-bit input."""
    plain = [_apply_transform(val, t) for t in range(_N_TRANSFORMS)]
    nots = [v ^ 0xFF for v in plain]
    return plain + nots


def _pack_examples(byte_list: List[int]) -> int:
    """Pack a list of bytes into one big integer (MSB-first)."""
    result = 0
    for b in byte_list:
        result = (result << 8) | (b & 0xFF)
    return result


def _build_packed_variants(inputs_int: List[int]) -> Tuple[List[int], int]:
    """
    For each of 44 variants, pack all example input bytes into one big integer.
    Returns (packed_variants[44], mask) where mask has N*8 bits set.
    """
    n = len(inputs_int)
    mask = (1 << (n * 8)) - 1

    plain_packed = []
    for t in range(_N_TRANSFORMS):
        transformed = [_apply_transform(inp, t) for inp in inputs_int]
        plain_packed.append(_pack_examples(transformed))

    packed = plain_packed + [p ^ mask for p in plain_packed]
    return packed, mask


# Rule tuple type: (tier, canonical_idx, operand_ids_tuple, combiner_label, query_pred_int)
_Rule = Tuple[int, int, Tuple[int, ...], str, int]


def _enumerate_t0t2(
    packed_variants: List[int],
    packed_output: int,
    query_variants: List[int],
    mask: int,
) -> List[_Rule]:
    """Enumerate T0 (constants), T1 (single operand), T2 (pairs AND/OR/XOR)."""
    rules: List[_Rule] = []

    # T0: constants
    if packed_output == 0:
        rules.append((0, 0, (), "CONST0", 0))
    if packed_output == mask:
        rules.append((0, 1, (), "CONST1", 0xFF))

    # T1: single operand (44 variants)
    for vi in range(_N_VARIANTS):
        if packed_variants[vi] == packed_output:
            rules.append((1, vi, (vi,), "I", query_variants[vi]))

    # T2: pairs AND/OR/XOR over unordered pairs (vi <= vj)
    idx2 = 0
    for vi in range(_N_VARIANTS):
        pv1 = packed_variants[vi]
        qv1 = query_variants[vi]
        for vj in range(vi, _N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            if (pv1 & pv2) == packed_output:
                rules.append((2, idx2, (vi, vj), "AND", qv1 & qv2))
            idx2 += 1
            if (pv1 | pv2) == packed_output:
                rules.append((2, idx2, (vi, vj), "OR", qv1 | qv2))
            idx2 += 1
            if (pv1 ^ pv2) == packed_output:
                rules.append((2, idx2, (vi, vj), "XOR", qv1 ^ qv2))
            idx2 += 1

    return rules


def _enumerate_t3t4(
    packed_variants: List[int],
    packed_output: int,
    query_variants: List[int],
    mask: int,
) -> List[_Rule]:
    """
    Enumerate T3 (CH, MAJ triples) and T4 (6 mixed triple forms).
    Canonical order matches bit_policy_experiment2.py exactly.
    """
    rules: List[_Rule] = []

    not_packed = [pv ^ mask for pv in packed_variants]

    # T3 — CH: vi in 0..43, vj in 0..43, vk in vj..43
    idx3_ch = 0
    for vi in range(_N_VARIANTS):
        pv1 = packed_variants[vi]
        np1 = not_packed[vi]
        qv1 = query_variants[vi]
        qnv1 = qv1 ^ 0xFF
        for vj in range(_N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            ab = pv1 & pv2
            qab = qv1 & qv2
            for vk in range(vj, _N_VARIANTS):
                pv3 = packed_variants[vk]
                qv3 = query_variants[vk]
                ch_val = ab | (np1 & pv3)
                if ch_val == packed_output:
                    qch = qab | (qnv1 & qv3)
                    rules.append((3, idx3_ch, (vi, vj, vk), "CH", qch))
                idx3_ch += 1

    # T3 — MAJ: vi <= vj <= vk (symmetric)
    idx3_maj = 0
    for vi in range(_N_VARIANTS):
        pv1 = packed_variants[vi]
        qv1 = query_variants[vi]
        for vj in range(vi, _N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            ab = pv1 & pv2
            qab = qv1 & qv2
            for vk in range(vj, _N_VARIANTS):
                pv3 = packed_variants[vk]
                qv3 = query_variants[vk]
                maj_val = ab | (pv1 & pv3) | (pv2 & pv3)
                if maj_val == packed_output:
                    qmaj = qab | (qv1 & qv3) | (qv2 & qv3)
                    rules.append((3, idx3_maj, (vi, vj, vk), "MAJ", qmaj))
                idx3_maj += 1

    # T4 — 6 mixed triple forms; (vi < vj) unordered inner pair, vk distinct
    _T4_LABELS = ["XOR_AND", "AND_XOR", "OR_XOR", "XOR_OR", "AND_OR", "OR_AND"]
    idx4 = 0
    for vi in range(_N_VARIANTS):
        pv1 = packed_variants[vi]
        qv1 = query_variants[vi]
        for vj in range(vi + 1, _N_VARIANTS):
            pv2 = packed_variants[vj]
            qv2 = query_variants[vj]
            inner_xor_p = pv1 ^ pv2
            inner_and_p = pv1 & pv2
            inner_or_p = pv1 | pv2
            inner_xor_q = qv1 ^ qv2
            inner_and_q = qv1 & qv2
            inner_or_q = qv1 | qv2
            for vk in range(_N_VARIANTS):
                if vk == vi or vk == vj:
                    continue
                pv3 = packed_variants[vk]
                qv3 = query_variants[vk]
                # (a XOR b) AND c
                if (inner_xor_p & pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "XOR_AND", inner_xor_q & qv3))
                idx4 += 1
                # (a AND b) XOR c
                if (inner_and_p ^ pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "AND_XOR", inner_and_q ^ qv3))
                idx4 += 1
                # (a OR b) XOR c
                if (inner_or_p ^ pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "OR_XOR", inner_or_q ^ qv3))
                idx4 += 1
                # (a XOR b) OR c
                if (inner_xor_p | pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "XOR_OR", inner_xor_q | qv3))
                idx4 += 1
                # (a AND b) OR c
                if (inner_and_p | pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "AND_OR", inner_and_q | qv3))
                idx4 += 1
                # (a OR b) AND c
                if (inner_or_p & pv3) == packed_output:
                    rules.append((4, idx4, (vi, vj, vk), "OR_AND", inner_or_q & qv3))
                idx4 += 1

    return rules


def _expanded_rule_to_readable(
    tier: int,
    operand_ids: Tuple[int, ...],
    combiner: str,
) -> str:
    """Return a human-readable description of a found rule."""
    if tier == 0:
        return "constant 0x00" if combiner == "CONST0" else "constant 0xFF"
    if tier == 1:
        vi = operand_ids[0]
        return f"{_variant_label(vi)}"
    if tier == 2:
        vi, vj = operand_ids
        la, lb = _variant_label(vi), _variant_label(vj)
        return f"({la}) {combiner} ({lb})"
    if tier == 3:
        if combiner == "CH":
            vi, vj, vk = operand_ids
            return (
                f"CH({_variant_label(vi)}, {_variant_label(vj)}, {_variant_label(vk)})"
            )
        else:  # MAJ
            vi, vj, vk = operand_ids
            return (
                f"MAJ({_variant_label(vi)}, {_variant_label(vj)}, {_variant_label(vk)})"
            )
    if tier == 4:
        vi, vj, vk = operand_ids
        la, lb, lc = _variant_label(vi), _variant_label(vj), _variant_label(vk)
        if combiner == "XOR_AND":
            return f"(({la}) XOR ({lb})) AND ({lc})"
        if combiner == "AND_XOR":
            return f"(({la}) AND ({lb})) XOR ({lc})"
        if combiner == "OR_XOR":
            return f"(({la}) OR ({lb})) XOR ({lc})"
        if combiner == "XOR_OR":
            return f"(({la}) XOR ({lb})) OR ({lc})"
        if combiner == "AND_OR":
            return f"(({la}) AND ({lb})) OR ({lc})"
        if combiner == "OR_AND":
            return f"(({la}) OR ({lb})) AND ({lc})"
    return combiner


def _apply_expanded_rule_to_byte(
    tier: int,
    operand_ids: Tuple[int, ...],
    combiner: str,
    query_variants: List[int],
) -> int:
    """Evaluate a found rule on query_variants, returning the answer byte."""
    if tier == 0:
        return 0 if combiner == "CONST0" else 0xFF
    if tier == 1:
        return query_variants[operand_ids[0]]
    if tier == 2:
        a, b = query_variants[operand_ids[0]], query_variants[operand_ids[1]]
        if combiner == "AND":
            return a & b
        if combiner == "OR":
            return a | b
        return a ^ b  # XOR
    if tier == 3:
        a = query_variants[operand_ids[0]]
        b = query_variants[operand_ids[1]]
        c = query_variants[operand_ids[2]]
        if combiner == "CH":
            return (a & b) | ((a ^ 0xFF) & c)
        return (a & b) | (a & c) | (b & c)  # MAJ
    if tier == 4:
        a = query_variants[operand_ids[0]]
        b = query_variants[operand_ids[1]]
        c = query_variants[operand_ids[2]]
        if combiner == "XOR_AND":
            return (a ^ b) & c
        if combiner == "AND_XOR":
            return (a & b) ^ c
        if combiner == "OR_XOR":
            return (a | b) ^ c
        if combiner == "XOR_OR":
            return (a ^ b) | c
        if combiner == "AND_OR":
            return (a & b) | c
        return (a | b) & c  # OR_AND
    return 0


def _generate_expanded_trace(
    inputs: List[str],
    outputs: List[str],
    question_bits: str,
    tier: int,
    operand_ids: Tuple[int, ...],
    combiner: str,
    query_pred: int,
) -> str:
    """Generate a clean reasoning trace for a rule found by the expanded search."""
    lines: List[str] = []
    lines.append("We infer the transformation rule from the examples.")
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    rule_desc = _expanded_rule_to_readable(tier, operand_ids, combiner)
    lines.append(f"Rule: {rule_desc}")
    lines.append("")

    # Verify on examples
    lines.append("Verifying rule on examples:")
    for inp_str, out_str in zip(inputs, outputs):
        inp_int = _bits_str_to_int(inp_str)
        qv = _compute_variants_single(inp_int)
        pred_int = _apply_expanded_rule_to_byte(tier, operand_ids, combiner, qv)
        pred_str = _int_to_bits_str(pred_int)
        match = "✓" if pred_str == out_str else "✗"
        lines.append(f"  {inp_str} -> computed {pred_str} = {out_str} {match}")
    lines.append("")

    # Apply to query
    lines.append(f"Applying rule to query {question_bits}:")
    query_int = _bits_str_to_int(question_bits)
    query_variants = _compute_variants_single(query_int)

    if tier == 0:
        lines.append(f"  Result: {_int_to_bits_str(query_pred)}")
    elif tier == 1:
        vi = operand_ids[0]
        lines.append(
            f"  {_variant_label(vi)} of {question_bits} = {_int_to_bits_str(query_variants[vi])}"
        )
    elif tier == 2:
        vi, vj = operand_ids
        la, lb = _variant_label(vi), _variant_label(vj)
        va, vb = query_variants[vi], query_variants[vj]
        lines.append(f"  {la} of {question_bits} = {_int_to_bits_str(va)}")
        lines.append(f"  {lb} of {question_bits} = {_int_to_bits_str(vb)}")
        lines.append(
            f"  {combiner}({_int_to_bits_str(va)}, {_int_to_bits_str(vb)}) = {_int_to_bits_str(query_pred)}"
        )
    elif tier == 3:
        vi, vj, vk = operand_ids
        va, vb, vc = query_variants[vi], query_variants[vj], query_variants[vk]
        lines.append(
            f"  {_variant_label(vi)} of {question_bits} = {_int_to_bits_str(va)}"
        )
        lines.append(
            f"  {_variant_label(vj)} of {question_bits} = {_int_to_bits_str(vb)}"
        )
        lines.append(
            f"  {_variant_label(vk)} of {question_bits} = {_int_to_bits_str(vc)}"
        )
        lines.append(
            f"  {combiner}({_int_to_bits_str(va)}, {_int_to_bits_str(vb)}, {_int_to_bits_str(vc)}) = {_int_to_bits_str(query_pred)}"
        )
    elif tier == 4:
        vi, vj, vk = operand_ids
        la, lb, lc = _variant_label(vi), _variant_label(vj), _variant_label(vk)
        va, vb, vc = query_variants[vi], query_variants[vj], query_variants[vk]
        lines.append(f"  {la} of {question_bits} = {_int_to_bits_str(va)}")
        lines.append(f"  {lb} of {question_bits} = {_int_to_bits_str(vb)}")
        lines.append(f"  {lc} of {question_bits} = {_int_to_bits_str(vc)}")
        inner_op = combiner.split("_")[0]
        outer_op = combiner.split("_")[1]
        if inner_op == "XOR":
            inner_val = va ^ vb
        elif inner_op == "AND":
            inner_val = va & vb
        else:
            inner_val = va | vb
        lines.append(
            f"  ({_int_to_bits_str(va)}) {inner_op} ({_int_to_bits_str(vb)}) = {_int_to_bits_str(inner_val)}"
        )
        lines.append(
            f"  {_int_to_bits_str(inner_val)} {outer_op} {_int_to_bits_str(vc)} = {_int_to_bits_str(query_pred)}"
        )

    lines.append("")
    lines.append(f"\\boxed{{{_int_to_bits_str(query_pred)}}}")
    return "\n".join(lines)


def _try_expanded_rule(
    inputs: List[str],
    outputs: List[str],
    question_bits: str,
) -> Optional[str]:
    """Q1 policy: find the first consistent rule in canonical expanded order.

    Returns a trace string if a rule is found, None otherwise.
    Tiers: T0 (constants), T1 (single 44-variant), T2 (pairs AND/OR/XOR),
    T3 (CH/MAJ triples), T4 (6 mixed triple forms).
    """
    inputs_int = [_bits_str_to_int(b) for b in inputs]
    outputs_int = [_bits_str_to_int(b) for b in outputs]

    packed_variants, mask = _build_packed_variants(inputs_int)
    packed_output = _pack_examples(outputs_int)

    query_int = _bits_str_to_int(question_bits)
    query_variants = _compute_variants_single(query_int)

    # T0 + T1 + T2
    rules_t0t2 = _enumerate_t0t2(packed_variants, packed_output, query_variants, mask)
    if rules_t0t2:
        tier, _, operand_ids, combiner, query_pred = rules_t0t2[0]
        return _generate_expanded_trace(
            inputs, outputs, question_bits, tier, operand_ids, combiner, query_pred
        )

    # T3 + T4 (only if T0-T2 failed)
    rules_t3t4 = _enumerate_t3t4(packed_variants, packed_output, query_variants, mask)
    if rules_t3t4:
        tier, _, operand_ids, combiner, query_pred = rules_t3t4[0]
        return _generate_expanded_trace(
            inputs, outputs, question_bits, tier, operand_ids, combiner, query_pred
        )

    return None


def _composite_apply_byte(
    family: str, transformed_values: Tuple[int, ...]
) -> Optional[int]:
    """Apply a composite family op to a tuple of transformed 8-bit values.

    Returns the resulting byte, or None if the family/op combo is unsupported.
    """
    if family == "I":
        if len(transformed_values) != 1:
            return None
        return transformed_values[0]
    if family == "NOT":
        if len(transformed_values) != 1:
            return None
        return transformed_values[0] ^ 0xFF
    if family == "0":
        return 0
    if family == "1":
        return 0xFF
    if family in SYM_FAMILIES and len(transformed_values) == 2:
        a, b = transformed_values
        if family == "AND":
            return a & b
        if family == "OR":
            return a | b
        if family == "XOR":
            return a ^ b
    if family in ASYM_FAMILIES and len(transformed_values) == 2:
        a, b = transformed_values
        nb = b ^ 0xFF
        if family == "AND-NOT":
            return a & nb
        if family == "OR-NOT":
            return a | nb
        if family == "XOR-NOT":
            return a ^ nb
    if family == "CH" and len(transformed_values) == 3:
        a, b, c = transformed_values
        return (a & b) | ((a ^ 0xFF) & c)
    if family == "MAJ" and len(transformed_values) == 3:
        a, b, c = transformed_values
        return (a & b) | (a & c) | (b & c)
    return None


def _try_composite_rule(
    inputs_int: List[int], outputs_int: List[int]
) -> Optional[Tuple[str, Tuple[int, ...]]]:
    """Search for a composite rule (family + transform combo) that fits all examples.

    Returns (family, transforms) or None if no rule found.
    Uses bit-parallel verification.
    """
    # Special case: constant 0 and constant 1
    if outputs_int and all(o == 0 for o in outputs_int):
        return ("0", ())
    if outputs_int and all(o == 0xFF for o in outputs_int):
        return ("1", ())

    # Precompute the transformed input lists for each transform id
    pre = [[_apply_transform(i, t) for i in inputs_int] for t in range(22)]

    # Search 1-input (transform only) for I and NOT
    for t in range(22):
        # I: check all examples
        ok_i = True
        ok_not = True
        for a, b in zip(pre[t], outputs_int):
            if a != b:
                ok_i = False
            if (a ^ 0xFF) != b:
                ok_not = False
            if not ok_i and not ok_not:
                break
        if ok_i:
            return ("I", (t,))
        if ok_not:
            return ("NOT", (t,))

    # Search 2-input
    for t1 in range(22):
        tv1 = pre[t1]
        for t2 in range(22):
            tv2 = pre[t2]
            ok_and = ok_or = ok_xor = True
            ok_and_not = ok_or_not = ok_xor_not = True
            for a, b, o in zip(tv1, tv2, outputs_int):
                if (a & b) != o:
                    ok_and = False
                if (a | b) != o:
                    ok_or = False
                if (a ^ b) != o:
                    ok_xor = False
                if (a & (b ^ 0xFF)) != o:
                    ok_and_not = False
                if (a | (b ^ 0xFF)) != o:
                    ok_or_not = False
                if (a ^ (b ^ 0xFF)) != o:
                    ok_xor_not = False
                if not (
                    ok_and or ok_or or ok_xor or ok_and_not or ok_or_not or ok_xor_not
                ):
                    break
            if ok_and:
                return ("AND", (t1, t2))
            if ok_or:
                return ("OR", (t1, t2))
            if ok_xor:
                return ("XOR", (t1, t2))
            if ok_and_not:
                return ("AND-NOT", (t1, t2))
            if ok_or_not:
                return ("OR-NOT", (t1, t2))
            if ok_xor_not:
                return ("XOR-NOT", (t1, t2))

    # Search 3-input (CH, MAJ) — heavier, do last
    for t1 in range(22):
        tv1 = pre[t1]
        for t2 in range(22):
            tv2 = pre[t2]
            for t3 in range(22):
                tv3 = pre[t3]
                ok_ch = ok_maj = True
                for a, b, c, o in zip(tv1, tv2, tv3, outputs_int):
                    # ch(a, b, c) = (a & b) | (~a & c)
                    if ((a & b) | ((a ^ 0xFF) & c)) != o:
                        ok_ch = False
                    # maj(a, b, c) = (a & b) | (a & c) | (b & c)
                    if ((a & b) | (a & c) | (b & c)) != o:
                        ok_maj = False
                    if not ok_ch and not ok_maj:
                        break
                if ok_ch:
                    return ("CH", (t1, t2, t3))
                if ok_maj:
                    return ("MAJ", (t1, t2, t3))
    return None


def _emit_composite_apply(
    lines: List[str],
    question_bits: str,
    family: str,
    transforms: Tuple[int, ...],
) -> str:
    """Emit the application of a composite rule to the question. Returns the answer bits."""
    x_int = _bits_str_to_int(question_bits)
    tv = [_apply_transform(x_int, t) for t in transforms]
    tv_bits = [_int_to_bits_str(v) for v in tv]

    if family == "I":
        result_bits = tv_bits[0]
        lines.append(
            f"Applying {family} with {_transform_label(transforms[0])} of {question_bits} = {result_bits}"
        )
    elif family == "NOT":
        result_bits = _invert(tv_bits[0])
        lines.append(
            f"Applying {family} with {_transform_label(transforms[0])} of {question_bits} = {result_bits}"
        )
    elif family in ("0", "1"):
        # Constant byte: 8 copies of the family digit.
        result_bits = family * N_BITS
        lines.append(f"Applying constant {family}")
    elif family in PAIR_FAMILIES:
        a_bits, b_bits = tv_bits[0], tv_bits[1]
        if "-NOT" in family:
            b_eff_bits = _invert(b_bits)
            base = family.split("-")[0]
            result_bits = _apply_family(a_bits, b_eff_bits, base)
            lines.append(
                f"Applying {family}: {base}({_transform_label(transforms[0])}, NOT({_transform_label(transforms[1])}))"
            )
            lines.append(
                f"  {_transform_label(transforms[0])} of {question_bits} = {a_bits}"
            )
            lines.append(
                f"  NOT({_transform_label(transforms[1])}) of {question_bits} = {b_eff_bits}"
            )
            lines.append(f"  {base}({a_bits}, {b_eff_bits}) = {result_bits}")
        else:
            result_bits = _apply_family(a_bits, b_bits, family)
            lines.append(
                f"Applying {family}({_transform_label(transforms[0])}, {_transform_label(transforms[1])})"
            )
            lines.append(
                f"  {_transform_label(transforms[0])} of {question_bits} = {a_bits}"
            )
            lines.append(
                f"  {_transform_label(transforms[1])} of {question_bits} = {b_bits}"
            )
            lines.append(f"  {family}({a_bits}, {b_bits}) = {result_bits}")
    elif family in TERNARY_FAMILIES:
        a_bits, b_bits, c_bits = tv_bits[0], tv_bits[1], tv_bits[2]
        result_bits = _apply_ternary(a_bits, b_bits, c_bits, family)
        op_label = "choice" if family == "CH" else "majority"
        lines.append(
            f"Applying {op_label}({_transform_label(transforms[0])}, {_transform_label(transforms[1])}, {_transform_label(transforms[2])})"
        )
        lines.append(
            f"  {_transform_label(transforms[0])} of {question_bits} = {a_bits}"
        )
        lines.append(
            f"  {_transform_label(transforms[1])} of {question_bits} = {b_bits}"
        )
        lines.append(
            f"  {_transform_label(transforms[2])} of {question_bits} = {c_bits}"
        )
        if family == "CH":
            lines.append(f"  CH({a_bits}, {b_bits}, {c_bits}) = {result_bits}")
        else:
            lines.append(f"  MAJ({a_bits}, {b_bits}, {c_bits}) = {result_bits}")
    else:
        result_bits = ""
    return result_bits


def _generate_composite_trace(
    problem: Problem,
    inputs: List[str],
    outputs: List[str],
    question_bits: str,
    family: str,
    transforms: Tuple[int, ...],
) -> str:
    """Generate a clean trace for a composite rule."""
    lines: List[str] = []
    lines.append(
        "We need to deduce the transformation by matching the example outputs."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    # Show examples
    lines.append("Output examples")
    for inp, out in zip(inputs, outputs):
        lines.append(f"  {inp} -> {out}")
    lines.append("")

    # Try the family
    lines.append(f"Trying composite rule: {family}")
    if family in PAIR_FAMILIES:
        lines.append(
            f"  {family}({_transform_label(transforms[0])}(x), {_transform_label(transforms[1])}(x))"
        )
    elif family in TERNARY_FAMILIES:
        op_label = "choice" if family == "CH" else "majority"
        lines.append(
            f"  {op_label}({_transform_label(transforms[0])}(x), {_transform_label(transforms[1])}(x), {_transform_label(transforms[2])}(x))"
        )
    elif family in ("I", "NOT"):
        lines.append(f"  {family}({_transform_label(transforms[0])}(x))")
    else:
        lines.append(f"  constant {family}")
    lines.append("")

    # Verify on examples
    lines.append("Verifying on examples")
    for inp, out in zip(inputs, outputs):
        x_int = _bits_str_to_int(inp)
        tv = [_apply_transform(x_int, t) for t in transforms]
        result_int = _composite_apply_byte(family, tuple(tv))
        pred = _int_to_bits_str(result_int) if result_int is not None else "?"
        match = pred == out
        lines.append(
            f"  {inp} -> predicted {pred} vs actual {out}  {'match' if match else 'mismatch'}"
        )
    lines.append("")

    # Apply to question
    result = _emit_composite_apply(lines, question_bits, family, transforms)
    lines.append("")
    lines.append("I will now return the answer in \\boxed{}")
    lines.append(f"The answer in \\boxed{{–}} is \\boxed{{{result}}}")
    return "\n".join(lines)


def reasoning_bit_manipulation(problem: Problem) -> Optional[str]:
    examples = problem.examples
    if not examples:
        return None

    outputs = [_normalize_bits(ex.output_value) for ex in examples]
    inputs = [_normalize_bits(ex.input_value) for ex in examples]
    question_bits = _normalize_bits(problem.question)

    if any(not bits for bits in outputs + inputs) or not question_bits:
        return None

    if len(outputs[0]) != N_BITS or len(inputs[0]) != N_BITS:
        return None

    if len(outputs) != len(inputs):
        return None

    # --- Expanded composite search (Q1 policy): PRIMARY solver ---
    # Run the 44-variant T0-T4 enumeration FIRST.  If a consistent rule is
    # found, emit a clean trace and return immediately.  This gives the
    # 1547/1602 blind accuracy target.  On failure, fall through to the
    # per-bit matching path unchanged (preserving the 41 problems only it
    # answers, and all behaviour on unusual inputs).
    expanded = _try_expanded_rule(inputs, outputs, question_bits)
    if expanded is not None:
        return expanded

    n_examples = len(outputs)

    # 1) Example columns.
    output_columns = [_column_bits(outputs, i) for i in range(N_BITS)]
    input_columns = [_column_bits(inputs, i) for i in range(N_BITS)]
    input_inverted = [_invert(col) for col in input_columns]

    all_records: Dict[str, List[Record]] = {name: [] for name in SECTION_ORDER}
    all_matches: Dict[str, List[List[RuleCandidate]]] = {
        name: [[] for _ in range(N_BITS)] for name in SECTION_ORDER
    }

    # Build unary records and matches.
    for out_idx, out_col in enumerate(output_columns):
        for i_col, in_col in enumerate(input_columns):
            if in_col == out_col:
                all_matches["Identity"][out_idx].append(
                    RuleCandidate("I", i_col, None, f"I{i_col}")
                )
            if input_inverted[i_col] == out_col:
                all_matches["NOT"][out_idx].append(
                    RuleCandidate("NOT", i_col, None, f"NOT{i_col}")
                )
        if out_col.count("1") == 0:
            all_matches["Constant"][out_idx].append(
                RuleCandidate("0", None, None, "C0")
            )
        if out_col.count("1") == n_examples:
            all_matches["Constant"][out_idx].append(
                RuleCandidate("1", None, None, "C1")
            )

    # Build unary raw records.
    for label, col in zip([str(i) for i in range(N_BITS)], input_columns):
        matches = tuple(i for i, oc in enumerate(output_columns) if col == oc)
        all_records["Identity"].append(
            Record(
                label=label,
                col=col,
                hash_=_column_hash(col, n_examples),
                matches=matches,
            )
        )
    for label, col in zip([str(i) for i in range(N_BITS)], input_inverted):
        matches = tuple(i for i, oc in enumerate(output_columns) if col == oc)
        all_records["NOT"].append(
            Record(
                label=label,
                col=col,
                hash_=_column_hash(col, n_examples),
                matches=matches,
            )
        )
    for val in ("0", "1"):
        col = val * n_examples
        matches = tuple(i for i, oc in enumerate(output_columns) if col == oc)
        all_records["Constant"].append(
            Record(
                label=val, col=col, hash_=_column_hash(col, n_examples), matches=matches
            )
        )

    # Build pair records (ordered by circular difference for symmetric ops).
    fam: RuleFamily
    for fam in ("XOR", "OR", "AND"):
        for circ_diff in range(1, N_BITS // 2 + 1):
            # For circ_diff == N_BITS/2, only half the circle to avoid duplicates
            n_pairs = N_BITS // 2 if circ_diff == N_BITS // 2 else N_BITS
            for a in range(n_pairs):
                b = (a + circ_diff) % N_BITS
                # Canonical pair for the operation: smaller index first
                lo, hi = min(a, b), max(a, b)
                col = _apply_family(input_columns[lo], input_columns[hi], fam)
                matches = tuple(
                    i for i, out_col in enumerate(output_columns) if col == out_col
                )
                all_records[fam].append(
                    Record(
                        label=f"{a}{b} {b}{a}",
                        col=col,
                        hash_=_column_hash(col, n_examples),
                        matches=matches,
                    )
                )
                for out_idx in matches:
                    all_matches[fam][out_idx].append(
                        RuleCandidate(fam, a, b, f"{fam}{a}{b}")
                    )
                    all_matches[fam][out_idx].append(
                        RuleCandidate(fam, b, a, f"{fam}{b}{a}")
                    )

    for fam in ("AND-NOT", "XOR-NOT", "OR-NOT"):
        for diff in range(1, N_BITS):
            for a in range(N_BITS):
                b = (a + diff) % N_BITS
                col = _apply_family(
                    input_columns[a], input_columns[b], fam, invert_second=True
                )
                matches = tuple(
                    i for i, out_col in enumerate(output_columns) if col == out_col
                )
                all_records[fam].append(
                    Record(
                        label=f"{a}{b}",
                        col=col,
                        hash_=_column_hash(col, n_examples),
                        matches=matches,
                    )
                )
                for out_idx in matches:
                    all_matches[fam][out_idx].append(
                        RuleCandidate(fam, a, b, f"{fam}{a}{b}")
                    )

    # Deterministic order for unary/constant records (pair records already ordered by diff).
    for name in ("Identity", "NOT", "Constant"):
        all_records[name].sort(key=lambda r: r.label)

    lines: List[str] = []

    # 1) header
    lines.append(
        "We need to deduce the transformation by matching the example outputs."
    )
    lines.append("I will put my final answer inside \\boxed{}.")
    lines.append("")

    # 2) output examples
    for i, out in enumerate(outputs):
        lines.append(f"Output {i}: {out}")
        for bit in range(N_BITS):
            lines.append(f"{bit} {out[bit]}")
        lines.append("")

    # 3) output bit columns
    lines.append("Output bit columns (with bitsum as hash)")
    for bit in range(N_BITS):
        lines.append(
            f"{bit} {output_columns[bit]} {_column_hash(output_columns[bit], n_examples)}"
        )

    # 4) input examples
    lines.append("")
    for i, inp in enumerate(inputs):
        lines.append(f"Input {i}: {inp}")
        for bit in range(N_BITS):
            lines.append(f"{bit} {inp[bit]}")
        lines.append("")

    # 5) Operation sections (raw data + matching + LRM)
    lines.append("When matching output")
    lines.append("x: not in operator")
    lines.append("y: wrong position")
    lines.append("")
    section_lefts: list[tuple[str, str]] = []  # (name, left_best)
    section_rights: list[tuple[str, str]] = []  # (name, right_best)

    def _add_section(name: str) -> None:
        records = all_records[name]
        per_bit = all_matches[name]
        # Raw data
        lines.append(name)
        prev_diff = None
        for rec in records:
            # Insert blank line between diff groups for pair operations
            if (
                len(rec.label) >= 2
                and rec.label[0].isdigit()
                and rec.label[1].isdigit()
            ):
                diff = (int(rec.label[1]) - int(rec.label[0])) % N_BITS
                if prev_diff is not None and diff != prev_diff:
                    lines.append("")
                prev_diff = diff
            line = f"{rec.label} {rec.col} {rec.hash_}"
            if rec.matches:
                line += " match " + " ".join(str(i) for i in rec.matches)
            lines.append(line)
        lines.append("")
        # Matching: per output bit, which candidates match
        lines.append("Matching output")
        for i in range(N_BITS):
            cands = per_bit[i]
            if cands:

                def _compact(c: RuleCandidate) -> str:
                    if c.primary is not None and c.secondary is not None:
                        return f"{c.primary}{c.secondary}"
                    if c.primary is not None:
                        return str(c.primary)
                    return c.expr

                lines.append(f"{i} " + " ".join(_compact(c) for c in cands))
            else:
                lines.append(f"{i} absent")
        lines.append("")
        left_lines, left_best, right_lines, right_best = _lr_from_matches(per_bit)
        section_lefts.append((name, left_best))
        section_rights.append((name, right_best))
        lines.append("Left")
        for ll in left_lines:
            lines.append(ll)
        lines.append(f"Best: {left_best}")
        lines.append("")
        lines.append("Right")
        for rl in right_lines:
            lines.append(rl)
        lines.append(f"Best: {right_best}")
        lines.append("")

    for name in all_records:
        _add_section(name)

    # 7) Selecting rule block.
    lines.append("Selecting")
    lines.append("")

    # Pick winners from per-section analysis
    def _parse_count(val: str) -> int:
        if val == "none":
            return 0
        try:
            return int(val.rsplit(": ", 1)[-1])
        except ValueError:
            return 0

    def _pick_winner(
        entries: list[tuple[str, str]],
    ) -> tuple[Optional[str], str, int]:
        best_name: Optional[str] = None
        best_text = "none"
        best_count = 0
        for name, val in entries:
            count = _parse_count(val)
            if count > best_count:
                best_count = count
                best_name = name
                best_text = val
        return best_name, best_text, best_count

    left_winner_name, left_winner_text, left_winner_count = _pick_winner(section_lefts)
    right_winner_name, right_winner_text, right_winner_count = _pick_winner(
        section_rights
    )

    # Get the actual left/right runs from per-section matches
    def _get_section_run(
        winner_name: Optional[str], direction: str
    ) -> List[RuleCandidate]:
        if winner_name is None:
            return []
        per_bit = all_matches[winner_name]
        if direction == "left":
            runs = _find_all_left_runs(per_bit)
        else:
            runs = _find_all_right_runs(per_bit)
        if not runs:
            return []
        best_chain, _ = max(runs, key=lambda t: len(t[0]))
        return best_chain

    left_run = _get_section_run(left_winner_name, "left")
    right_run = _get_section_run(right_winner_name, "right")

    lines.append("Lefts")
    for name, lb in section_lefts:
        lines.append(f"{name} {lb}")
    lines.append("")
    lines.append("Rights")
    for name, rb in section_rights:
        lines.append(f"{name} {rb}")
    lines.append("")
    lines.append(f"Left longest: {left_winner_count}")
    lines.append(f"Right longest: {right_winner_count}")
    lines.append("")

    def _matching_line(
        label: str,
        winner_name: Optional[str],
        entries: list[tuple[str, str]],
    ) -> str:
        parts = []
        for name, _val in entries:
            parts.append(f"{name} {'yes' if name == winner_name else 'no'}")
        return f"{label} winner: {', '.join(parts)}"

    if right_winner_count > left_winner_count:
        lines.append(_matching_line("Right", right_winner_name, section_rights))
        lines.append(_matching_line("Left", left_winner_name, section_lefts))
        lines.append("")
        lines.append(f"Best right: {right_winner_text}")
        lines.append(f"Best left: {left_winner_text}")
    else:
        lines.append(_matching_line("Left", left_winner_name, section_lefts))
        lines.append(_matching_line("Right", right_winner_name, section_rights))
        lines.append("")
        lines.append(f"Best left: {left_winner_text}")
        lines.append(f"Best right: {right_winner_text}")
    lines.append("")

    # Truncate if left + right > N_BITS: shorten the shorter one
    left_len_final = left_winner_count
    right_len_final = right_winner_count
    if left_len_final + right_len_final > N_BITS:
        if right_len_final > left_len_final:
            left_len_final = N_BITS - right_len_final
            left_run = left_run[:left_len_final]
        else:
            right_len_final = N_BITS - left_len_final
            right_run = right_run[-right_len_final:] if right_len_final else []
    left_was_truncated = left_len_final < left_winner_count
    right_was_truncated = right_len_final < right_winner_count
    trunc_left = f"Truncated left: {_format_list(left_run, with_count=True)}"
    if left_was_truncated:
        trunc_left += " truncated"
    trunc_right = (
        f"Truncated right: {_format_list(list(reversed(right_run)), with_count=True)}"
    )
    if right_was_truncated:
        trunc_right += " truncated"
    if right_winner_count > left_winner_count:
        lines.append(trunc_right)
        lines.append(trunc_left)
    else:
        lines.append(trunc_left)
        lines.append(trunc_right)
    lines.append("")

    right_start_final = N_BITS - right_len_final
    lines.append("Tentative from right")
    for i in range(N_BITS - 1, -1, -1):
        if i >= right_start_final and right_run:
            lines.append(f"{i} {right_run[i - right_start_final].expr}")
        else:
            lines.append(f"{i} pending")
    lines.append("")
    lines.append("Tentative")
    for i in range(N_BITS):
        if i < left_len_final:
            lines.append(f"{i} {left_run[i].expr}")
        elif i >= right_start_final and right_run:
            lines.append(f"{i} {right_run[i - right_start_final].expr}")
        else:
            lines.append(f"{i} pending")
    lines.append("")

    # Preferred: extrapolate left/right strides into pending slots
    def _extrap_from(
        run: List[RuleCandidate],
        bit: int,
        run_start_bit: int,
        side: str = "left",
    ) -> Optional[str]:
        if not run:
            return None
        r = run[0]
        # Derive offset from first candidate's position at run_start_bit
        # offset = primary - run_start_bit * stride (mod N_BITS), stride=1
        p = r.primary
        s = r.secondary
        if p is not None:
            p_off = (p - run_start_bit) % N_BITS
            ep = (p_off + bit) % N_BITS
        else:
            ep = None
        if s is not None:
            s_off = (s - run_start_bit) % N_BITS
            es = (s_off + bit) % N_BITS
        else:
            es = None
        if ep is not None and es is not None:
            return f"?{ep}{es}"
        if ep is not None:
            # Unary: show which slot is known
            if side == "left":
                return f"?{ep}?"
            else:
                return f"??{ep}"
        return None

    left_fam = left_run[0].family if left_run else None
    right_fam = right_run[0].family if right_run else None
    left_is_binary = left_fam in PAIR_FAMILIES if left_fam else False
    right_is_binary = right_fam in PAIR_FAMILIES if right_fam else False
    left_is_unary = left_fam in UNARY_FAMILIES if left_fam else False
    right_is_unary = right_fam in UNARY_FAMILIES if right_fam else False

    # Preferred: extrapolate from the longer side first, then fill from the other
    if right_winner_count > left_winner_count:
        # Right is longer: extrapolate from right first
        preferred: list[str] = []
        for i in range(N_BITS):
            if i >= right_start_final and right_run:
                preferred.append(right_run[i - right_start_final].expr)
            elif i < left_len_final:
                preferred.append(left_run[i].expr)
            elif right_is_binary or right_is_unary:
                preferred.append(
                    _extrap_from(right_run, i, right_start_final, "right") or "pending"
                )
            else:
                preferred.append("pending")

        lines.append("Preferred from right")
        for i in range(N_BITS - 1, -1, -1):
            lines.append(f"{i} {preferred[i]}")
        lines.append("")

        # Fill remaining pending from left; merge unary digits
        for i in range(N_BITS):
            if preferred[i] == "pending":
                if left_is_binary or left_is_unary:
                    preferred[i] = _extrap_from(left_run, i, 0, "left") or "?"
                else:
                    preferred[i] = "?"
            elif "?" in preferred[i][1:] and left_is_unary:
                el = _extrap_from(left_run, i, 0, "left")
                if el:
                    # Merge: fill unknown slots
                    merged = list(preferred[i])
                    el_chars = list(el)
                    for j in range(1, min(len(merged), len(el_chars))):
                        if merged[j] == "?" and el_chars[j] != "?":
                            merged[j] = el_chars[j]
                    preferred[i] = "".join(merged)

        lines.append("Preferred from left")
        for i in range(N_BITS):
            lines.append(f"{i} {preferred[i]}")
        lines.append("")
    else:
        # Left is longer or equal: extrapolate from left first
        preferred = []
        for i in range(N_BITS):
            if i < left_len_final:
                preferred.append(left_run[i].expr)
            elif i >= right_start_final and right_run:
                preferred.append(right_run[i - right_start_final].expr)
            elif left_is_binary or left_is_unary:
                preferred.append(_extrap_from(left_run, i, 0, "left") or "pending")
            else:
                preferred.append("pending")

        lines.append("Preferred from left")
        for i in range(N_BITS):
            lines.append(f"{i} {preferred[i]}")
        lines.append("")

        # Fill remaining pending from right; merge unary digits
        for i in range(N_BITS):
            if preferred[i] == "pending":
                if right_is_binary or right_is_unary:
                    preferred[i] = (
                        _extrap_from(right_run, i, right_start_final, "right") or "?"
                    )
                else:
                    preferred[i] = "?"
            elif "?" in preferred[i][1:] and right_is_unary:
                er = _extrap_from(right_run, i, right_start_final, "right")
                if er:
                    # Merge: fill unknown slots
                    merged = list(preferred[i])
                    er_chars = list(er)
                    for j in range(1, min(len(merged), len(er_chars))):
                        if merged[j] == "?" and er_chars[j] != "?":
                            merged[j] = er_chars[j]
                    preferred[i] = "".join(merged)

        lines.append("Preferred from right")
        for i in range(N_BITS - 1, -1, -1):
            lines.append(f"{i} {preferred[i]}")
        lines.append("")

    lines.append("Preferred")
    for i, pref in enumerate(preferred):
        if (
            pref.startswith("?")
            and len(pref) == 3
            and pref[1] != "?"
            and pref[2] != "?"
        ):
            lines.append(f"{i} {pref} ?{pref[2]}{pref[1]}")
        else:
            lines.append(f"{i} {pref}")
    lines.append("")

    # Build the final vector: left + middle selection + right
    default_cand = RuleCandidate(DEFAULT_FAMILY, None, None, "default 1")
    best: List[RuleCandidate] = [default_cand] * N_BITS

    # Place left and right runs
    for i, rc in enumerate(left_run):
        best[i] = rc
    for i, rc in enumerate(right_run):
        best[right_start_final + i] = rc

    # Fill middle (pending) slots via Matching + Perfect match logic
    lines.append("Matching")
    pending_indices: list[int] = []
    per_bit_cat: dict[str, dict[int, list[RuleCandidate]]] = {
        name: {} for name in SECTION_ORDER
    }

    for i in range(N_BITS):
        pref = preferred[i]
        if not pref.startswith("?") or pref == "?":
            lines.append(f"{i} {best[i].expr}")
            continue

        pending_indices.append(i)
        digits_str = pref[1:]
        pref_digits = [int(d) for d in digits_str if d != "?"]

        checks: list[str] = []
        for section_name in SECTION_ORDER:
            cands = all_matches[section_name][i]
            if section_name in ("Identity", "NOT"):
                found = [c for c in cands if c.primary in pref_digits]
                if found:
                    checks.append(section_name + " " + " ".join(c.expr for c in found))
                    per_bit_cat[section_name][i] = found
                else:
                    checks.append(f"{section_name} absent")
            elif section_name == "Constant":
                if cands:
                    checks.append("Constant " + " ".join(c.expr for c in cands))
                    per_bit_cat["Constant"][i] = list(cands)
                else:
                    checks.append("Constant absent")
            else:
                found_c: Optional[RuleCandidate] = None
                # Try both orderings; prefer the first (as shown in Preferred)
                orderings = []
                want_p = int(pref[1]) if len(pref) > 1 and pref[1] != "?" else None
                want_s = int(pref[2]) if len(pref) > 2 and pref[2] != "?" else None
                orderings.append((want_p, want_s))
                if want_p is not None and want_s is not None and want_p != want_s:
                    orderings.append((want_s, want_p))
                for wp, ws in orderings:
                    for c in cands:
                        if (wp is None or c.primary == wp) and (
                            ws is None or c.secondary == ws
                        ):
                            found_c = c
                            break
                    if found_c is not None:
                        break
                if found_c is not None:
                    checks.append(found_c.expr)
                    per_bit_cat[section_name][i] = [found_c]
                else:
                    checks.append(f"{section_name} absent")
        if (
            pref.startswith("?")
            and len(pref) == 3
            and pref[1] != "?"
            and pref[2] != "?"
        ):
            pref_display = f"{pref} ?{pref[2]}{pref[1]}"
        else:
            pref_display = pref
        lines.append(f"{i} {pref_display} - {', '.join(checks)}")
    lines.append("")

    # Perfect match: first category that covers ALL pending bits wins
    lines.append("Perfect match")
    chosen_cat: Optional[str] = None
    for cat in SECTION_ORDER:
        is_perfect = (
            chosen_cat is None
            and bool(pending_indices)
            and all(i in per_bit_cat[cat] for i in pending_indices)
        )
        lines.append(f"{cat} {'yes' if is_perfect else 'no'}")
        if is_perfect:
            chosen_cat = cat
    lines.append("")

    # Matched: use perfect-match category to fill pending slots
    pending_set = set(pending_indices)
    lines.append("Matched")
    for i in range(N_BITS):
        if i in pending_set:
            if chosen_cat and i in per_bit_cat[chosen_cat]:
                best[i] = per_bit_cat[chosen_cat][i][0]
                lines.append(f"{i} {best[i].expr}")
            else:
                # No perfect match — list all candidates for this slot
                all_cands: list[RuleCandidate] = []
                for name in SECTION_ORDER:
                    if i in per_bit_cat[name]:
                        all_cands.extend(per_bit_cat[name][i])
                if all_cands:
                    lines.append(f"{i} " + " ".join(c.expr for c in all_cands))
                    best[i] = all_cands[0]
                else:
                    lines.append(f"{i} none")
                    best[i] = default_cand
        else:
            lines.append(f"{i} {best[i].expr}")
    lines.append("")

    # Check if we have any non-default rules
    if all(r.is_default for r in best):
        return None

    # Composite rule fallback: if the per-bit matcher found any defaults
    # or any constant-0/1 results (i.e., the rule is composite like a
    # shift/rotation-based op that the per-bit matcher cannot express),
    # try the composite-rule search. If found, return a clean trace for
    # it. This keeps existing well-matched per-bit traces byte-stable
    # (no defaults -> unchanged).
    n_defaults = sum(1 for r in best if r.is_default)
    n_constants = sum(1 for r in best if r.family in CONSTANT_FAMILIES)
    if n_defaults + n_constants >= 1:
        inputs_int = [_bits_str_to_int(bits) for bits in inputs]
        outputs_int = [_bits_str_to_int(bits) for bits in outputs]
        composite = _try_composite_rule(inputs_int, outputs_int)
        if composite is not None:
            family, transforms = composite
            trace = _generate_composite_trace(
                problem, inputs, outputs, question_bits, family, transforms
            )
            return trace

    lines.append("Selected")
    for i, rule in enumerate(best):
        lines.append(f"{i} {rule.expr}")

    # 8) Apply to question.
    lines.append("")
    _emit_apply(lines, question_bits, best)

    return "\n".join(lines)
