"""Structurally diverse cryptarithm candidate generator (guess + deduce).

The generator evaluates operators with its OWN implementations (below) so the
later verification by the independent solver (`reasoners/cryptarithm_v2.py`,
run blind with ``expected_answer=None``) is a genuine cross-check rather than
a tautology.

Benchmark semantics mirrored here (established by the repo's mining work):
- a problem is a set of facts ``LOpR = OUT`` where ``L``/``R`` are two
  encrypted digit symbols each, ``Op`` is an opaque operator symbol and
  ``OUT`` is the encrypted result; a leading ``-`` is a literal sign;
- a global per-problem preprocess branch in {none, swap, rev, revswap}:
  ``rev*`` reads both operands digit-reversed, ``*swap`` reverses the digits
  of the result string;
- ``cryptarithm_deduce``: the query operator symbol appears in the examples;
- ``cryptarithm_guess``: the query operator symbol never appears in the
  examples (the operation must be guessed by consensus).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from pool_common import (
    DIGIT_SYMBOL_ALPHABET,
    cryptarithm_prompt,
)

OP_NAMES = [
    "add",
    "add+1",
    "add-1",
    "sub",
    "rsub",
    "abs_sub",
    "neg_abs",
    "maxmod",
    "amodb",
    "bmoda",
    "gcd",
    "lcm",
    "mul",
    "mul+1",
    "mul-1",
    "concat",
    "rconcat",
    "concat_nopad",
    "rconcat_nopad",
    "tag_absdiff",
]
CONCAT_FAMILY = {"concat", "rconcat", "concat_nopad", "rconcat_nopad"}
BRANCHES = ("none", "swap", "rev", "revswap")

# Extra operator symbols never used as digit symbols in a generated problem.
PURE_OP_SYMBOLS = list("-+*/")


def op_eval(op: str, a: int, b: int, c: int | None = None):
    """Independent generator-side operator evaluation (not solver code)."""
    if op == "add":
        return a + b
    if op == "add+1":
        return a + b + 1
    if op == "add-1":
        return a + b - 1
    if op == "sub":
        return a - b
    if op == "rsub":
        return b - a
    if op == "abs_sub":
        return abs(a - b)
    if op == "neg_abs":
        return -abs(a - b)
    if op == "maxmod":
        lo, hi = min(a, b), max(a, b)
        return None if lo == 0 else hi % lo
    if op == "amodb":
        return None if b == 0 else a % b
    if op == "bmoda":
        return None if a == 0 else b % a
    if op == "gcd":
        return math.gcd(a, b)
    if op == "lcm":
        return math.lcm(a, b)
    if op == "mul":
        return a * b
    if op == "mul+1":
        return a * b + 1
    if op == "mul-1":
        return a * b - 1
    if op == "concat":
        return f"{a:02d}{b:02d}"
    if op == "rconcat":
        return f"{b:02d}{a:02d}"
    if op == "concat_nopad":
        return f"{a}{b}"
    if op == "rconcat_nopad":
        return f"{b}{a}"
    if op == "tag_absdiff":
        return None if c is None else f"{c}{abs(a - b)}"
    raise ValueError(op)


def apply_branch_to_result(raw, branch: str) -> str:
    s = str(raw)
    if branch in ("swap", "revswap"):
        sign = "-" if s.startswith("-") else ""
        body = s[1:] if sign else s
        s = sign + body[::-1]
    return s


@dataclass
class Candidate:
    category: str
    template_family: str
    difficulty: str
    branch: str
    mapping: dict[int, str]  # digit -> symbol (full bijection)
    ops: dict[str, str]  # op symbol -> op name (incl. hidden query op)
    examples: list[tuple[str, str]]  # (input5, output) display strings
    question: str
    answer: str  # encrypted, may have literal leading '-'
    features: dict = field(default_factory=dict)

    def prompt(self) -> str:
        return cryptarithm_prompt(self.examples, self.question)

    def operator_family(self) -> str:
        return "+".join(sorted(set(self.ops.values())))


class GenError(Exception):
    pass


def _two_digit_syms(value: int, mapping: dict[int, str], branch: str) -> str:
    """Display string for a two-digit operand value under the branch."""
    if not 0 <= value <= 99:
        raise GenError("operand out of range")
    d10, d1 = divmod(value, 10)
    disp = mapping[d10] + mapping[d1]
    if branch in ("rev", "revswap"):
        disp = disp[::-1]
    return disp


def _encode_result(raw, mapping: dict[int, str], branch: str) -> str:
    s = apply_branch_to_result(raw, branch)
    sign = "-" if s.startswith("-") else ""
    body = s[1:] if sign else s
    if len(body) > 4 or len(body) == 0:
        raise GenError("result length out of benchmark range")
    return sign + "".join(mapping[int(ch)] for ch in body)


def _fact(
    op_sym: str, op: str, a: int, b: int, mapping, branch, op_digit: int | None = None
) -> tuple[str, str]:
    raw = op_eval(op, a, b, op_digit)
    if raw is None:
        raise GenError("undefined op result")
    out = _encode_result(raw, mapping, branch)
    inp = (
        _two_digit_syms(a, mapping, branch)
        + op_sym
        + _two_digit_syms(b, mapping, branch)
    )
    return inp, out


def _exposed_symbols(examples: list[tuple[str, str]], question: str) -> set[str]:
    syms: set[str] = set()
    for i, o in examples:
        syms.update(i[:2] + i[3:])
        syms.update(o.lstrip("-"))
    syms.update(question[0] + question[1] + question[3] + question[4])
    return syms


def simulate_blind_query_answers(cand: Candidate) -> list[str]:
    """Replicate the solver's query-answer enumeration for the TRUE mapping.

    Used as a fast generator-side pre-filter for guess consensus problems.
    The authoritative check is still the blind run of ``solve_v2``.
    """
    exposed = _exposed_symbols(cand.examples, cand.question)
    sym_to_digit = {s: d for d, s in cand.mapping.items() if s in exposed}
    digit_to_sym = {d: s for s, d in sym_to_digit.items()}
    q = cand.question
    q_left, q_right = q[:2], q[3:]
    if cand.branch in ("rev", "revswap"):
        q_left, q_right = q_left[::-1], q_right[::-1]
    try:
        a = sym_to_digit[q_left[0]] * 10 + sym_to_digit[q_left[1]]
        b = sym_to_digit[q_right[0]] * 10 + sym_to_digit[q_right[1]]
    except KeyError:
        raise GenError("query operand symbol unexposed (pre-filter scope)")
    answers: list[str] = []

    def render(raw, extra: dict[int, str] | None = None) -> str | None:
        s = apply_branch_to_result(raw, cand.branch)
        sign = "-" if s.startswith("-") else ""
        body = s[1:] if sign else s
        table = dict(digit_to_sym)
        if extra:
            table.update(extra)
        parts = []
        for ch in body:
            sym = table.get(int(ch))
            if sym is None:
                return None
            parts.append(sym)
        return sign + "".join(parts)

    # NOTE: solve_v2 dedupes per (answer, op_name) within a solution, so
    # tag_absdiff contributes at most one vote even with many free digits.
    seen: set[tuple[str, str]] = set()
    for op in OP_NAMES:
        if op == "tag_absdiff":
            free = [d for d in range(10) if d not in digit_to_sym]
            for c in free:
                raw = op_eval(op, a, b, c)
                r = render(raw, {c: q[2]})
                if r is not None and (r, op) not in seen:
                    seen.add((r, op))
                    answers.append(r)
            continue
        raw = op_eval(op, a, b)
        if raw is None:
            continue
        r = render(raw)
        if r is not None and (r, op) not in seen:
            seen.add((r, op))
            answers.append(r)
    return answers


def consensus_answer(answers: list[str]) -> str | None:
    """Selection rule mirroring solve_v2: unique, else >=2, >second, >=50%."""
    if not answers:
        return None
    from collections import Counter

    counts = Counter(answers)
    if len(counts) == 1:
        return answers[0]
    (best, bc), *rest = counts.most_common()
    second = rest[0][1] if rest else 0
    if bc >= 2 and bc > second and bc >= len(answers) * 0.5:
        return best
    return None


# ---------------------------------------------------------------------------
# Recipes (template families)
# ---------------------------------------------------------------------------

DEDUCE_RECIPES = [
    # (name, weight, ops pool, n_ops choices, branch weights, difficulty)
    (
        "core_arith",
        3.0,
        ["add", "sub", "mul", "rsub", "abs_sub"],
        (2, 3),
        {"none": 1.0},
        "easy",
    ),
    (
        "offset_ops",
        2.0,
        ["add+1", "add-1", "mul+1", "mul-1", "add", "mul"],
        (2, 3),
        {"none": 0.8, "revswap": 0.2},
        "medium",
    ),
    (
        "rare_mod",
        2.5,
        ["gcd", "amodb", "bmoda", "maxmod", "lcm", "mul"],
        (2, 3),
        {"none": 1.0},
        "hard",
    ),
    (
        "concat_mix",
        1.5,
        ["concat", "rconcat", "concat_nopad", "rconcat_nopad", "add", "sub", "mul"],
        (2, 3),
        {"none": 0.7, "swap": 0.3},
        "medium",
    ),
    (
        "neg_heavy",
        1.5,
        ["sub", "rsub", "neg_abs", "mul-1", "add-1", "mul"],
        (2, 3),
        {"none": 0.8, "revswap": 0.2},
        "medium",
    ),
    (
        "swap_branch",
        1.5,
        ["add", "sub", "mul", "add+1", "abs_sub"],
        (2, 3),
        {"swap": 1.0},
        "hard",
    ),
    (
        "rev_branch",
        1.5,
        ["add", "sub", "mul", "rsub", "mul+1"],
        (2, 3),
        {"rev": 1.0},
        "hard",
    ),
    (
        "revswap_branch",
        1.5,
        ["add", "sub", "mul", "abs_sub", "add-1"],
        (2, 3),
        {"revswap": 1.0},
        "hard",
    ),
    (
        "tag_ternary",
        1.0,
        ["tag_absdiff", "add", "mul", "sub"],
        (2, 3),
        {"none": 1.0},
        "hard",
    ),
    (
        "single_op",
        1.0,
        ["mul", "add", "sub", "gcd", "lcm", "concat_nopad"],
        (1,),
        {"none": 0.7, "swap": 0.15, "rev": 0.15},
        "easy",
    ),
    (
        "triple_rare",
        1.0,
        [
            "gcd",
            "lcm",
            "maxmod",
            "amodb",
            "bmoda",
            "neg_abs",
            "tag_absdiff",
            "mul",
            "add",
        ],
        (3,),
        {"none": 0.8, "revswap": 0.2},
        "hard",
    ),
]

GUESS_RECIPES = [
    # consensus-shaped recipes; hidden op pool is the coincidence cluster
    (
        "guess_zero_cluster",
        3.0,
        ["sub", "rsub", "abs_sub", "neg_abs", "maxmod", "amodb", "bmoda"],
        "a_eq_b_zero",
    ),
    (
        "guess_concat_cluster",
        2.0,
        ["concat", "rconcat", "concat_nopad", "rconcat_nopad"],
        "a_eq_b_concat",
    ),
    (
        "guess_subdiff_cluster",
        2.5,
        ["sub", "abs_sub", "maxmod", "amodb"],
        "sub_cluster",
    ),
    ("guess_tight_render", 2.0, OP_NAMES, "tight_render"),
    ("guess_tag", 1.0, ["tag_absdiff"], "tag"),
]


def _weighted_choice(rng: random.Random, items, weights):
    return rng.choices(items, weights=weights, k=1)[0]


def _sample_mapping(rng: random.Random) -> dict[int, str]:
    syms = rng.sample(DIGIT_SYMBOL_ALPHABET, 10)
    return {d: s for d, s in enumerate(syms)}


def _sample_op_symbols(rng: random.Random, n: int, mapping, allow_digit_sym=False):
    pool = [s for s in PURE_OP_SYMBOLS if s not in mapping.values()]
    rng.shuffle(pool)
    return pool[:n]


def _operand_for(rng: random.Random, op: str, pinning: bool) -> tuple[int, int]:
    """Sample operands; *pinning* asks for high-information facts."""
    for _ in range(200):
        a, b = rng.randrange(100), rng.randrange(100)
        if op in ("mul", "mul+1", "mul-1"):
            if pinning and a * b < 1000:
                continue
            if a * b > 9999:
                continue
        if op in ("amodb",) and b == 0:
            continue
        if op in ("bmoda",) and a == 0:
            continue
        if op == "maxmod" and min(a, b) == 0:
            continue
        if op == "lcm" and math.lcm(a, b) > 9999:
            continue
        return a, b
    raise GenError("operand sampling failed")


def gen_deduce(rng: random.Random) -> Candidate:
    name, _, op_pool, n_ops_choices, branch_w, diff = _weighted_choice(
        rng, DEDUCE_RECIPES, [r[1] for r in DEDUCE_RECIPES]
    )
    branch = _weighted_choice(rng, list(branch_w), list(branch_w.values()))
    n_ops = rng.choice(n_ops_choices)
    mapping = _sample_mapping(rng)
    pool = list(dict.fromkeys(op_pool))
    rng.shuffle(pool)
    chosen_ops = pool[:n_ops]
    if name == "tag_ternary" and "tag_absdiff" not in chosen_ops:
        chosen_ops[0] = "tag_absdiff"
    op_syms = _sample_op_symbols(rng, n_ops, mapping)
    if len(op_syms) < n_ops:
        raise GenError("not enough operator symbols")
    ops: dict[str, str] = {}
    tag_digits: dict[str, int] = {}
    for sym, op in zip(op_syms, chosen_ops):
        if op == "tag_absdiff":
            # ternary op symbol must itself be a digit symbol
            c = rng.randrange(10)
            sym = mapping[c]
            tag_digits[sym] = c
        ops[sym] = op
    n_examples = rng.choice([3, 4, 4, 5, 5])

    examples: list[tuple[str, str]] = []
    sym_list = list(ops)
    # every op symbol appears at least once; first fact is high-pinning
    fact_ops = [sym_list[i % len(sym_list)] for i in range(n_examples)]
    rng.shuffle(fact_ops)
    for i, op_sym in enumerate(fact_ops):
        op = ops[op_sym]
        a, b = _operand_for(rng, op, pinning=(i == 0))
        examples.append(
            _fact(op_sym, op, a, b, mapping, branch, tag_digits.get(op_sym))
        )

    q_sym = rng.choice(sym_list)
    q_op = ops[q_sym]
    qa, qb = _operand_for(rng, q_op, pinning=False)
    q_inp, q_out = _fact(q_sym, q_op, qa, qb, mapping, branch, tag_digits.get(q_sym))
    if any(q_inp == i for i, _ in examples):
        raise GenError("query duplicates an example input")
    # blind solvability requires every answer digit symbol to be exposed
    exposed = _exposed_symbols(examples, q_inp)
    if any(ch not in exposed for ch in q_out.lstrip("-")):
        raise GenError("answer digit symbol unexposed")
    feats = {
        "n_examples": n_examples,
        "n_op_symbols": n_ops,
        "negative_answer": q_out.startswith("-"),
        "n_negative_example_outputs": sum(1 for _, o in examples if o.startswith("-")),
        "answer_len": len(q_out.lstrip("-")),
        "has_4digit_output": any(len(o.lstrip("-")) == 4 for _, o in examples),
        "exposed_digit_count": len(exposed & set(mapping.values())),
        "query_operands_seen": all(
            c in _exposed_symbols(examples, examples[0][0])
            for c in q_inp[:2] + q_inp[3:]
        ),
    }
    return Candidate(
        category="cryptarithm_deduce",
        template_family=name,
        difficulty=diff,
        branch=branch,
        mapping=mapping,
        ops=ops,
        examples=examples,
        question=q_inp,
        answer=q_out,
        features=feats,
    )


def _gen_guess_support_facts(
    rng, mapping, branch, n_examples, op_syms_avail, restrict_digits: set[int] | None
):
    """Facts that pin the mapping; operands optionally restricted to a digit set."""
    support_ops = ["mul", "add", "sub", "concat_nopad", "add+1", "abs_sub", "mul+1"]
    rng.shuffle(support_ops)
    n_sup_ops = rng.choice([1, 2])
    chosen = support_ops[:n_sup_ops]
    syms = op_syms_avail[:n_sup_ops]
    ops = dict(zip(syms, chosen))
    examples = []
    fact_ops = [syms[i % len(syms)] for i in range(n_examples)]
    rng.shuffle(fact_ops)

    def sample_val():
        if restrict_digits is None:
            return rng.randrange(100)
        ds = sorted(restrict_digits)
        return rng.choice(ds) * 10 + rng.choice(ds)

    for i, op_sym in enumerate(fact_ops):
        op = ops[op_sym]
        for _ in range(300):
            a, b = sample_val(), sample_val()
            try:
                raw = op_eval(op, a, b)
                if raw is None:
                    continue
                body = str(apply_branch_to_result(raw, branch)).lstrip("-")
                if not (1 <= len(body) <= 4):
                    continue
                if restrict_digits is not None and any(
                    int(ch) not in restrict_digits for ch in body
                ):
                    continue
                if (
                    i == 0
                    and op in ("mul", "mul+1")
                    and raw is not None
                    and int(str(raw).lstrip("-") or 0) < 1000
                ):
                    continue
                examples.append(_fact(op_sym, op, a, b, mapping, branch))
                break
            except GenError:
                continue
        else:
            raise GenError("support fact sampling failed")
    return ops, examples


def gen_guess(rng: random.Random) -> Candidate:
    name, _, hidden_pool, shape = _weighted_choice(
        rng, GUESS_RECIPES, [r[1] for r in GUESS_RECIPES]
    )
    branch = _weighted_choice(
        rng, ["none", "revswap", "swap", "rev"], [0.7, 0.1, 0.1, 0.1]
    )
    mapping = _sample_mapping(rng)
    n_examples = rng.choice([3, 4, 4, 5])
    hidden_op = rng.choice(hidden_pool)

    # choose exposure restriction per recipe shape
    restrict: set[int] | None = None
    if shape in ("tight_render", "sub_cluster", "a_eq_b_concat"):
        m = rng.choice([5, 6, 7])
        restrict = set(rng.sample(range(10), m))
        if shape == "a_eq_b_concat":
            restrict.discard(0)  # keep digit 0 unexposed to kill the zero cluster

    avail_op_syms = _sample_op_symbols(rng, 3, mapping)
    if len(avail_op_syms) < 3:
        raise GenError("not enough op symbols")
    q_sym = avail_op_syms[-1]
    ops, examples = _gen_guess_support_facts(
        rng, mapping, branch, n_examples, avail_op_syms[:-1], restrict
    )

    # query operands per shape
    def pick_from(digs):
        ds = sorted(digs)
        return rng.choice(ds) * 10 + rng.choice(ds)

    exposed_digits = {
        d for d, s in mapping.items() if s in _exposed_symbols(examples, examples[0][0])
    }
    for _ in range(300):
        if shape in ("a_eq_b_zero", "a_eq_b_concat"):
            qa = qb = pick_from(exposed_digits)
            if shape == "a_eq_b_zero" and 0 not in exposed_digits:
                raise GenError("zero unexposed for zero cluster")
            if shape == "a_eq_b_concat" and qa < 10:
                continue
        elif shape == "sub_cluster":
            qa = pick_from(exposed_digits)
            qb = pick_from(exposed_digits)
            if not (0 < qb < qa < 2 * qb):
                continue
        else:
            qa, qb = pick_from(exposed_digits), pick_from(exposed_digits)
        c_digit = None
        if hidden_op == "tag_absdiff":
            free = [d for d in range(10) if d not in exposed_digits]
            if not free:
                raise GenError("no free digit for tag op")
            c_digit = rng.choice(free)
        try:
            raw = op_eval(hidden_op, qa, qb, c_digit)
            if raw is None:
                continue
            q_inp = (
                _two_digit_syms(qa, mapping, branch)
                + q_sym
                + _two_digit_syms(qb, mapping, branch)
            )
            if hidden_op == "tag_absdiff":
                s = apply_branch_to_result(raw, branch)
                body = s
                # leading char is the ternary digit, rendered as the op symbol
                rest = body[1:]
                if any(int(ch) not in exposed_digits for ch in rest):
                    continue
                q_out = q_sym + "".join(mapping[int(ch)] for ch in rest)
            else:
                s = apply_branch_to_result(raw, branch)
                bodych = s.lstrip("-")
                if not (1 <= len(bodych) <= 4):
                    continue
                if any(int(ch) not in exposed_digits for ch in bodych):
                    continue
                q_out = ("-" if s.startswith("-") else "") + "".join(
                    mapping[int(ch)] for ch in bodych
                )
        except GenError:
            continue
        cand = Candidate(
            category="cryptarithm_guess",
            template_family=name,
            difficulty={"a_eq_b_zero": "easy", "a_eq_b_concat": "medium"}.get(
                shape, "hard"
            ),
            branch=branch,
            mapping=mapping,
            ops={**ops, q_sym: hidden_op},
            examples=examples,
            question=q_inp,
            answer=q_out,
            features={
                "n_examples": n_examples,
                "n_op_symbols": len(ops),
                "hidden_op": hidden_op,
                "consensus_shape": shape,
                "negative_answer": q_out.startswith("-"),
                "answer_len": len(q_out.lstrip("-")),
                "exposed_digit_count": len(exposed_digits),
            },
        )
        # generator-side consensus pre-filter (authoritative check is solve_v2)
        sim = simulate_blind_query_answers(cand)
        if consensus_answer(sim) == cand.answer:
            return cand
    raise GenError("guess query sampling failed")


def generate(rng: random.Random, category: str):
    for _ in range(400):
        try:
            if category == "cryptarithm_deduce":
                return gen_deduce(rng)
            return gen_guess(rng)
        except GenError:
            continue
    raise GenError(f"generation saturated for {category}")
