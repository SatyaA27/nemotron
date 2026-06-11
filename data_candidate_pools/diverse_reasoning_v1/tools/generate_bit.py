"""Structurally diverse 8-bit bit-manipulation candidate generator.

Rule space intentionally matches the benchmark/reasoner-supported per-bit
semantics (`reasoners/bit_manipulation.py` families): each output bit is a
function of input bits via I / NOT / constants / AND / OR / XOR / AND-NOT /
OR-NOT / XOR-NOT / CH / MAJ. Shifts, rotations, reversals and masks are
expressed as per-bit rules (e.g. SHL(k) is I(src=bit+k) with constant 0
tails), so no unsupported semantics are introduced. Decimal/hex prompts and
signed arithmetic are NOT generated: the benchmark uses a single fixed
binary prompt template and 8-char binary answers only.

Verification is two-layered and independent of this generator:
1. an exhaustive per-bit consistency checker (in this file but enumerating
   the FULL rule space, not the sampled rule) proves the query output is
   uniquely determined by the examples within the supported rule space;
2. the production reasoner (`reasoning_bit_manipulation`) must blindly
   reproduce the embedded answer from the prompt examples.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from pool_common import bit_prompt

N_BITS = 8

# (family, arity)
FAMILIES = [
    ("I", 1),
    ("NOT", 1),
    ("C0", 0),
    ("C1", 0),
    ("AND", 2),
    ("OR", 2),
    ("XOR", 2),
    ("AND-NOT", 2),
    ("OR-NOT", 2),
    ("XOR-NOT", 2),
    ("CH", 3),
    ("MAJ", 3),
]


def eval_rule(rule: tuple, bits: str) -> str:
    fam = rule[0]
    if fam == "C0":
        return "0"
    if fam == "C1":
        return "1"
    if fam == "I":
        return bits[rule[1]]
    if fam == "NOT":
        return "1" if bits[rule[1]] == "0" else "0"
    a, b = int(bits[rule[1]]), int(bits[rule[2]])
    if fam == "AND":
        return str(a & b)
    if fam == "OR":
        return str(a | b)
    if fam == "XOR":
        return str(a ^ b)
    nb = 1 - b
    if fam == "AND-NOT":
        return str(a & nb)
    if fam == "OR-NOT":
        return str(a | nb)
    if fam == "XOR-NOT":
        return str(a ^ nb)
    c = int(bits[rule[3]])
    if fam == "CH":
        return str((a & b) | ((1 - a) & c))
    if fam == "MAJ":
        return str((a & b) | (a & c) | (b & c))
    raise ValueError(fam)


def all_rules() -> list[tuple]:
    rules: list[tuple] = [("C0",), ("C1",)]
    for s in range(N_BITS):
        rules.append(("I", s))
        rules.append(("NOT", s))
    for fam in ("AND", "OR", "XOR"):
        for a in range(N_BITS):
            for b in range(a + 1, N_BITS):
                rules.append((fam, a, b))
    for fam in ("AND-NOT", "OR-NOT", "XOR-NOT"):
        for a in range(N_BITS):
            for b in range(N_BITS):
                if a != b:
                    rules.append((fam, a, b))
    for a in range(N_BITS):
        for b in range(N_BITS):
            for c in range(N_BITS):
                if len({a, b, c}) == 3:
                    rules.append(("CH", a, b, c))
    for a in range(N_BITS):
        for b in range(a + 1, N_BITS):
            for c in range(b + 1, N_BITS):
                rules.append(("MAJ", a, b, c))
    return rules


ALL_RULES = all_rules()


def consistent_rules(examples: list[tuple[str, str]], out_bit: int) -> list[tuple]:
    """All rules in the supported space consistent with every example."""
    out: list[tuple] = []
    for rule in ALL_RULES:
        ok = True
        for inp, ex_out in examples:
            if eval_rule(rule, inp) != ex_out[out_bit]:
                ok = False
                break
        if ok:
            out.append(rule)
    return out


def query_bit_determined(
    examples: list[tuple[str, str]], query: str, out_bit: int
) -> tuple[bool, str | None]:
    """Independent ambiguity check for one output bit.

    Enumerates EVERY rule in the supported space that is consistent with all
    examples; returns (uniquely_determined, predicted_bit).
    """
    rules = consistent_rules(examples, out_bit)
    if not rules:
        return False, None
    preds = {eval_rule(rule, query) for rule in rules}
    if len(preds) != 1:
        return False, None
    return True, preds.pop()


def independent_verify(
    examples: list[tuple[str, str]], query: str, claimed_answer: str
) -> str:
    """Returns 'ok', 'ambiguous', or 'conflict'."""
    predicted = []
    for j in range(N_BITS):
        unique, bit = query_bit_determined(examples, query, j)
        if not unique:
            return "ambiguous"
        predicted.append(bit)
    return "ok" if "".join(predicted) == claimed_answer else "conflict"


# ---------------------------------------------------------------------------
# Rule-vector recipes (template families)
# ---------------------------------------------------------------------------

BOUNDARY_INPUTS = [
    "00000000",
    "11111111",
    "10000000",
    "00000001",
    "01010101",
    "10101010",
]


def _rule_vector(rng: random.Random, recipe: str) -> list[tuple]:
    rules: list[tuple] = []
    if recipe == "shift_left":
        k = rng.randint(1, 4)
        rules = [("I", j + k) if j + k < N_BITS else ("C0",) for j in range(N_BITS)]
    elif recipe == "shift_right":
        k = rng.randint(1, 4)
        rules = [("I", j - k) if j - k >= 0 else ("C0",) for j in range(N_BITS)]
    elif recipe == "rotate":
        k = rng.randint(1, 7)
        rules = [("I", (j + k) % N_BITS) for j in range(N_BITS)]
    elif recipe == "reverse":
        rules = [("I", N_BITS - 1 - j) for j in range(N_BITS)]
    elif recipe == "xor_mask":
        mask = rng.randrange(1, 255)
        rules = [
            ("NOT", j) if (mask >> (N_BITS - 1 - j)) & 1 else ("I", j)
            for j in range(N_BITS)
        ]
    elif recipe == "and_mask":
        mask = rng.randrange(1, 255)
        rules = [
            ("I", j) if (mask >> (N_BITS - 1 - j)) & 1 else ("C0",)
            for j in range(N_BITS)
        ]
    elif recipe == "or_mask":
        mask = rng.randrange(1, 255)
        rules = [
            ("C1",) if (mask >> (N_BITS - 1 - j)) & 1 else ("I", j)
            for j in range(N_BITS)
        ]
    elif recipe == "not_all":
        rules = [("NOT", j) for j in range(N_BITS)]
    elif recipe == "rotated_not":
        k = rng.randint(1, 7)
        rules = [("NOT", (j + k) % N_BITS) for j in range(N_BITS)]
    elif recipe == "mixed_binary":
        fams = ["AND", "OR", "XOR", "AND-NOT", "OR-NOT", "XOR-NOT"]
        for j in range(N_BITS):
            if rng.random() < 0.35:
                rules.append(("I", rng.randrange(N_BITS)))
            else:
                fam = rng.choice(fams)
                a, b = rng.sample(range(N_BITS), 2)
                rules.append((fam, a, b))
    elif recipe == "ch_maj_mix":
        for j in range(N_BITS):
            r = rng.random()
            if r < 0.45:
                fam = rng.choice(["CH", "MAJ"])
                a, b, c = rng.sample(range(N_BITS), 3)
                rules.append(
                    (fam, a, b, c) if fam == "CH" else ("MAJ", *sorted((a, b, c)))
                )
            elif r < 0.7:
                fam = rng.choice(["XOR", "AND", "OR"])
                a, b = sorted(rng.sample(range(N_BITS), 2))
                rules.append((fam, a, b))
            else:
                rules.append(
                    (
                        rng.choice(
                            [
                                ("I", rng.randrange(N_BITS)),
                                ("NOT", rng.randrange(N_BITS)),
                            ]
                        )
                    )
                )
    elif recipe == "constant_stripe":
        for j in range(N_BITS):
            r = rng.random()
            if r < 0.3:
                rules.append(rng.choice([("C0",), ("C1",)]))
            elif r < 0.7:
                rules.append(("I", rng.randrange(N_BITS)))
            else:
                a, b = sorted(rng.sample(range(N_BITS), 2))
                rules.append((rng.choice(["AND", "OR", "XOR"]), a, b))
    elif recipe == "notnot_window":
        # NOT run with a window of binary ops, like observed benchmark combos
        k = rng.randint(1, 3)
        for j in range(N_BITS):
            if j < 2:
                fam = rng.choice(["OR-NOT", "XOR-NOT", "AND-NOT"])
                a, b = rng.sample(range(N_BITS), 2)
                rules.append((fam, a, b))
            elif j == N_BITS - 1:
                rules.append(rng.choice([("C0",), ("C1",)]))
            else:
                rules.append(("NOT", (j + k) % N_BITS))
    elif recipe == "random_per_bit":
        for j in range(N_BITS):
            fam, arity = rng.choice(FAMILIES)
            if arity == 0:
                rules.append((fam,))
            elif arity == 1:
                rules.append((fam, rng.randrange(N_BITS)))
            elif arity == 2:
                a, b = rng.sample(range(N_BITS), 2)
                if fam in ("AND", "OR", "XOR"):
                    a, b = sorted((a, b))
                rules.append((fam, a, b))
            else:
                a, b, c = rng.sample(range(N_BITS), 3)
                if fam == "MAJ":
                    a, b, c = sorted((a, b, c))
                rules.append((fam, a, b, c))
    else:
        raise ValueError(recipe)
    return rules


RECIPES = [
    ("shift_left", 1.0, "easy"),
    ("shift_right", 1.0, "easy"),
    ("rotate", 1.5, "easy"),
    ("reverse", 0.5, "medium"),
    ("xor_mask", 1.5, "medium"),
    ("and_mask", 1.0, "medium"),
    ("or_mask", 1.0, "medium"),
    ("not_all", 0.5, "easy"),
    ("rotated_not", 1.0, "medium"),
    ("mixed_binary", 2.5, "hard"),
    ("ch_maj_mix", 2.5, "hard"),
    ("constant_stripe", 1.5, "medium"),
    ("notnot_window", 1.5, "hard"),
    ("random_per_bit", 2.0, "hard"),
]


@dataclass
class BitCandidate:
    category: str
    template_family: str
    difficulty: str
    rules: list[tuple]
    examples: list[tuple[str, str]]
    question: str
    answer: str
    features: dict = field(default_factory=dict)

    def prompt(self) -> str:
        return bit_prompt(self.examples, self.question)

    def operator_family(self) -> str:
        return "+".join(sorted({r[0].rstrip("01") or r[0] for r in self.rules}))


class GenError(Exception):
    pass


def gen_bit(rng: random.Random) -> BitCandidate:
    name, _, diff = rng.choices(RECIPES, weights=[r[1] for r in RECIPES], k=1)[0]
    rules = _rule_vector(rng, name)
    n_examples = rng.choice([7, 8, 9, 10])
    inputs: list[str] = []
    # boundary-value injection for diversity
    n_boundary = rng.choice([0, 1, 1, 2])
    pool = BOUNDARY_INPUTS[:]
    rng.shuffle(pool)
    inputs.extend(pool[:n_boundary])
    while len(inputs) < n_examples:
        v = format(rng.randrange(256), "08b")
        if v not in inputs:
            inputs.append(v)
    rng.shuffle(inputs)
    examples = [(inp, "".join(eval_rule(r, inp) for r in rules)) for inp in inputs]
    # Choose a query whose output is uniquely determined across ALL rules in
    # the supported space consistent with the examples (otherwise the problem
    # is intrinsically ambiguous and would be rejected by the verifier).
    per_bit_consistent = [consistent_rules(examples, j) for j in range(N_BITS)]
    if any(not rs for rs in per_bit_consistent):
        raise GenError("no consistent rule for some bit")
    determined: list[str] = []
    candidates_q = [format(v, "08b") for v in range(256)]
    rng.shuffle(candidates_q)
    for q in candidates_q:
        if q in inputs:
            continue
        if all(len({eval_rule(r, q) for r in rs}) == 1 for rs in per_bit_consistent):
            determined.append(q)
            if len(determined) >= 8:
                break
    if not determined:
        raise GenError("no unambiguous query exists for this example set")
    q = rng.choice(determined)
    answer = "".join(eval_rule(r, q) for r in rules)
    fams = sorted({r[0] for r in rules})
    return BitCandidate(
        category="bit_manipulation",
        template_family=name,
        difficulty=diff,
        rules=rules,
        examples=examples,
        question=q,
        answer=answer,
        features={
            "n_examples": n_examples,
            "n_boundary_inputs": n_boundary,
            "rule_families": fams,
            "n_constant_bits": sum(1 for r in rules if r[0] in ("C0", "C1")),
            "n_ternary_bits": sum(1 for r in rules if r[0] in ("CH", "MAJ")),
        },
    )


def generate(rng: random.Random):
    for _ in range(100):
        try:
            return gen_bit(rng)
        except GenError:
            continue
    raise GenError("bit generation saturated")
