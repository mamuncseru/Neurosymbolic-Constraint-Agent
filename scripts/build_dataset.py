"""Assemble the final 25-problem set from the verified pools.

Composition is 10 zebra + 10 ordering + 5 unsatisfiable.

**Why the UNSAT family exists.** It is the one family where the solver can do
something the LLM structurally cannot: *prove a negative*. An LLM asked whether
an over-constrained puzzle has a solution can only fail to find one, which is
not the same claim and is not checkable. Z3 returns `unsat` as a decision. If
the neurosymbolic arm has an advantage anywhere, it should be largest here — and
if it is not, that is worth knowing.

**Why they are derived rather than written.** Public sources were chosen so the
benchmark could not be unconsciously shaped to suit Z3, and hand-authoring five
problems would give that back. So each UNSAT problem is produced mechanically:
take a puzzle whose unique solution is already verified, and append one extra
clue that contradicts that solution. The result is provably unsatisfiable — and
proved so here, not assumed — while every word of the original stays as its
authors wrote it. The added clue is drawn from the source's own vocabulary, so
nothing marks these as different in style.

The contradicting clue is chosen to be *plausible*. A clue like "Arnold is in
house 3" reads exactly like every other clue, and the puzzle only collapses
several inferences later. That is the honest test: an UNSAT problem that
announces itself in the first sentence measures nothing.
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from z3 import And, Distinct, Int, Solver, sat, unsat  # noqa: E402

from nsa.dataset import Problem, load, save  # noqa: E402

ORDINAL_WORDS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


@dataclass
class Contradiction:
    """A derived UNSAT problem, carrying the facts needed to prove it so.

    The proof takes these fields directly rather than re-reading the clue back
    out of the generated text. Parsing your own output to verify your own output
    is a loop that can agree with itself while both halves are wrong.
    """

    problem: Problem
    wrong: int
    obj: str = ""
    attr: str = ""
    value: str = ""


def _zebra_contradiction(p: Problem, rng: random.Random) -> "Contradiction | None":
    """Append a clue placing some attribute value in the wrong house."""
    assert p.answer is not None
    n_houses = len({k.split("_", 1)[0] for k in p.answer_keys})
    keys = sorted(p.answer)
    rng.shuffle(keys)
    for key in keys:
        house = int(key[len("house") :].split("_", 1)[0])
        value = p.answer[key]
        wrong = rng.choice([h for h in range(1, n_houses + 1) if h != house])
        clue_no = p.nl.count("\n") and _next_clue_number(p.nl)
        if not clue_no:
            return None
        added = f"{clue_no}. {value.capitalize()} is in the {ORDINAL_WORDS[wrong]} house."
        nl = _append_clue(p.nl, added)
        return Contradiction(Problem(
            id=p.id.replace("zebra-", "unsat-zebra-"),
            source=p.source + " +contradiction",
            family="unsat",
            nl=nl,
            answer_keys=p.answer_keys,
            satisfiable=False,
            difficulty=p.difficulty,
            answer=None,
            notes=(
                f"Derived from a verified satisfiable puzzle by appending clue "
                f"{clue_no}, which places '{value}' in house {wrong} where the "
                f"unique solution requires house {house}. Unsatisfiability is "
                f"proved below, not assumed."
            ),
        ), attr=key.split("_", 1)[1], value=value, wrong=wrong)
    return None


# How each axis words an absolute position, so a derived clue reads like the
# source's own text. Using a generic "is in position N" instead would give the
# UNSAT family a stylistic tell that an arm could learn without reasoning.
_AXIS_PHRASING = {
    "position": lambda o, k, n: (
        f"The {o} is the leftmost."
        if k == 1
        else f"The {o} is the rightmost."
        if k == n
        else f"The {o} is the {ORDINAL_WORDS[k]} from the left."
    ),
    "finish": lambda o, k, n: (
        f"{o} finished last." if k == n else f"{o} finished {ORDINAL_WORDS[k]}."
    ),
    "price": lambda o, k, n: (
        f"The {o} are the cheapest."
        if k == 1
        else f"The {o} are the most expensive."
        if k == n
        else f"The {o} are the {ORDINAL_WORDS[k]}-cheapest."
    ),
    "age": lambda o, k, n: (
        f"The {o} is the oldest."
        if k == 1
        else f"The {o} is the newest."
        if k == n
        else f"The {o} is the {ORDINAL_WORDS[k]}-oldest."
    ),
}


def _ordering_contradiction(p: Problem, rng: random.Random) -> "Contradiction | None":
    """Append a statement pinning an object to the wrong position.

    Prefers an object whose position the original text never states outright.
    Contradicting an explicitly pinned object produces two adjacent sentences
    that disagree, which any reader spots without reasoning — and an UNSAT
    problem that announces itself in one line measures nothing. Choosing an
    object whose position is only *derivable* means the contradiction surfaces
    several inferences in, which is the case worth testing.
    """
    assert p.answer is not None
    n = len(p.answer_keys)
    axis = p.id.split("-")[1]
    phrase = _AXIS_PHRASING.get(axis)
    if phrase is None:
        return None

    body, _, tail = p.nl.rpartition("\n\nGive the position")
    if not body:
        return None

    # Objects the original pins absolutely: contradicting these is too easy.
    #
    # The intro sentence is dropped before this scan. It names every object
    # ("there were seven golfers: Joe, Dan, ...") and contains no relational
    # words, so including it marks *everything* as pinned, empties the
    # candidate set, and silently falls back to an arbitrary choice. That
    # produced "Mel finished last. Mel finished third." — a contradiction
    # visible without reading the rest of the puzzle.
    sentences = [s for s in body.split(". ")[1:] if s.strip()]
    relational = (" than ", " above ", " below ", " to the left of ", " to the right of ")
    pinned = {
        o
        for o in p.answer_keys
        if any(o in sent and not any(w in sent for w in relational) for sent in sentences)
    }
    candidates = [o for o in p.answer_keys if o not in pinned]
    if not candidates:
        # Every object is already pinned, so any contradiction here is a
        # one-line giveaway. Skip the donor rather than emit a weak problem;
        # there are far more donors than the five slots need.
        return None
    obj = rng.choice(sorted(candidates))
    true_pos = int(p.answer[obj])
    wrong = rng.choice([i for i in range(1, n + 1) if i != true_pos])

    added = " " + phrase(obj, wrong, n)
    nl = body + added + "\n\nGive the position" + tail
    return Contradiction(Problem(
        id=p.id.replace("bbh-", "unsat-bbh-"),
        source=p.source + " +contradiction",
        family="unsat",
        nl=nl,
        answer_keys=p.answer_keys,
        satisfiable=False,
        difficulty=p.difficulty,
        answer=None,
        notes=(
            f"Derived from a verified satisfiable problem by appending a "
            f"statement placing '{obj}' at position {wrong}, where the unique "
            f"solution requires {true_pos}. Unsatisfiability is proved below."
        ),
    ), obj=obj, wrong=wrong)


def _next_clue_number(nl: str) -> int | None:
    nums = [
        int(line.split(".", 1)[0])
        for line in nl.splitlines()
        if line.strip() and line.strip()[0].isdigit() and "." in line
    ]
    return max(nums) + 1 if nums else None


def _append_clue(nl: str, clue: str) -> str:
    """Insert after the last numbered clue, before any trailing instruction."""
    lines = nl.splitlines()
    last = max(
        i
        for i, line in enumerate(lines)
        if line.strip() and line.strip()[0].isdigit() and "." in line
    )
    return "\n".join(lines[: last + 1] + [clue] + lines[last + 1 :])


def prove_unsat_zebra(original: Problem, c: Contradiction) -> bool:
    """Independently confirm the derived puzzle has no solution.

    The original admits exactly one assignment (proved during curation), so
    "the original constraints" is faithfully represented by pinning every
    variable to that assignment. Adding a clue that excludes it must yield
    `unsat`; anything else means the derivation is not what it claims.
    """
    assert original.answer is not None
    values = original.answer
    houses = sorted({int(k[len("house"):].split("_", 1)[0]) for k in values})
    attrs = sorted({k.split("_", 1)[1] for k in values})

    pos: dict[tuple[str, str], object] = {}
    s = Solver()
    for attr in attrs:
        group = []
        for h in houses:
            v = values[f"house{h}_{attr}"]
            var = Int(f"{attr}_{v}".replace(" ", "_"))
            pos[(attr, v)] = var
            s.add(And(var >= min(houses), var <= max(houses)))
            group.append(var)
        s.add(Distinct(group))
    for h in houses:
        for attr in attrs:
            s.add(pos[(attr, values[f"house{h}_{attr}"])] == h)

    s.add(pos[(c.attr, c.value)] == c.wrong)
    return s.check() == unsat


def prove_unsat_ordering(original: Problem, c: Contradiction) -> bool:
    assert original.answer is not None
    n = len(original.answer_keys)
    rank = {o: Int(f"r_{i}") for i, o in enumerate(original.answer_keys)}
    s = Solver()
    for v in rank.values():
        s.add(And(v >= 1, v <= n))
    s.add(Distinct(list(rank.values())))
    for o, v in rank.items():
        s.add(v == int(original.answer[o]))
    s.add(rank[c.obj] == c.wrong)
    return s.check() == unsat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zebra", type=int, default=10)
    ap.add_argument("--ordering", type=int, default=10)
    ap.add_argument("--unsat", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20260728)
    ap.add_argument("--out", default=str(ROOT / "data" / "problems.jsonl"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    zebra_pool = load(ROOT / "data" / "zebra_pool.jsonl")
    bbh_pool = load(ROOT / "data" / "bbh_pool.jsonl")

    def spread(pool: list[Problem], k: int) -> list[Problem]:
        """Take k problems spread across difficulties, deterministically."""
        by_diff: dict[str, list[Problem]] = {}
        for p in sorted(pool, key=lambda x: x.id):
            by_diff.setdefault(p.difficulty, []).append(p)
        for group in by_diff.values():
            rng.shuffle(group)
        out: list[Problem] = []
        while len(out) < k and any(by_diff.values()):
            for diff in sorted(by_diff):
                if by_diff[diff] and len(out) < k:
                    out.append(by_diff[diff].pop())
        return out

    chosen = spread(zebra_pool, args.zebra) + spread(bbh_pool, args.ordering)

    # --- UNSAT family, derived from problems NOT already selected ---------
    used = {p.id for p in chosen}
    unsat_problems: list[Problem] = []
    donors = [p for p in zebra_pool + bbh_pool if p.id not in used]
    rng.shuffle(donors)
    for donor in donors:
        if len(unsat_problems) >= args.unsat:
            break
        if donor.family == "zebra":
            c = _zebra_contradiction(donor, rng)
            prove = prove_unsat_zebra
        else:
            c = _ordering_contradiction(donor, rng)
            prove = prove_unsat_ordering
        if c is None:
            continue
        if not prove(donor, c):
            print(f"  ! {donor.id}: contradiction did not prove unsat, skipping")
            continue
        unsat_problems.append(c.problem)

    problems = chosen + unsat_problems
    if len(problems) != args.zebra + args.ordering + args.unsat:
        print(f"WARNING: assembled {len(problems)} problems, not the requested total")

    save(problems, args.out)
    print(f"wrote {len(problems)} problems to {args.out}\n")
    counts: dict[tuple[str, str], int] = {}
    for p in problems:
        counts[(p.family, p.difficulty)] = counts.get((p.family, p.difficulty), 0) + 1
    print(f"{'family':<12}{'difficulty':<12}count")
    for (fam, diff), c in sorted(counts.items()):
        print(f"{fam:<12}{diff:<12}{c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
