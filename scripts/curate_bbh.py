"""Derive full orderings for BBH `logical_deduction`, cross-checked against BBH's own label.

BBH ships these as multiple choice: the paragraph fixes a total order over N
objects, but the published `target` names only one true statement about it
(e.g. "(A) The quail is the rightmost"). A single letter is a weak grading
target — an arm can guess it at 1/N without reasoning at all — so what is
extracted here instead is the **complete ordering**, which is what the
paragraph actually determines and what a solver naturally produces.

That means re-deriving the order locally, which raises the same question as the
zebra puzzles: why trust the derivation? Here the answer is much stronger than
uniqueness alone. Each puzzle carries an independently authored label, so the
pipeline demands three things agree before accepting a problem:

1. The constraint system has **exactly one** solution.
2. Evaluated against that solution, **exactly one** of the five options is true.
3. That option is **the one BBH published**.

A parse that mis-reads a relation has to survive all three to slip through, and
the third is not derived from anything in this file. Any disagreement rejects
the puzzle rather than being reconciled — the point of an independent check is
lost the moment you start explaining away the cases where it disagrees.

Direction conventions (`AXES` below) are the one genuinely arbitrary choice, so
they are stated to the model in the emitted problem text rather than left for
it to guess. Grading a model on whether it guessed the same convention would
measure telepathy, not reasoning.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from z3 import And, Distinct, Int, Or, Solver, sat  # noqa: E402

from nsa.dataset import Problem, save  # noqa: E402

ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4,
    "fifth": 5, "sixth": 6, "seventh": 7,
}


class ParseError(Exception):
    """This puzzle is not usable. Never a reason to guess."""


@dataclass(frozen=True)
class Axis:
    """One comparison vocabulary, and which end of it rank 1 sits at."""

    name: str
    low: str  # superlative naming rank 1
    high: str  # superlative naming rank N
    lower_than: tuple[str, ...]  # phrases meaning "closer to rank 1"
    higher_than: tuple[str, ...]  # phrases meaning "closer to rank N"
    semantics: str  # explained verbatim to the model


AXES = (
    Axis(
        "position", "leftmost", "rightmost",
        ("to the left of",), ("to the right of",),
        "position 1 is the leftmost and position {n} is the rightmost",
    ),
    Axis(
        "age", "oldest", "newest",
        ("older than",), ("newer than",),
        "position 1 is the oldest and position {n} is the newest",
    ),
    Axis(
        "price", "cheapest", "most expensive",
        ("less expensive than", "cheaper than"),
        ("more expensive than",),
        "position 1 is the cheapest and position {n} is the most expensive",
    ),
    Axis(
        "finish", "first", "last",
        ("finished above",), ("finished below",),
        "position 1 finished first and position {n} finished last",
    ),
)


def parse_objects(intro: str) -> list[str]:
    """Pull the object list out of 'there are five birds: a quail, an owl, ...'."""
    m = re.search(r":\s*(.+?)\.\s*$", intro.strip())
    if not m:
        raise ParseError("no object list found")
    body = re.sub(r",?\s+and\s+", ", ", m.group(1))
    objs = []
    for raw in body.split(","):
        o = re.sub(r"^\s*(?:an|a|the)\s+", "", raw.strip(), flags=re.I).strip()
        if o:
            objs.append(o)
    if len(objs) < 3:
        raise ParseError(f"only {len(objs)} objects parsed")
    if len(set(objs)) != len(objs):
        raise ParseError("duplicate object names")
    return objs


def find_object(text: str, objects: list[str]) -> str:
    """Longest-match an object name inside a fragment, or refuse."""
    hits = [o for o in objects if re.search(rf"(?<!\w){re.escape(o)}(?!\w)", text, re.I)]
    if not hits:
        raise ParseError(f"no object named in {text!r}")
    longest = max(len(o) for o in hits)
    hits = [o for o in hits if len(o) == longest]
    if len(hits) != 1:
        raise ParseError(f"ambiguous object reference in {text!r}: {hits}")
    return hits[0]


def pick_axis(body: str) -> Axis:
    """Choose the axis whose vocabulary the paragraph actually uses."""
    matches = [
        ax
        for ax in AXES
        if any(p in body for p in ax.lower_than + ax.higher_than)
        or ax.low in body
        or ax.high in body
    ]
    if len(matches) != 1:
        raise ParseError(f"axis is ambiguous or absent ({[a.name for a in matches]})")
    return matches[0]


def _superlative_rank(frag: str, ax: Axis, n: int) -> int | None:
    """Resolve 'the second-newest' / 'the third from the left' to a rank."""
    f = frag.lower()

    # "<ordinal> from the left|right"
    m = re.search(r"(\w+)\s+from the (left|right)", f)
    if m and m.group(1) in ORDINALS:
        k = ORDINALS[m.group(1)]
        return k if m.group(2) == "left" else n + 1 - k

    # "<ordinal>-to-<superlative>", e.g. "third-to-last", "second-to-last".
    # This must precede the bare-superlative rule below: "third-to-last"
    # contains "last", so testing bare superlatives first silently resolves it
    # to rank n. That bug produced a wrong ordering that still satisfied every
    # constraint, and only the cross-check against BBH's published label caught
    # it — which is the entire argument for keeping that check.
    for word, k in ORDINALS.items():
        m = re.search(rf"(?<!\w){word}[-\s]+to[-\s]+(\w+)", f)
        if m:
            end = m.group(1)
            if end == ax.high:
                return n + 1 - k
            if end == ax.low:
                return k
            raise ParseError(f"unknown '{word}-to-{end}' anchor in {frag!r}")

    # "<ordinal>-<superlative>" or "<ordinal> <superlative>", e.g. second-newest
    for word, k in ORDINALS.items():
        if re.search(rf"(?<!\w){word}[-\s]+{re.escape(ax.high)}", f):
            return n + 1 - k
        if re.search(rf"(?<!\w){word}[-\s]+{re.escape(ax.low)}", f):
            return k

    # bare superlatives
    if re.search(rf"(?<!\w){re.escape(ax.high)}(?!\w)", f):
        return n
    if re.search(rf"(?<!\w){re.escape(ax.low)}(?!\w)", f):
        return 1

    # bare ordinal, as in golf: "finished third"
    if ax.name == "finish":
        for word, k in ORDINALS.items():
            if re.search(rf"finished\s+{word}(?!\w)", f):
                return k
    return None


def statement_constraint(sent: str, objects: list[str], rank: dict, ax: Axis, n: int):
    """Turn one statement into a Z3 constraint, or refuse it."""
    s = sent.strip().rstrip(".")
    if not s:
        raise ParseError("empty statement")

    # Relational forms first: they mention two objects.
    for phrase, direction in [(p, -1) for p in ax.lower_than] + [
        (p, +1) for p in ax.higher_than
    ]:
        if phrase in s:
            left, right = s.split(phrase, 1)
            a, b = rank[find_object(left, objects)], rank[find_object(right, objects)]
            return a < b if direction < 0 else a > b

    # Otherwise it pins one object to an absolute rank.
    obj = find_object(s, objects)
    # Strip the subject so "The green book is the rightmost" does not let a
    # colour named "second" leak into superlative matching.
    tail = s[s.lower().find(obj.lower()) + len(obj) :]
    k = _superlative_rank(tail, ax, n)
    if k is None:
        raise ParseError(f"unrecognised statement: {s!r}")
    if not 1 <= k <= n:
        raise ParseError(f"rank {k} out of range in {s!r}")
    return rank[obj] == k


def evaluate_option(opt: str, objects: list[str], solution: dict, ax: Axis, n: int) -> bool:
    """Is this option true of the derived ordering?"""
    obj = find_object(opt, objects)
    tail = opt[opt.lower().find(obj.lower()) + len(obj) :]
    k = _superlative_rank(tail, ax, n)
    if k is None:
        raise ParseError(f"unrecognised option: {opt!r}")
    return solution[obj] == k


def build_problem(row, index: int, config: str) -> Problem:
    text: str = row["input"]
    if "Options:" not in text:
        raise ParseError("no options block")
    body, options_block = text.split("Options:", 1)

    # Drop the two-sentence BBH preamble; keep the paragraph itself.
    marker = "logically consistent within each paragraph."
    if marker not in body:
        raise ParseError("unexpected preamble")
    para = body.split(marker, 1)[1].strip()

    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", para) if s.strip()]
    if len(sentences) < 3:
        raise ParseError("too few sentences")
    intro, statements = sentences[0], sentences[1:]

    objects = parse_objects(intro)
    n = len(objects)
    ax = pick_axis(para)

    rank = {o: Int(f"r_{i}") for i, o in enumerate(objects)}
    constraints = [statement_constraint(s, objects, rank, ax, n) for s in statements]

    s = Solver()
    for v in rank.values():
        s.add(And(v >= 1, v <= n))
    s.add(Distinct(list(rank.values())))
    for c in constraints:
        s.add(c)

    if s.check() != sat:
        raise ParseError("unsatisfiable — a statement was mis-parsed")
    model = s.model()
    solution = {o: model[v].as_long() for o, v in rank.items()}
    s.add(Or([v != solution[o] for o, v in rank.items()]))
    if s.check() == sat:
        raise ParseError("ordering is not unique")

    # --- the independent cross-check -----------------------------------
    options = re.findall(r"\(([A-G])\)\s*([^\n(]+)", options_block)
    if len(options) < 3:
        raise ParseError("could not parse options")
    true_letters = [
        letter
        for letter, opt in options
        if evaluate_option(opt, objects, solution, ax, n)
    ]
    if len(true_letters) != 1:
        raise ParseError(f"{len(true_letters)} options are true, expected exactly 1")
    published = row["target"].strip().strip("()")
    if true_letters[0] != published:
        raise ParseError(
            f"derived order implies option {true_letters[0]}, BBH says {published}"
        )

    semantics = ax.semantics.format(n=n)
    nl = (
        f"{para}\n\nGive the position of each of the {n} items, as an integer "
        f"from 1 to {n}, where {semantics}."
    )
    difficulty = "easy" if n == 3 else "medium" if n == 5 else "hard"
    return Problem(
        id=f"bbh-{ax.name}-{n}-{index:03d}",
        source=f"BBH/{config}#{row.name}",
        family="ordering",
        nl=nl,
        answer_keys=tuple(objects),
        satisfiable=True,
        difficulty=difficulty,
        answer=solution,
        notes=(
            "Full ordering derived locally and proved unique. Cross-checked "
            f"against BBH's published multiple-choice label: exactly one option "
            f"({published}) is true of the derived ordering, and it is the one "
            "BBH published."
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--configs",
        default="logical_deduction_three_objects,logical_deduction_five_objects,"
        "logical_deduction_seven_objects",
    )
    ap.add_argument("--per-config", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "data" / "bbh_pool.jsonl"))
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    import pandas as pd

    accepted: list[Problem] = []
    stats: dict[str, int] = {}

    for config in args.configs.split(","):
        path = hf_hub_download(
            "lukaemon/bbh", f"{config}/test-00000-of-00001.parquet", repo_type="dataset"
        )
        df = pd.read_parquet(path)
        got = 0
        for _, row in df.iterrows():
            if got >= args.per_config:
                break
            try:
                p = build_problem(row, len(accepted), config)
            except ParseError as exc:
                key = str(exc)[:52]
                stats[key] = stats.get(key, 0) + 1
                continue
            accepted.append(p)
            got += 1
            if args.audit:
                print("=" * 72)
                print(p.id, "<-", p.source)
                print(p.nl)
                print("DERIVED:", p.answer)
                print("NOTE:", p.notes)

    print(f"\naccepted {len(accepted)} problems")
    print("rejections by reason:")
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1])[:12]:
        print(f"  {v:4d}  {k}")

    save(accepted, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
