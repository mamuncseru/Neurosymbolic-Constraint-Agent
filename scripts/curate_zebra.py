"""Derive verified ground truth for ZebraLogicBench puzzles.

The public release of ZebraLogicBench ships the puzzles with their solution
grids **redacted** — every cell is `___`, because the answers live in a gated
repository. So the labels have to be re-derived here rather than read off.

That sounds like it weakens the benchmark, and it would, except that these
puzzles are *generated to have exactly one solution*. That property turns the
derivation into a self-checking procedure:

- If a clue is dropped or parsed into something vacuous, the system is
  under-constrained and admits **two or more** solutions.
- If a clue is parsed into something wrong, it almost always contradicts the
  intended solution and the system admits **none**.

Either way the puzzle is rejected. A faithful parse is by far the likeliest way
to land on exactly one. So this script is deliberately brittle: it refuses any
clue it does not recognise, refuses any descriptor that does not resolve to
exactly one attribute value, and refuses any puzzle whose constraint system is
not uniquely satisfiable. Rejecting good puzzles is cheap — there are 1000 and
we need a dozen. Accepting a mis-parsed one silently caps every arm in the
experiment.

The surviving puzzles are still printed for manual audit by `--audit`, because
a self-checking procedure is an argument, not a proof.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from z3 import And, Distinct, If, Int, Or, Solver, sat  # noqa: E402

from nsa.dataset import Problem, save  # noqa: E402

ORDINALS = {
    "first": 1, "second": 2, "third": 3,
    "fourth": 4, "fifth": 5, "sixth": 6,
}


class ParseError(Exception):
    """This puzzle is not usable. Never a reason to guess."""


# --------------------------------------------------------------------------
# Header: which attributes exist, and what values each can take
# --------------------------------------------------------------------------


def parse_header(puzzle: str, attr_names: list[str]) -> list[tuple[str, list[str]]]:
    """Map the bulleted attribute lines onto the solution grid's column names.

    `attr_names` comes from the dataset's own solution header (which is *not*
    redacted even though the rows are), so attribute naming does not depend on
    parsing the English label — only the ordering does, and the two lists are
    generated together upstream.
    """
    head = puzzle.split("## Clues:")[0]
    bullets = [ln for ln in head.splitlines() if ln.strip().startswith("-")]
    if len(bullets) != len(attr_names):
        raise ParseError(
            f"{len(bullets)} attribute bullets but {len(attr_names)} grid columns"
        )
    out: list[tuple[str, list[str]]] = []
    for name, line in zip(attr_names, bullets):
        values = re.findall(r"`([^`]+)`", line)
        if not values:
            raise ParseError(f"no backticked values in bullet: {line.strip()!r}")
        out.append((name, values))
    return out


# --------------------------------------------------------------------------
# Descriptors: "The photography enthusiast" -> (Hobby, photography)
# --------------------------------------------------------------------------


def build_resolver(attrs: list[tuple[str, list[str]]]):
    """Return a function mapping a noun phrase to exactly one (attr, value).

    Matching is on whole-word containment of the literal value string. It is
    intentionally unforgiving: a phrase matching zero or several values raises
    rather than picking the longest, because "probably means X" is exactly the
    reasoning that produces a wrong label nobody ever notices.
    """
    entries: list[tuple[str, str, re.Pattern]] = []
    for attr, values in attrs:
        for v in values:
            entries.append((attr, v, re.compile(rf"(?<!\w){re.escape(v)}(?!\w)", re.I)))

    def resolve(phrase: str) -> tuple[str, str]:
        p = phrase.strip().rstrip(".").strip()
        hits = [(a, v) for a, v, rx in entries if rx.search(p)]
        if not hits:
            raise ParseError(f"no attribute value found in descriptor {p!r}")
        # Keep only maximal matches: "rock" inside "rock music" is not a second
        # candidate, it is the same one seen through a shorter needle.
        longest = max(len(v) for _, v in hits)
        hits = [(a, v) for a, v in hits if len(v) == longest]
        if len({(a, v) for a, v in hits}) != 1:
            raise ParseError(f"descriptor {p!r} is ambiguous between {hits}")
        return hits[0]

    return resolve


# --------------------------------------------------------------------------
# Clues
# --------------------------------------------------------------------------

# Ordered: the first pattern that matches wins, so more specific forms come
# first. `(?P<a>.+?)` is non-greedy so the connective binds as early as possible.
CLUE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"^(?P<a>.+?) is not in the (?P<ord>\w+) house$", re.I), "not_at"),
    (re.compile(r"^(?P<a>.+?) is in the (?P<ord>\w+) house$", re.I), "at"),
    (re.compile(r"^(?P<a>.+?) is somewhere to the right of (?P<b>.+?)$", re.I), "right"),
    (re.compile(r"^(?P<a>.+?) is somewhere to the left of (?P<b>.+?)$", re.I), "left"),
    (re.compile(r"^(?P<a>.+?) is directly left of (?P<b>.+?)$", re.I), "directly_left"),
    (re.compile(r"^(?P<a>.+?) is directly right of (?P<b>.+?)$", re.I), "directly_right"),
    (re.compile(r"^(?P<a>.+?) and (?P<b>.+?) are next to each other$", re.I), "adjacent"),
    (re.compile(r"^There is one house between (?P<a>.+?) and (?P<b>.+?)$", re.I), "gap1"),
    (re.compile(r"^There are two houses between (?P<a>.+?) and (?P<b>.+?)$", re.I), "gap2"),
    (re.compile(r"^(?P<a>.+?) is not (?P<b>.+?)$", re.I), "neq"),
    (re.compile(r"^(?P<a>.+?) is (?P<b>.+?)$", re.I), "eq"),
]


def clue_constraint(clue: str, resolve, pos: dict) -> object:
    """Turn one clue sentence into a Z3 constraint, or refuse it."""
    text = re.sub(r"^\s*\d+\.\s*", "", clue).strip().rstrip(".")
    if not text:
        raise ParseError("empty clue")

    for rx, kind in CLUE_PATTERNS:
        m = rx.match(text)
        if not m:
            continue
        a = pos[resolve(m.group("a"))]
        if kind in {"at", "not_at"}:
            word = m.group("ord").lower()
            if word not in ORDINALS:
                raise ParseError(f"unknown ordinal {word!r}")
            n = ORDINALS[word]
            return a == n if kind == "at" else a != n
        b = pos[resolve(m.group("b"))]
        return {
            "right": a > b,
            "left": a < b,
            "directly_left": a + 1 == b,
            "directly_right": a == b + 1,
            "adjacent": Or(a - b == 1, b - a == 1),
            "gap1": Or(a - b == 2, b - a == 2),
            "gap2": Or(a - b == 3, b - a == 3),
            "eq": a == b,
            "neq": a != b,
        }[kind]

    raise ParseError(f"unrecognised clue form: {text!r}")


# --------------------------------------------------------------------------
# Solving
# --------------------------------------------------------------------------


def solve_unique(n_houses: int, attrs, constraints) -> dict[tuple[str, str], int]:
    """Solve and prove the solution unique, or raise."""
    pos = {}
    for attr, values in attrs:
        for v in values:
            pos[(attr, v)] = Int(f"{attr}__{v}".replace(" ", "_"))

    s = Solver()
    for attr, values in attrs:
        group = [pos[(attr, v)] for v in values]
        for var in group:
            s.add(And(var >= 1, var <= n_houses))
        s.add(Distinct(group))
    for c in constraints:
        s.add(c)

    if s.check() != sat:
        raise ParseError("constraint system is unsatisfiable (clue mis-parsed)")
    model = s.model()
    solution = {k: model[v].as_long() for k, v in pos.items()}

    s.add(Or([v != solution[k] for k, v in pos.items()]))
    if s.check() == sat:
        raise ParseError("solution is not unique (a clue was dropped or weakened)")
    return solution


def build_problem(row, index: int) -> Problem:
    puzzle: str = row["puzzle"]
    attr_names = [c for c in row["solution"]["header"][1:]]
    attrs = parse_header(puzzle, list(attr_names))
    n_houses = len(attrs[0][1])
    for name, values in attrs:
        if len(values) != n_houses:
            raise ParseError(f"attribute {name} has {len(values)} values, expected {n_houses}")

    resolve = build_resolver(attrs)
    pos = {
        (attr, v): Int(f"{attr}__{v}".replace(" ", "_"))
        for attr, values in attrs
        for v in values
    }

    clue_block = puzzle.split("## Clues:")[1].strip()
    clues = [ln for ln in clue_block.splitlines() if ln.strip()]
    if not clues:
        raise ParseError("no clues")
    constraints = [clue_constraint(c, resolve, pos) for c in clues]

    solution = solve_unique(n_houses, attrs, constraints)

    # Grid orientation: house -> attribute -> value
    answer: dict[str, str] = {}
    for attr, values in attrs:
        for v in values:
            answer[f"house{solution[(attr, v)]}_{attr.lower()}"] = v
    answer_keys = tuple(
        f"house{i}_{attr.lower()}" for i in range(1, n_houses + 1) for attr, _ in attrs
    )
    if set(answer) != set(answer_keys):
        raise ParseError("derived answer does not cover the declared key set")

    size = row["size"]
    difficulty = (
        "easy" if n_houses <= 3 else "medium" if n_houses <= 4 else "hard"
    )
    return Problem(
        id=f"zebra-{size.replace('*', 'x')}-{index:03d}",
        source=f"ZebraLogicBench/grid_mode/{row['id']}",
        family="zebra",
        nl=puzzle.strip()
        + "\n\nReport, for each house, the value of every attribute.",
        answer_keys=answer_keys,
        satisfiable=True,
        difficulty=difficulty,
        answer=answer,
        notes=(
            "Ground truth re-derived locally: solutions are redacted in the public "
            "release. Every clue parsed by an explicit template, and the constraint "
            "system proved to have exactly one solution via a blocking clause."
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="3*3,3*4,4*3,4*4,4*5,5*4")
    ap.add_argument("--per-size", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "data" / "zebra_pool.jsonl"))
    ap.add_argument("--audit", action="store_true", help="print each accepted puzzle")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    import pandas as pd

    path = hf_hub_download(
        "allenai/ZebraLogicBench",
        "grid_mode/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pd.read_parquet(path)

    wanted = args.sizes.split(",")
    accepted: list[Problem] = []
    stats: dict[str, int] = {}

    for size in wanted:
        got = 0
        for i, (_, row) in enumerate(df[df["size"] == size].iterrows()):
            if got >= args.per_size:
                break
            try:
                p = build_problem(row, len(accepted))
            except ParseError as exc:
                key = str(exc).split("(")[0].split(":")[0][:48]
                stats[key] = stats.get(key, 0) + 1
                continue
            accepted.append(p)
            got += 1
            if args.audit:
                print("=" * 72)
                print(p.id, "<-", p.source)
                print(p.nl[: p.nl.find("## Clues:")].strip()[-400:])
                print(p.nl[p.nl.find("## Clues:") :][:900])
                print("DERIVED:", json.dumps(p.answer, indent=2))

    print(f"\naccepted {len(accepted)} puzzles")
    print("rejections by reason:")
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"  {v:4d}  {k}")

    save(accepted, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
