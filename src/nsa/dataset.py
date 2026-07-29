"""Problem schema, loading, and ground-truth verification.

One schema serves every arm. That is deliberate: the LLM-only baseline and the
neurosymbolic pipeline must be graded by the same code against the same target,
or the comparison measures answer-parsing leniency instead of reasoning.

**The answer contract.** Every arm, in every configuration, must ultimately
produce a line of the form

    ANSWER_JSON: {"satisfiable": true, "assignment": {"key": value, ...}}

or, for a problem with no solution,

    ANSWER_JSON: {"satisfiable": false}

Requiring `satisfiable` explicitly — rather than letting an empty assignment
mean "no solution" — matters because UNSAT problems are in the set on purpose.
An arm must be able to *assert* unsatisfiability, and be scored on it, rather
than earn credit for failing to produce an answer. Silence is not a proof.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

# Problem families. Kept as a closed set so the report can break results down by
# family without discovering a typo'd category at analysis time.
FAMILIES = frozenset(
    {
        "zebra",  # grid-constraint / Einstein puzzles
        "scheduling",  # tasks, resources, time windows
        "ordering",  # linear-order deduction
        "assignment",  # bipartite matching under constraints
        "optimization",  # has an objective, not just feasibility
        "unsat",  # over-constrained; correct answer is "no solution"
    }
)

DIFFICULTIES = frozenset({"easy", "medium", "hard"})


@dataclass(frozen=True)
class Problem:
    """One constraint problem with a verified ground-truth answer."""

    id: str
    source: str
    family: str
    nl: str
    answer_keys: tuple[str, ...]
    satisfiable: bool
    difficulty: str
    answer: dict[str, Any] | None = None
    notes: str = ""
    # Machine-checkable restatement of the constraints, used by verify.py to
    # re-derive the answer independently of whatever source published it.
    checker: str = ""

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"{self.id}: unknown family {self.family!r}")
        if self.difficulty not in DIFFICULTIES:
            raise ValueError(f"{self.id}: unknown difficulty {self.difficulty!r}")
        if self.satisfiable:
            if self.answer is None:
                raise ValueError(f"{self.id}: satisfiable problem needs an answer")
            missing = set(self.answer_keys) - set(self.answer)
            if missing:
                raise ValueError(f"{self.id}: answer missing keys {sorted(missing)}")
            extra = set(self.answer) - set(self.answer_keys)
            if extra:
                raise ValueError(f"{self.id}: answer has undeclared keys {sorted(extra)}")
        elif self.answer is not None:
            raise ValueError(f"{self.id}: unsatisfiable problem must not carry an answer")

    @property
    def expected(self) -> dict[str, Any]:
        """The ground truth in the exact shape an arm is required to emit."""
        if not self.satisfiable:
            return {"satisfiable": False}
        return {"satisfiable": True, "assignment": dict(self.answer or {})}

    def to_json(self) -> dict[str, Any]:
        d = {
            "id": self.id,
            "source": self.source,
            "family": self.family,
            "nl": self.nl,
            "answer_keys": list(self.answer_keys),
            "satisfiable": self.satisfiable,
            "difficulty": self.difficulty,
            "notes": self.notes,
        }
        if self.answer is not None:
            d["answer"] = self.answer
        if self.checker:
            d["checker"] = self.checker
        return d


def from_json(d: dict[str, Any]) -> Problem:
    return Problem(
        id=d["id"],
        source=d["source"],
        family=d["family"],
        nl=d["nl"],
        answer_keys=tuple(d["answer_keys"]),
        satisfiable=d["satisfiable"],
        difficulty=d["difficulty"],
        answer=d.get("answer"),
        notes=d.get("notes", ""),
        checker=d.get("checker", ""),
    )


def load(path: str | Path) -> list[Problem]:
    """Read a JSONL problem file, validating every record."""
    path = Path(path)
    problems: list[Problem] = []
    seen: set[str] = set()
    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                p = from_json(json.loads(line))
            except Exception as exc:  # noqa: BLE001 - want the line number
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if p.id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate problem id {p.id!r}")
            seen.add(p.id)
            problems.append(p)
    return problems


def save(problems: Sequence[Problem], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for p in problems:
            fh.write(json.dumps(p.to_json(), ensure_ascii=False) + "\n")


def iter_families(problems: Sequence[Problem]) -> Iterator[tuple[str, list[Problem]]]:
    for fam in sorted({p.family for p in problems}):
        yield fam, [p for p in problems if p.family == fam]
