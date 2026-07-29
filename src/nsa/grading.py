"""Compare a produced answer against ground truth. One code path, every arm.

Grading is where a benchmark quietly cheats. If the neurosymbolic arm's output
is graded by a lenient parser (because it emits clean JSON from a solver model)
and the LLM-only arm by a strict one (because it emits prose), the measured gap
is partly an artefact of the grader. So both arms are held to the identical
`ANSWER_JSON` contract and compared by the function below, and no arm gets a
bespoke extraction path.

Normalisation is deliberately narrow. It absorbs differences that are purely
notational — `3` vs `3.0` vs `"3"`, `"Blue"` vs `"blue"`, surrounding
whitespace — and nothing else. It will not, for instance, match `"house 3"` to
`3`, because a grader that starts guessing at intent is a grader that starts
inventing accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Grade:
    """The verdict on one answer, with enough detail to explain itself."""

    correct: bool
    reason: str = ""
    wrong_keys: tuple[str, ...] = field(default=())

    def __bool__(self) -> bool:
        return self.correct


def normalize(value: Any) -> Any:
    """Reduce a value to the form comparison happens in.

    Booleans are checked before numbers because `bool` is a subclass of `int`
    in Python, and without the guard `True` would normalise to `1.0` and
    silently compare equal to a numeric answer of 1.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        try:
            return float(s)  # "3" and "3.0" are the same answer as 3
        except ValueError:
            return " ".join(s.lower().split())
    if isinstance(value, (list, tuple)):
        return tuple(normalize(v) for v in value)
    if isinstance(value, dict):
        return {str(k).strip().lower(): normalize(v) for k, v in value.items()}
    return value


def grade(
    produced: dict[str, Any] | None,
    expected: dict[str, Any],
    answer_keys: tuple[str, ...] | list[str],
) -> Grade:
    """Grade one answer against ground truth.

    `expected` is `Problem.expected`: `{"satisfiable": bool, "assignment": {...}}`.
    """
    if produced is None:
        return Grade(False, "no answer produced")

    if "satisfiable" not in produced:
        return Grade(False, "answer is missing the 'satisfiable' key")

    got_sat = bool(produced["satisfiable"])
    want_sat = bool(expected["satisfiable"])

    if got_sat != want_sat:
        return Grade(
            False,
            f"claimed satisfiable={got_sat}, truth is satisfiable={want_sat}",
        )

    # Correctly asserting UNSAT is the whole answer; there is nothing to assign.
    if not want_sat:
        return Grade(True, "correctly asserted no solution exists")

    got = produced.get("assignment")
    if not isinstance(got, dict):
        return Grade(False, "'assignment' is missing or not an object")

    want = expected["assignment"]
    wrong: list[str] = []
    for key in answer_keys:
        if key not in got:
            wrong.append(key)
        elif normalize(got[key]) != normalize(want[key]):
            wrong.append(key)

    if wrong:
        return Grade(
            False,
            f"{len(wrong)} of {len(answer_keys)} keys wrong or missing: "
            + ", ".join(
                f"{k}={got.get(k, '<missing>')!r} (expected {want[k]!r})"
                for k in wrong[:6]
            ),
            tuple(wrong),
        )

    return Grade(True, "all keys match")
