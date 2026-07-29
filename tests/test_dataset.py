"""Integrity checks on the final 25-problem set.

These are cheap and they guard the most expensive kind of mistake: a benchmark
defect does not fail loudly, it just caps every arm at once and reads as
difficulty. The set is also read exactly once by the report, so there is no
later run in which a problem would be noticed as broken.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nsa import dataset  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "problems.jsonl")


@pytest.fixture(scope="module")
def problems():
    return dataset.load(DATA)


def test_exactly_25(problems) -> None:
    assert len(problems) == 25


def test_ids_unique(problems) -> None:
    ids = [p.id for p in problems]
    assert len(set(ids)) == len(ids)


def test_no_problem_is_reused_across_families(problems) -> None:
    """A derived UNSAT problem must not share a donor with a selected one.

    Otherwise a model could see the same puzzle twice — once solvable, once
    not — and the second is no longer an independent trial.
    """
    roots = [p.source.replace(" +contradiction", "") for p in problems]
    assert len(set(roots)) == len(roots), "a source problem appears twice"


def test_family_coverage(problems) -> None:
    fams = {p.family for p in problems}
    assert fams == {"zebra", "ordering", "unsat"}


def test_difficulty_spread(problems) -> None:
    """Every family must span more than one difficulty."""
    for fam, group in dataset.iter_families(problems):
        assert len({p.difficulty for p in group}) >= 2, f"{fam} is single-difficulty"


def test_satisfiable_problems_have_complete_answers(problems) -> None:
    for p in problems:
        if p.satisfiable:
            assert p.answer is not None
            assert set(p.answer) == set(p.answer_keys), p.id


def test_unsat_problems_carry_no_answer(problems) -> None:
    unsat = [p for p in problems if not p.satisfiable]
    assert len(unsat) == 5
    for p in unsat:
        assert p.answer is None
        assert p.expected == {"satisfiable": False}
        # Still declares its keys, so the prompt asks for the same shape as a
        # solvable problem. An arm must not be able to infer unsatisfiability
        # from the question's format.
        assert p.answer_keys


def test_every_problem_records_its_provenance(problems) -> None:
    for p in problems:
        assert p.source, p.id
        assert p.notes, f"{p.id} has no derivation note"


def test_unsat_notes_state_the_contradiction(problems) -> None:
    for p in problems:
        if not p.satisfiable:
            assert "Unsatisfiability is proved" in p.notes, p.id
            assert "+contradiction" in p.source, p.id


def test_no_problem_leaks_its_answer_in_the_prompt(problems) -> None:
    """A derived clue must not restate the solution in the question text."""
    for p in problems:
        if not p.satisfiable or p.family != "ordering":
            continue
        # For orderings the answer values are small ints; check the whole
        # assignment is not spelled out as a list in the text.
        joined = ", ".join(str(p.answer[k]) for k in p.answer_keys)
        assert joined not in p.nl, p.id


def test_prompt_text_is_substantial(problems) -> None:
    for p in problems:
        assert len(p.nl) > 120, f"{p.id} looks truncated"
        assert "___" not in p.nl, f"{p.id} contains a redaction marker"
