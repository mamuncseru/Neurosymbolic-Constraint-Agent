"""Independently re-derive every pilot answer, and check it is *unique*.

A benchmark with a wrong label caps every arm at once and looks exactly like a
hard problem, so labels are not trusted because someone wrote them down —
including when that someone was me. Each problem below is re-encoded here from
the English text, solved with Z3, and compared against the recorded answer.

Uniqueness is checked as well as correctness. A puzzle with two valid solutions
is unfair in a way that is easy to miss: an arm can reason perfectly, land on
the other solution, and be marked wrong. The blocking-clause re-check below is
what makes "the answer" a well-defined thing to grade against.
"""

from __future__ import annotations

import os
import sys

import pytest
from z3 import And, Distinct, Int, Or, Solver, sat

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nsa import dataset, grading  # noqa: E402

PILOT = os.path.join(os.path.dirname(__file__), "..", "data", "pilot.jsonl")


def _unique_solution(solver: Solver, variables: dict) -> dict:
    """Solve, then prove no *second* solution exists."""
    assert solver.check() == sat, "independent encoding is unsatisfiable"
    model = solver.model()
    solution = {name: model[v].as_long() for name, v in variables.items()}

    solver.add(Or([v != solution[name] for name, v in variables.items()]))
    assert solver.check() != sat, f"problem has a second solution: {solver.model()}"
    return solution


def test_pilot_zebra_1() -> None:
    """Three houses, colours and pets."""
    colors = {c: Int(f"c_{c}") for c in ("red", "green", "blue")}
    pets = {p: Int(f"p_{p}") for p in ("cat", "dog", "fish")}
    s = Solver()
    for v in list(colors.values()) + list(pets.values()):
        s.add(And(v >= 1, v <= 3))
    s.add(Distinct(list(colors.values())))
    s.add(Distinct(list(pets.values())))
    s.add(colors["red"] + 1 == colors["green"])  # clue 1
    s.add(colors["blue"] != 3)  # clue 2
    s.add(pets["dog"] == 1)  # clue 3
    s.add(pets["cat"] == colors["green"])  # clue 4

    sol = _unique_solution(s, {**colors, **pets})
    house = {sol[c]: c for c in colors}
    pet = {sol[p]: p for p in pets}
    derived = {
        f"house{i}_{kind}": (house if kind == "color" else pet)[i]
        for i in (1, 2, 3)
        for kind in ("color", "pet")
    }

    problem = next(p for p in dataset.load(PILOT) if p.id == "pilot-zebra-1")
    assert grading.grade(
        {"satisfiable": True, "assignment": derived}, problem.expected, problem.answer_keys
    ).correct


def test_pilot_sched_1() -> None:
    """Four tasks, one worker, no preemption."""
    dur = {"A": 2, "B": 3, "C": 1, "D": 2}
    start = {t: Int(f"s_{t}") for t in dur}
    s = Solver()
    for t, v in start.items():
        s.add(v >= 0, v + dur[t] <= 8)  # clue 5, horizon
    # One worker: no two tasks overlap.
    names = sorted(dur)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            s.add(Or(start[a] + dur[a] <= start[b], start[b] + dur[b] <= start[a]))
    s.add(start["B"] + dur["B"] <= start["C"])  # clue 1
    s.add(start["D"] + dur["D"] <= start["A"])  # clue 2
    s.add(start["C"] == 3)  # clue 3
    s.add(start["A"] == 6)  # clue 4

    sol = _unique_solution(s, start)
    derived = {f"start_{t}": sol[t] for t in dur}

    problem = next(p for p in dataset.load(PILOT) if p.id == "pilot-sched-1")
    assert grading.grade(
        {"satisfiable": True, "assignment": derived}, problem.expected, problem.answer_keys
    ).correct


def test_pilot_order_1() -> None:
    """Five runners, distinct finishing positions."""
    who = ("Ana", "Ben", "Cleo", "Dan", "Eve")
    pos = {n: Int(n) for n in who}
    s = Solver()
    for v in pos.values():
        s.add(And(v >= 1, v <= 5))
    s.add(Distinct(list(pos.values())))
    s.add(pos["Cleo"] < pos["Ben"], pos["Ben"] < pos["Ana"])  # clue 1
    s.add(pos["Eve"] == 5)  # clue 2
    s.add(pos["Dan"] + 1 == pos["Ben"])  # clue 3

    sol = _unique_solution(s, pos)

    problem = next(p for p in dataset.load(PILOT) if p.id == "pilot-order-1")
    assert grading.grade(
        {"satisfiable": True, "assignment": sol}, problem.expected, problem.answer_keys
    ).correct


def test_every_pilot_problem_has_a_verification_test() -> None:
    """Guard against adding a problem and forgetting to verify it."""
    ids = {p.id for p in dataset.load(PILOT)}
    tested = {
        name.replace("test_", "").replace("_", "-")
        for name in globals()
        if name.startswith("test_pilot_")
    }
    missing = {i for i in ids if i.replace("pilot-", "pilot-") not in tested}
    assert not missing, f"unverified pilot problems: {sorted(missing)}"


def test_pilot_problems_load_and_validate() -> None:
    problems = dataset.load(PILOT)
    assert len(problems) == 3
    for p in problems:
        assert p.nl.strip()
        assert p.answer_keys
        assert p.notes, f"{p.id} has no derivation note"
