"""Answer extraction must be equally forgiving to both kinds of arm.

This is a fairness surface, not a parsing convenience. A neurosymbolic arm
prints its answer from a program and emits bare JSON. An LLM-only arm writes
prose and decorates it — `**bold**`, a trailing period, a stray fence. If the
extractor is strict, the baseline loses points to markdown rather than to
reasoning, and the headline gap is partly an artefact of the grader.

The trailing-`**` case below is not hypothetical: it appeared on the first
probe run against Qwen2.5-Coder-7B and cost a committed answer.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nsa.solver import extract_answer  # noqa: E402

GOOD = '{"satisfiable": true, "assignment": {"Ana": 4, "Ben": 3}}'


@pytest.mark.parametrize(
    "line",
    [
        f"ANSWER_JSON: {GOOD}",
        f"ANSWER_JSON: {GOOD}**",  # the observed failure
        f"**ANSWER_JSON:** {GOOD}",
        f"ANSWER_JSON: {GOOD}.",
        f"ANSWER_JSON: {GOOD}\n",
        f"ANSWER_JSON: `{GOOD}`",
        f"ANSWER_JSON: {GOOD} — all clues check out",
        f"Final answer. ANSWER_JSON: {GOOD}",
        f"ANSWER_JSON:{GOOD}",
    ],
)
def test_decorated_payloads_still_parse(line: str) -> None:
    payload, err = extract_answer(line)
    assert payload is not None, f"failed to parse: {err}"
    assert payload["satisfiable"] is True
    assert payload["assignment"]["Ana"] == 4


def test_last_marker_wins() -> None:
    """A model that shows a draft then commits should be read as committing."""
    text = (
        'ANSWER_JSON: {"satisfiable": true, "assignment": {"Ana": 1}}\n'
        "wait, that violates clue 3. Let me redo it.\n"
        'ANSWER_JSON: {"satisfiable": true, "assignment": {"Ana": 4}}'
    )
    payload, _ = extract_answer(text)
    assert payload is not None and payload["assignment"]["Ana"] == 4


def test_unsat_assertion_parses() -> None:
    payload, _ = extract_answer('ANSWER_JSON: {"satisfiable": false}')
    assert payload == {"satisfiable": False}


def test_missing_marker_reports_usefully() -> None:
    payload, err = extract_answer("I think Ana finished fourth.")
    assert payload is None
    assert "ANSWER_JSON" in err


def test_genuinely_broken_json_still_refused() -> None:
    """Leniency has a limit: unrecoverable payloads must not be guessed at."""
    payload, err = extract_answer("ANSWER_JSON: {oops not json}")
    assert payload is None
    assert "not valid JSON" in err


def test_non_object_refused() -> None:
    payload, err = extract_answer("ANSWER_JSON: [1, 2, 3]")
    assert payload is None
    assert "JSON object" in err


def test_missing_satisfiable_key_refused() -> None:
    payload, err = extract_answer('ANSWER_JSON: {"assignment": {"Ana": 4}}')
    assert payload is None
    assert "satisfiable" in err


def test_non_boolean_satisfiable_refused() -> None:
    payload, err = extract_answer('ANSWER_JSON: {"satisfiable": "yes"}')
    assert payload is None
    assert "boolean" in err
