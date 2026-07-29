"""Tests for the dataset curation parsers.

These guard the labels themselves. A bug here does not crash anything — it
produces a confidently wrong ground-truth answer, which caps every arm at once
and is indistinguishable from a hard problem in the results. So the ordinal
handling that actually went wrong during curation is pinned here explicitly.
"""

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

from curate_bbh import AXES, ParseError, _superlative_rank, parse_objects  # noqa: E402

FINISH = next(a for a in AXES if a.name == "finish")
POSITION = next(a for a in AXES if a.name == "position")
AGE = next(a for a in AXES if a.name == "age")


@pytest.mark.parametrize(
    "fragment,n,expected",
    [
        # The regression. "third-to-last" contains "last"; resolving it by the
        # bare-superlative rule gives n instead of n-2. The resulting ordering
        # still satisfied every parsed constraint, so only the cross-check
        # against BBH's published label exposed it.
        (" finished third-to-last", 7, 5),
        (" finished second-to-last", 7, 6),
        (" finished fourth-to-last", 7, 4),
        # Bare ordinals and superlatives must keep working.
        (" finished third", 7, 3),
        (" finished first", 7, 1),
        (" finished last", 7, 7),
    ],
)
def test_finish_ordinals(fragment: str, n: int, expected: int) -> None:
    assert _superlative_rank(fragment, FINISH, n) == expected


@pytest.mark.parametrize(
    "fragment,n,expected",
    [
        (" is the leftmost", 5, 1),
        (" is the rightmost", 5, 5),
        (" is the third from the left", 5, 3),
        (" is the second from the right", 5, 4),
    ],
)
def test_position_ordinals(fragment: str, n: int, expected: int) -> None:
    assert _superlative_rank(fragment, POSITION, n) == expected


@pytest.mark.parametrize(
    "fragment,n,expected",
    [
        (" is the newest", 5, 5),
        (" is the oldest", 5, 1),
        (" is the second-newest", 5, 4),
        (" is the second-oldest", 5, 2),
        (" is the third-newest", 5, 3),
    ],
)
def test_age_ordinals(fragment: str, n: int, expected: int) -> None:
    assert _superlative_rank(fragment, AGE, n) == expected


def test_unknown_anchor_refuses_rather_than_guesses() -> None:
    with pytest.raises(ParseError):
        _superlative_rank(" finished third-to-middle", FINISH, 7)


def test_unparseable_fragment_returns_none() -> None:
    assert _superlative_rank(" is quite nice", POSITION, 5) is None


@pytest.mark.parametrize(
    "intro,expected",
    [
        (
            "On a branch, there are five birds: a quail, an owl, a raven, "
            "a falcon, and a robin.",
            ["quail", "owl", "raven", "falcon", "robin"],
        ),
        (
            "On a shelf, there are three books: a green book, an orange book, "
            "and a gray book.",
            ["green book", "orange book", "gray book"],
        ),
        (
            "In a golf tournament, there were four golfers: Eli, Eve, Mel, and Joe.",
            ["Eli", "Eve", "Mel", "Joe"],
        ),
    ],
)
def test_parse_objects(intro: str, expected: list[str]) -> None:
    assert parse_objects(intro) == expected


def test_parse_objects_refuses_short_lists() -> None:
    with pytest.raises(ParseError):
        parse_objects("On a shelf, there are two books: a red book and a blue book.")
