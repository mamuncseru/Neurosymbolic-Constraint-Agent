"""Offline backend. Every test in this repo runs through it.

The repair loop is the part of this system most likely to be subtly wrong —
off-by-one on the attempt budget, feedback from the wrong round, a repaired
spec that silently never gets re-run — and those are exactly the bugs that a
GPU-dependent test suite never catches because nobody runs it. So the mock is
built to exercise loop *dynamics*, not just to return a string: `failing_then`
lets a test say "fail twice with a NameError, then succeed" and assert on what
the loop did with that.

Token counts use a whitespace-and-punctuation split, which is not a real
tokenizer. That is fine here — the mock's counts are only ever compared against
other mock counts, and no result in the report comes from this file.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

from ..ledger import TokenLedger
from .base import Generation, LLMBackend

Responder = Callable[[str, int, int], str]

_TOKENISH = re.compile(r"\w+|[^\w\s]")


def _count(text: str) -> int:
    return len(_TOKENISH.findall(text))


class MockBackend(LLMBackend):
    """Deterministic backend driven by a caller-supplied responder."""

    def __init__(
        self,
        responder: Responder | str,
        ledger: TokenLedger | None = None,
        *,
        max_new_tokens_honoured: bool = True,
    ) -> None:
        super().__init__(ledger)
        if isinstance(responder, str):
            constant = responder
            responder = lambda p, s, i: constant  # noqa: E731
        self.responder = responder
        self.calls: list[tuple[str, int]] = []  # (prompt, seed), for assertions
        self._honour_cap = max_new_tokens_honoured

    def _generate_batch(
        self,
        prompts,
        *,
        seeds,
        max_new_tokens: int,
        temperature: float,
    ) -> list[Generation]:
        out: list[Generation] = []
        for prompt, seed in zip(prompts, seeds):
            index = len(self.calls)
            self.calls.append((prompt, seed))
            text = self.responder(prompt, seed, index)

            finish = "stop"
            if self._honour_cap and _count(text) > max_new_tokens:
                text = " ".join(_TOKENISH.findall(text)[:max_new_tokens])
                finish = "length"

            out.append(
                Generation(
                    text=text,
                    prompt_tokens=_count(prompt),
                    completion_tokens=_count(text),
                    finish_reason=finish,
                )
            )
        return out

    # -- constructors for common test shapes -------------------------------

    @classmethod
    def from_sequence(
        cls, replies: Sequence[str], ledger: TokenLedger | None = None
    ) -> "MockBackend":
        """Return `replies` in order; repeat the last one once exhausted.

        Repeating rather than raising matters: a test that scripts three
        replies should still be able to assert the loop stopped at three,
        instead of having the assertion masked by an IndexError.
        """
        replies = list(replies)
        if not replies:
            raise ValueError("need at least one reply")
        return cls(lambda p, s, i: replies[min(i, len(replies) - 1)], ledger)

    @classmethod
    def failing_then(
        cls,
        failures: Sequence[str],
        success: str,
        ledger: TokenLedger | None = None,
    ) -> "MockBackend":
        """Emit each failing program in turn, then the working one."""
        return cls.from_sequence([*failures, success], ledger)


# --- programs the mock can hand back ------------------------------------
# Named so tests read as intent ("repair a NameError") rather than as blobs.

BROKEN_SYNTAX = "```python\ndef f(\n```"

BROKEN_NAME = "```python\nfrom z3 import Int\nx = Intt('x')\n```"

BROKEN_NO_ANSWER = "```python\nfrom z3 import Int\nx = Int('x')\nprint('done')\n```"

BANNED_IMPORT = "```python\nimport os\nprint(os.getcwd())\n```"

TIMEOUT_LOOP = "```python\nwhile True:\n    pass\n```"

NO_CODE_AT_ALL = "I think the answer is probably the second house."


def working_spec(assignment: dict[str, object]) -> str:
    """A program that simply prints `assignment`.

    Deliberately not a real encoding: these fixtures test the *loop*, and a
    spec that genuinely solved the puzzle would make failures depend on Z3's
    behaviour rather than on the control flow under test.
    """
    import json

    payload = {"satisfiable": True, "assignment": assignment}
    return (
        "```python\nimport json\n"
        f"print('ANSWER_JSON:', json.dumps({payload!r}))\n```"
    )


def unsat_spec() -> str:
    return (
        "```python\nimport json\n"
        "print('ANSWER_JSON:', json.dumps({'satisfiable': False}))\n```"
    )
