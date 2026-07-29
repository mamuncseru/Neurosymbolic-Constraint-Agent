"""Pull the payload out of an LLM's reply.

Small module, disproportionate influence on the result. Extraction is a place
where a benchmark can hand itself several points without noticing: be too
lenient and a rambling non-answer gets scored as an answer; be too strict and a
correct answer is thrown away over a stray backtick. Both distort the arm
comparison, and in opposite directions depending on which arm is chattier.

The rule adopted here is *last complete block wins*, with an explicit fallback
for the common case of a model that forgets the fence entirely. It is applied
identically to every arm.
"""

from __future__ import annotations

import re

_FENCED = re.compile(r"```(?:python|py|z3|python3)?[ \t]*\r?\n(.*?)```", re.DOTALL)
_OPEN_FENCE = re.compile(r"```(?:python|py|z3|python3)?[ \t]*\r?\n(.*)", re.DOTALL)

# Lines that mark the start of something that is plausibly a program, used when
# the model produced no fence at all.
_CODE_START = re.compile(
    r"^\s*(?:import\s+\w|from\s+[\w.]+\s+import\b|#!|#\s*-\*-)", re.MULTILINE
)


def extract_code(text: str) -> str:
    """Return the Python program in `text`, or `""` if there is none.

    The *last* fenced block wins. Models that think aloud tend to show a sketch,
    discuss it, then present the final version; taking the first block would
    systematically grade the draft instead of the answer.
    """
    blocks = _FENCED.findall(text)
    if blocks:
        for block in reversed(blocks):
            if block.strip():
                return block.strip("\n").rstrip()

    # An unterminated fence means the reply hit the token cap mid-program. The
    # truncated body is still worth running: it will usually fail with a real
    # syntax error, which is exactly the signal the repair loop should receive,
    # rather than being silently scored as an empty non-answer.
    m = _OPEN_FENCE.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip("\n").rstrip()

    # No fence anywhere. If the reply looks like it starts with code, take it
    # from there; models drop the fence often enough that refusing here would
    # cost the neurosymbolic arms real, working specifications.
    m = _CODE_START.search(text)
    if m:
        return text[m.start():].strip("\n").rstrip()

    return ""


def strip_thinking(text: str) -> str:
    """Drop `<think>...</think>` spans some instruct models emit."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
