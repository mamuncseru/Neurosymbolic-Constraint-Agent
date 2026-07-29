"""Run a generated Z3 spec and classify what came back.

This module owns the **outcome taxonomy**, which is the spine of the whole
result. The headline claim of the project is a statement about *kinds* of
failure, not just their rate, so the categories here have to be drawn where the
distinctions actually matter:

    solved           spec ran, asserted a solution         -> may still be wrong
    unsat_asserted   spec ran, asserted no solution exists -> may still be wrong
    no_answer        spec ran clean but said nothing
    bad_answer       spec answered in a shape we cannot grade
    policy_rejected  refused by the sandbox screen
    syntax_error     did not parse
    runtime_error    raised
    timeout          exceeded the wall clock
    killed           died on a resource limit

The first two are *assertions*, not verdicts. A spec that runs cleanly and
returns `sat` has proved something about the model it built, and nothing at all
about whether that model is the problem it was asked to encode. Grading against
ground truth happens elsewhere, on purpose: keeping "the solver succeeded" and
"the answer is right" in separate modules is what makes silent
mis-formalization countable rather than invisible.

Every non-answering outcome also produces `feedback` — the text handed to the
repair round. That text is the entire input the loop gets, so it is built to be
actionable rather than merely accurate.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .sandbox import SandboxResult, run as sandbox_run

ANSWER_MARKER = "ANSWER_JSON:"

# Outcomes that mean the spec produced a gradable claim.
ANSWERING = frozenset({"solved", "unsat_asserted"})

# Outcomes the repair loop can act on.
REPAIRABLE = frozenset(
    {
        "no_answer",
        "bad_answer",
        "policy_rejected",
        "syntax_error",
        "runtime_error",
        "timeout",
        "killed",
    }
)

_SANDBOX_PATH = re.compile(r"/tmp/nsa-sandbox-[A-Za-z0-9_]+/")


@dataclass(frozen=True)
class SpecResult:
    """The outcome of executing one generated spec."""

    outcome: str
    answer: dict[str, Any] | None = None
    feedback: str = ""
    raw: SandboxResult | None = None

    @property
    def answered(self) -> bool:
        return self.outcome in ANSWERING

    @property
    def wall_seconds(self) -> float:
        return self.raw.wall_seconds if self.raw else 0.0


def _clean(text: str) -> str:
    """Strip sandbox scaffolding from a traceback before showing it to the LLM.

    The temp directory name changes every run. Left in, it makes otherwise
    identical failures look distinct — which breaks error-class grouping in the
    analysis and wastes repair-prompt tokens on a path the model cannot use.
    """
    return _SANDBOX_PATH.sub("", text).strip()


def extract_answer(stdout: str) -> tuple[dict[str, Any] | None, str]:
    """Pull the `ANSWER_JSON:` payload out of a program's stdout.

    Returns `(payload, error)`. The *last* marker wins, so a program that logs
    intermediate candidates before committing is read as intending its final
    line — which is how these specs tend to be written when they enumerate.
    """
    lines = [ln for ln in stdout.splitlines() if ANSWER_MARKER in ln]
    if not lines:
        return None, (
            f"The program ran without error but never printed a line "
            f"containing '{ANSWER_MARKER}'. It must print exactly one such "
            f"line as its final output."
        )
    payload = lines[-1].split(ANSWER_MARKER, 1)[1].strip()
    # Drop markdown that models wrap the payload in (`**`, fences, quotes)
    # before the object actually starts.
    brace = payload.find("{")
    if brace > 0 and not payload[:brace].strip(" *`\"'>:-"):
        payload = payload[brace:]
    # Read the first complete JSON value and ignore whatever follows it.
    #
    # This is a fairness fix, not a convenience. A neurosymbolic arm prints its
    # answer from a program, so it emits bare JSON; an LLM-only arm writes prose
    # and routinely appends markdown — `...}}**`, a trailing period, a closing
    # fence. Strict `json.loads` scores those as "no answer produced", so the
    # baseline would lose points to formatting rather than to reasoning and the
    # measured gap would partly be an artefact of the grader. Observed on the
    # very first probe run, on an answer the model had actually committed to.
    decoder = json.JSONDecoder()
    try:
        parsed, _end = decoder.raw_decode(payload)
    except json.JSONDecodeError as exc:
        return None, (
            f"The text after '{ANSWER_MARKER}' is not valid JSON ({exc.msg} at "
            f"column {exc.colno}). It was: {payload[:300]}"
        )
    if not isinstance(parsed, dict):
        return None, (
            f"'{ANSWER_MARKER}' must be followed by a JSON object, got "
            f"{type(parsed).__name__}."
        )
    if "satisfiable" not in parsed:
        return None, (
            f"The JSON object after '{ANSWER_MARKER}' is missing the required "
            f"'satisfiable' key. Got keys: {sorted(parsed)}."
        )
    if not isinstance(parsed["satisfiable"], bool):
        return None, (
            f"'satisfiable' must be a JSON boolean (true/false), got "
            f"{parsed['satisfiable']!r}."
        )
    return parsed, ""


def _check_shape(
    payload: dict[str, Any], answer_keys: tuple[str, ...] | list[str]
) -> str:
    """Validate the answer's *shape*. Never its correctness."""
    if not payload["satisfiable"]:
        return ""
    assignment = payload.get("assignment")
    if assignment is None:
        return (
            "'satisfiable' is true, so the object must also contain an "
            "'assignment' key holding the solution."
        )
    if not isinstance(assignment, dict):
        return f"'assignment' must be a JSON object, got {type(assignment).__name__}."
    missing = [k for k in answer_keys if k not in assignment]
    if missing:
        return (
            f"'assignment' is missing required keys: {missing}. "
            f"It must contain exactly these keys: {list(answer_keys)}."
        )
    return ""


def run_spec(
    source: str,
    answer_keys: tuple[str, ...] | list[str],
    *,
    timeout_seconds: float = 20.0,
    memory_mb: int = 4096,
) -> SpecResult:
    """Execute a generated Z3 spec and classify the result."""
    sb = sandbox_run(source, timeout_seconds=timeout_seconds, memory_mb=memory_mb)

    if sb.status == "rejected":
        return SpecResult("policy_rejected", feedback=_clean(sb.stderr), raw=sb)

    if sb.status == "syntax_error":
        return SpecResult(
            "syntax_error",
            feedback=f"The program does not parse as Python.\n{_clean(sb.stderr)}",
            raw=sb,
        )

    if sb.status == "timeout":
        return SpecResult(
            "timeout",
            feedback=(
                f"The program did not finish within {timeout_seconds:g} seconds. "
                "This usually means the encoding is far larger than it needs to "
                "be — for example enumerating candidate assignments in Python "
                "instead of letting Z3 search, or using unbounded integers "
                "where a small finite domain would do. Re-encode it so that Z3 "
                "does the search."
            ),
            raw=sb,
        )

    if sb.status == "killed":
        return SpecResult(
            "killed",
            feedback=(
                "The program was terminated for exceeding a resource limit "
                f"(memory cap {memory_mb} MB).\n{_clean(sb.stderr)}"
            ),
            raw=sb,
        )

    if sb.status == "error":
        return SpecResult(
            "runtime_error",
            feedback=f"The program raised an exception.\n{_clean(sb.stderr)}",
            raw=sb,
        )

    # Ran cleanly. Now: did it actually say anything gradable?
    payload, err = extract_answer(sb.stdout)
    if payload is None:
        tail = sb.stdout.strip()[-500:]
        return SpecResult(
            "no_answer" if ANSWER_MARKER not in sb.stdout else "bad_answer",
            feedback=f"{err}\nThe program's output was:\n{tail or '(no output)'}",
            raw=sb,
        )

    shape_err = _check_shape(payload, answer_keys)
    if shape_err:
        return SpecResult("bad_answer", feedback=shape_err, raw=sb)

    outcome = "solved" if payload["satisfiable"] else "unsat_asserted"
    return SpecResult(outcome, answer=payload, raw=sb)
