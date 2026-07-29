"""What an arm is, and how its outcome is classified.

The classification in `failure_mode` is the project's central measurement, so it
lives here rather than in the report, where it could quietly drift per-arm. It
collapses every outcome into three buckets that mean something operationally:

    correct        the arm produced a gradable answer and it was right
    silent_wrong   the arm produced a gradable answer and it was wrong
    loud_failure   the arm produced nothing gradable and said so

The distinction that matters is between the last two, and it is not a
distinction about accuracy — both are wrong. It is about whether the system
*knows* it is wrong. A `loud_failure` is a spec that crashed after exhausting
its repairs, or a reply with no parseable answer: cheap, visible, and
recoverable by escalation. A `silent_wrong` is a spec that ran clean and
returned `sat` on a faithful-looking encoding of the wrong problem, or an LLM
confidently asserting a false ordering: indistinguishable from a correct answer
without the ground truth.

An LLM-only arm has almost no access to the third bucket, which is the point.
If the neurosymbolic arm's entire gain turns out to be moving mass from
`silent_wrong` to `loud_failure` without raising `correct`, that is a real
result and a different one from "it is more accurate" — and it is only visible
if the buckets are kept apart from the beginning.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from ..backends.base import LLMBackend
from ..dataset import Problem

CORRECT = "correct"
SILENT_WRONG = "silent_wrong"
LOUD_FAILURE = "loud_failure"


@dataclass
class Attempt:
    """One LLM call and what became of it. The repair trajectory is these."""

    round: int
    stage: str
    outcome: str
    feedback: str = ""
    code: str = ""
    reply_chars: int = 0
    truncated: bool = False
    wall_seconds: float = 0.0


@dataclass
class TrialResult:
    """One (arm, problem, seed) run."""

    arm: str
    problem_id: str
    family: str
    seed: int
    correct: bool
    failure_mode: str
    outcome: str
    answer: dict[str, Any] | None = None
    grade_reason: str = ""
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def n_calls(self) -> int:
        return len(self.attempts)

    @property
    def repair_rounds(self) -> int:
        """How many repairs were needed. 0 means the first spec worked."""
        return max(0, len(self.attempts) - 1)

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_calls"] = self.n_calls
        d["repair_rounds"] = self.repair_rounds
        return d


def classify(correct: bool, answered: bool) -> str:
    """The three-bucket verdict. `answered` means "produced something gradable"."""
    if correct:
        return CORRECT
    return SILENT_WRONG if answered else LOUD_FAILURE


class Arm(ABC):
    """One end-to-end strategy, evaluated over a problem set.

    `run` takes the whole cross-product of problems and seeds rather than a
    single problem, because generation is batched: an arm is expected to issue
    one wide batch per round, not one call per trial. See `backends/base.py`.
    """

    name: str = "unnamed"

    @abstractmethod
    def run(
        self,
        problems: Sequence[Problem],
        seeds: Sequence[int],
        backend: LLMBackend,
    ) -> list[TrialResult]:
        """Evaluate every (problem, seed) pair and return one result each."""

    @staticmethod
    def trials(
        problems: Sequence[Problem], seeds: Sequence[int]
    ) -> list[tuple[Problem, int]]:
        """The cross-product, in a stable order.

        Sorted because the HF backend re-seeds per batch: reproducibility
        depends on batch composition being identical between runs, and that
        holds only if trial order is deterministic.
        """
        return [(p, s) for s in sorted(seeds) for p in sorted(problems, key=lambda x: x.id)]
