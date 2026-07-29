"""Arms C and D: translate to Z3, run it, and (for D) repair what the solver rejects.

The loop is **round-synchronous**: every trial is translated, then every spec is
executed, then all the failures are repaired together, then all of *those* are
executed, and so on. The obvious shape — a per-problem `for` loop with an inner
retry — is far easier to read and would make the full sweep roughly a day of
A40 time instead of about an hour, because it issues generations one at a time.
Batching is not an optimisation here; it decides whether the experiment is
runnable.

Two rules govern the loop, and both exist to stop it from flattering itself:

*Repair is driven only by the solver's own report.* The feedback handed back is
the sandbox's verbatim traceback, policy refusal, or answer-shape complaint.
Nothing in this module inspects the problem's ground truth to decide what to
say, because a loop that peeked at the answer would be measuring an oracle.

*A spec that answers is final, right or wrong.* Once Z3 returns `sat` and the
program prints a well-formed answer, the trial stops — even though the answer
may be a perfect solution to the wrong problem. Retrying on wrongness would
require knowing it was wrong, which is precisely the signal the solver cannot
give. That inability is the ceiling this project set out to measure, so it is
enforced here rather than engineered around.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .. import grading, prompts, solver
from ..backends.base import LLMBackend, Request
from ..dataset import Problem
from ..extract import extract_code, strip_thinking
from ..ledger import REPAIR, TRANSLATE
from .base import Arm, Attempt, TrialResult, classify


@dataclass
class _Live:
    """A trial still working its way through the loop."""

    problem: Problem
    seed: int
    attempts: list[Attempt]
    last_code: str = ""
    last_feedback: str = ""
    result: TrialResult | None = None


class NeurosymbolicArm(Arm):
    """Translate to Z3Py, execute, optionally repair on solver feedback."""

    def __init__(
        self,
        *,
        max_repairs: int = 3,
        name: str | None = None,
        temperature: float = 0.0,
        max_new_tokens: int = 1200,
        timeout_seconds: float = 20.0,
        memory_mb: int = 4096,
    ) -> None:
        if max_repairs < 0:
            raise ValueError("max_repairs cannot be negative")
        self.max_repairs = max_repairs
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.timeout_seconds = timeout_seconds
        self.memory_mb = memory_mb
        self.name = name or ("C_nosymbolic_repair" if max_repairs == 0 else "D_neurosymbolic")

    # -- the loop ---------------------------------------------------------

    def run(
        self,
        problems: Sequence[Problem],
        seeds: Sequence[int],
        backend: LLMBackend,
    ) -> list[TrialResult]:
        live = [_Live(p, s, []) for p, s in self.trials(problems, seeds)]
        done: list[TrialResult] = []

        for rnd in range(self.max_repairs + 1):
            active = [t for t in live if t.result is None]
            if not active:
                break

            stage = TRANSLATE if rnd == 0 else REPAIR
            requests = [
                Request(
                    prompt=(
                        prompts.translation_prompt(t.problem)
                        if rnd == 0
                        else prompts.repair_prompt(
                            t.problem, t.last_code, t.last_feedback, rnd
                        )
                    ),
                    arm=self.name,
                    problem_id=t.problem.id,
                    seed=t.seed,
                    stage=stage,
                )
                for t in active
            ]
            generations = backend.generate(
                requests,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )

            for trial, gen in zip(active, generations):
                self._step(trial, gen, rnd, stage)

        # Anything still live has exhausted its repair budget: a loud failure.
        for t in live:
            if t.result is None:
                t.result = self._finish(t, answer=None, outcome=t.attempts[-1].outcome
                                        if t.attempts else "no_code")
        done = [t.result for t in live if t.result is not None]
        return done

    def _step(self, trial: _Live, gen, rnd: int, stage: str) -> None:
        """Execute one generated spec and decide whether the trial is over."""
        reply = strip_thinking(gen.text)
        code = extract_code(reply)

        if not code:
            # No program at all. Still repairable — telling the model it
            # produced prose instead of code is actionable feedback.
            trial.attempts.append(
                Attempt(
                    round=rnd,
                    stage=stage,
                    outcome="no_code",
                    feedback="No Python code block was found in the reply.",
                    reply_chars=len(reply),
                    truncated=gen.truncated,
                )
            )
            trial.last_code = trial.last_code or reply[:2000]
            trial.last_feedback = (
                "Your reply contained no Python program. Reply with a single "
                "```python code block and nothing else."
            )
            return

        res = solver.run_spec(
            code,
            trial.problem.answer_keys,
            timeout_seconds=self.timeout_seconds,
            memory_mb=self.memory_mb,
        )
        trial.attempts.append(
            Attempt(
                round=rnd,
                stage=stage,
                outcome=res.outcome,
                feedback=res.feedback[:1500],
                code=code,
                reply_chars=len(reply),
                truncated=gen.truncated,
                wall_seconds=res.wall_seconds,
            )
        )

        if res.answered:
            trial.result = self._finish(trial, answer=res.answer, outcome=res.outcome)
        else:
            trial.last_code = code
            trial.last_feedback = res.feedback

    def _finish(
        self, trial: _Live, *, answer: dict | None, outcome: str
    ) -> TrialResult:
        g = grading.grade(answer, trial.problem.expected, trial.problem.answer_keys)
        return TrialResult(
            arm=self.name,
            problem_id=trial.problem.id,
            family=trial.problem.family,
            seed=trial.seed,
            correct=g.correct,
            failure_mode=classify(g.correct, answered=answer is not None),
            outcome=outcome,
            answer=answer,
            grade_reason=g.reason,
            attempts=trial.attempts,
        )
