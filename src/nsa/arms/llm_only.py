"""Arms A and B: the LLM answers without a solver.

Arm A is the naive baseline the brief asks for — one call, chain-of-thought,
read the answer off the reply.

Arm B exists because arm A is not a fair comparison. Arm D is allowed up to
four LLM calls per trial; arm A gets one. Attributing that gap to "the solver"
would be crediting a mechanism for what is mostly a budget. So arm B spends
comparable calls on the baseline's own terms — independent samples at
temperature, aggregated by majority vote — and the honest headline is B vs D,
not A vs D.

Majority voting is the right compute-matched control rather than merely a
convenient one: it is what an LLM-only system would actually do with a larger
budget, and it gives the baseline something the single-shot arm lacks — a
confidence signal (vote margin) that can be compared against the neurosymbolic
arm's solver-verification signal in the selective-accuracy analysis.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Sequence

from .. import grading, prompts, solver
from ..backends.base import LLMBackend, Request
from ..dataset import Problem
from ..extract import strip_thinking
from ..ledger import DIRECT
from .base import Arm, Attempt, TrialResult, classify


def _answer_key(payload: dict[str, Any] | None) -> str | None:
    """A hashable, normalised form of an answer, for voting.

    Normalisation runs through `grading.normalize` so that two replies which
    would grade identically also *vote* identically. Voting on raw JSON would
    split `3` and `"3"` into rival candidates and hand the election to a
    formatting accident.
    """
    if payload is None:
        return None
    norm = grading.normalize(payload)
    return json.dumps(norm, sort_keys=True, default=str)


class SingleShotArm(Arm):
    """Arm A. One greedy chain-of-thought call per trial."""

    name = "A_llm_single"

    def __init__(self, *, temperature: float = 0.0, max_new_tokens: int = 1200) -> None:
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def run(
        self,
        problems: Sequence[Problem],
        seeds: Sequence[int],
        backend: LLMBackend,
    ) -> list[TrialResult]:
        trials = self.trials(problems, seeds)
        requests = [
            Request(prompts.direct_prompt(p), self.name, p.id, s, DIRECT)
            for p, s in trials
        ]
        gens = backend.generate(
            requests,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )

        results = []
        for (problem, seed), gen in zip(trials, gens):
            reply = strip_thinking(gen.text)
            payload, err = solver.extract_answer(reply)
            g = grading.grade(payload, problem.expected, problem.answer_keys)
            results.append(
                TrialResult(
                    arm=self.name,
                    problem_id=problem.id,
                    family=problem.family,
                    seed=seed,
                    correct=g.correct,
                    failure_mode=classify(g.correct, answered=payload is not None),
                    outcome="answered" if payload is not None else "no_answer",
                    answer=payload,
                    grade_reason=g.reason if payload is not None else err,
                    attempts=[
                        Attempt(
                            round=0,
                            stage=DIRECT,
                            outcome="answered" if payload is not None else "no_answer",
                            reply_chars=len(reply),
                            truncated=gen.truncated,
                        )
                    ],
                )
            )
        return results


class SelfConsistencyArm(Arm):
    """Arm B. `n_samples` sampled answers per trial, aggregated by majority vote."""

    name = "B_llm_selfconsistency"

    def __init__(
        self,
        *,
        n_samples: int = 4,
        temperature: float = 0.7,
        max_new_tokens: int = 1200,
    ) -> None:
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        self.n_samples = n_samples
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def run(
        self,
        problems: Sequence[Problem],
        seeds: Sequence[int],
        backend: LLMBackend,
    ) -> list[TrialResult]:
        trials = self.trials(problems, seeds)
        # One batched pass per sample index. Each pass uses a distinct derived
        # seed so the k draws of a trial are genuinely independent rather than
        # k identical greedy replies.
        votes: list[list[dict[str, Any] | None]] = [[] for _ in trials]
        truncations = [0] * len(trials)

        for sample in range(self.n_samples):
            requests = [
                Request(
                    prompts.direct_prompt(p),
                    self.name,
                    p.id,
                    seed * 1000 + sample,
                    DIRECT,
                )
                for p, seed in trials
            ]
            gens = backend.generate(
                requests,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            for i, gen in enumerate(gens):
                payload, _ = solver.extract_answer(strip_thinking(gen.text))
                votes[i].append(payload)
                truncations[i] += int(gen.truncated)

        results = []
        for i, (problem, seed) in enumerate(trials):
            winner, margin, n_valid = self._vote(votes[i])
            g = grading.grade(winner, problem.expected, problem.answer_keys)
            results.append(
                TrialResult(
                    arm=self.name,
                    problem_id=problem.id,
                    family=problem.family,
                    seed=seed,
                    correct=g.correct,
                    failure_mode=classify(g.correct, answered=winner is not None),
                    outcome="answered" if winner is not None else "no_answer",
                    answer=winner,
                    grade_reason=(
                        f"{g.reason} [vote {margin}/{n_valid} of {self.n_samples}]"
                    ),
                    attempts=[
                        Attempt(
                            round=0,
                            stage=DIRECT,
                            outcome="answered" if winner is not None else "no_answer",
                            truncated=truncations[i] > 0,
                        )
                        for _ in range(self.n_samples)
                    ],
                )
            )
        return results

    @staticmethod
    def _vote(
        payloads: Sequence[dict[str, Any] | None]
    ) -> tuple[dict[str, Any] | None, int, int]:
        """Majority vote. Returns (winner, winning count, number of valid votes).

        Unparseable replies abstain rather than voting for "no answer": a model
        that rambles twice and answers twice should be judged on the answers.
        Ties break toward the earliest sample, which keeps the arm deterministic
        given its draws instead of dependent on dict ordering.
        """
        valid = [p for p in payloads if p is not None]
        if not valid:
            return None, 0, 0
        keys = [_answer_key(p) for p in valid]
        counts = Counter(keys)
        best = max(counts.values())
        for key, payload in zip(keys, valid):
            if counts[key] == best:
                return payload, best, len(valid)
        return valid[0], best, len(valid)  # unreachable
