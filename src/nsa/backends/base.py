"""The generation interface every arm is written against.

One interface, two implementations (`hf`, `mock`). Arms never import a concrete
backend, which is what lets the entire pipeline — including the repair loop and
the evaluation harness — be tested offline with no GPU, then run unchanged on
an A40.

**The primitive is a batch, not a call.** This is a throughput decision that
reaches back into the design of the arms. The full sweep is roughly 1100
generations of ~1200 tokens; issued one at a time on a 7B that is most of a day
of A40 time, and batching turns it into something closer to an hour. So the
repair loop is written round-synchronously — translate every trial, run every
spec, then repair *all* the failures together — rather than as the obvious
per-problem `for` loop. `generate_one` exists for the probe and for tests, and
is deliberately just a wrapper over the batch path so there is only one code
path to get wrong.

The backend charges the ledger itself, from the tokenizer's counts. Passing
`arm`, `problem_id`, `seed` and `stage` into a generation API leaks experiment
concepts into it, and that is the intended trade: the alternative is each arm
reporting its own spend, which is exactly the arrangement that lets a
compute-matched comparison quietly stop being matched.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from ..ledger import TokenLedger


@dataclass(frozen=True)
class Request:
    """One prompt, tagged with the accounting it should be charged under."""

    prompt: str
    arm: str
    problem_id: str
    seed: int
    stage: str


@dataclass(frozen=True)
class Generation:
    """One completion, with the accounting that priced it."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"

    @property
    def truncated(self) -> bool:
        """Hit the token cap.

        Tracked separately because a truncated spec fails as a `SyntaxError`,
        which is indistinguishable from the model writing bad Python but is
        really the harness's fault. If truncation is common the cap is too low
        and the neurosymbolic arm is being charged for the budget rather than
        for its reasoning.
        """
        return self.finish_reason == "length"


class LLMBackend(ABC):
    """A source of completions that charges a shared ledger."""

    def __init__(self, ledger: TokenLedger | None = None) -> None:
        self.ledger = ledger if ledger is not None else TokenLedger()

    @abstractmethod
    def _generate_batch(
        self,
        prompts: Sequence[str],
        *,
        seeds: Sequence[int],
        max_new_tokens: int,
        temperature: float,
    ) -> list[Generation]:
        """Produce one completion per prompt. Implementations override this."""

    def generate(
        self,
        requests: Sequence[Request],
        *,
        max_new_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> list[Generation]:
        """Generate for every request and charge each one."""
        if not requests:
            return []
        gens = self._generate_batch(
            [r.prompt for r in requests],
            seeds=[r.seed for r in requests],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        if len(gens) != len(requests):
            raise RuntimeError(
                f"backend returned {len(gens)} generations for {len(requests)} requests"
            )
        for req, gen in zip(requests, gens):
            self.ledger.charge(
                arm=req.arm,
                problem_id=req.problem_id,
                seed=req.seed,
                stage=req.stage,
                prompt_tokens=gen.prompt_tokens,
                completion_tokens=gen.completion_tokens,
            )
        return gens

    def generate_one(
        self,
        prompt: str,
        *,
        arm: str,
        problem_id: str,
        seed: int,
        stage: str,
        max_new_tokens: int = 1200,
        temperature: float = 0.0,
    ) -> Generation:
        """Single-prompt convenience. Same code path as the batch."""
        return self.generate(
            [Request(prompt, arm, problem_id, seed, stage)],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )[0]

    @property
    def name(self) -> str:
        return type(self).__name__
