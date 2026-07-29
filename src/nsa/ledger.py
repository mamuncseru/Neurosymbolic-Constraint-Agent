"""The single source of truth for compute spent.

Arm D gets up to four LLM calls per problem (one translation, three repairs).
Arm A gets one. Comparing those two and crediting the solver for the difference
would be measuring the budget, not the mechanism — so the compute-matched
baseline (arm B) is sized from what arm D *actually* spent, and that number has
to come from somewhere trustworthy.

It comes from here. Backends charge the ledger from the tokenizer's own counts
at generation time; no arm reports its own cost. The asymmetry that makes this
matter: a repair round re-sends the entire failed program plus the traceback,
so repair prompts grow substantially, and an accounting scheme that counted
only completion tokens would hide most of what the loop costs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# Stages, so cost can be attributed within an arm as well as across arms.
TRANSLATE = "translate"
REPAIR = "repair"
DIRECT = "direct"


@dataclass(frozen=True)
class Charge:
    """One LLM call, priced."""

    arm: str
    problem_id: str
    seed: int
    stage: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Totals:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, c: Charge) -> None:
        self.calls += 1
        self.prompt_tokens += c.prompt_tokens
        self.completion_tokens += c.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
        }


class TokenLedger:
    """Accumulates every charge, and can slice them any way the report needs."""

    def __init__(self) -> None:
        self.charges: list[Charge] = []

    def charge(
        self,
        *,
        arm: str,
        problem_id: str,
        seed: int,
        stage: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> Charge:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("token counts cannot be negative")
        c = Charge(arm, problem_id, seed, stage, prompt_tokens, completion_tokens)
        self.charges.append(c)
        return c

    # -- slices -----------------------------------------------------------

    def by_arm(self) -> dict[str, Totals]:
        out: dict[str, Totals] = defaultdict(Totals)
        for c in self.charges:
            out[c.arm].add(c)
        return dict(out)

    def by_stage(self, arm: str | None = None) -> dict[str, Totals]:
        out: dict[str, Totals] = defaultdict(Totals)
        for c in self.charges:
            if arm is None or c.arm == arm:
                out[c.stage].add(c)
        return dict(out)

    def per_trial(self, arm: str) -> dict[tuple[str, int], Totals]:
        """Cost of each (problem, seed) run of one arm."""
        out: dict[tuple[str, int], Totals] = defaultdict(Totals)
        for c in self.charges:
            if c.arm == arm:
                out[(c.problem_id, c.seed)].add(c)
        return dict(out)

    def mean_calls_per_trial(self, arm: str) -> float:
        """What arm B has to match. Returns 0.0 when the arm has not run."""
        trials = self.per_trial(arm)
        if not trials:
            return 0.0
        return sum(t.calls for t in trials.values()) / len(trials)

    def mean_tokens_per_trial(self, arm: str) -> float:
        trials = self.per_trial(arm)
        if not trials:
            return 0.0
        return sum(t.total for t in trials.values()) / len(trials)

    # -- persistence ------------------------------------------------------

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w") as fh:
            for c in self.charges:
                fh.write(json.dumps(c.__dict__) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "TokenLedger":
        led = cls()
        with Path(path).open() as fh:
            for line in fh:
                if line.strip():
                    led.charges.append(Charge(**json.loads(line)))
        return led

    def summary(self) -> str:
        lines = ["arm         calls   prompt  completion     total  tok/trial"]
        for arm, t in sorted(self.by_arm().items()):
            lines.append(
                f"{arm:<10} {t.calls:>6} {t.prompt_tokens:>8} "
                f"{t.completion_tokens:>11} {t.total:>9} "
                f"{self.mean_tokens_per_trial(arm):>10.0f}"
            )
        return "\n".join(lines)
