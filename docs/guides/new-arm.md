# Adding an arm or a backend

Arms and backends are decoupled through two small abstract base classes:
`Arm` (`src/nsa/arms/base.py`) and `LLMBackend` (`src/nsa/backends/base.py`).
Every arm runs unchanged on `MockBackend` (CPU) and `HFBackend` (GPU).

---

## Adding a new arm

Subclass `Arm` and implement `run(problems, seeds, backend) -> list[TrialResult]`:

```python
from typing import Sequence
from nsa import grading, prompts, solver
from nsa.arms.base import Arm, Attempt, TrialResult, classify
from nsa.backends.base import LLMBackend, Request
from nsa.dataset import Problem
from nsa.ledger import DIRECT


class MyArm(Arm):
    name = "E_custom"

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
        gens = backend.generate(requests, max_new_tokens=1200, temperature=0.0)
        results = []
        for (problem, seed), gen in zip(trials, gens):
            payload, err = solver.extract_answer(gen.text)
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
                    attempts=[Attempt(round=0, stage=DIRECT, outcome="answered")],
                )
            )
        return results
```

Keep four invariants when writing a new arm:

1. **Use `self.trials(problems, seeds)`** so trial ordering is deterministic
   (required by `HFBackend`'s seed grouping).
2. **Issue batched `backend.generate(requests, ...)` calls** rather than
   per-trial loops, so GPU runs stay practical.
3. **Never bypass `grading.grade` or `classify`** — every arm must be judged on
   the same `ANSWER_JSON:` contract and three-way `failure_mode` split.
4. **Never inspect `problem.expected` inside a repair loop** — grading happens
   only after the trial finishes.

---

## Adding a new backend

Subclass `LLMBackend` and override `_generate_batch`. You do **not** charge the
`TokenLedger` yourself; `LLMBackend.generate` wraps `_generate_batch` and bills
every returned `Generation` automatically.

```python
from typing import Sequence
from nsa.backends.base import Generation, LLMBackend


class MyBackend(LLMBackend):
    def _generate_batch(
        self,
        prompts: Sequence[str],
        *,
        seeds: Sequence[int],
        max_new_tokens: int,
        temperature: float,
    ) -> list[Generation]:
        out: list[Generation] = []
        for prompt, seed in zip(prompts, seeds):
            # Call your model / API here and return real tokenizer counts.
            text = "..."
            out.append(
                Generation(
                    text=text,
                    prompt_tokens=0,
                    completion_tokens=0,
                    finish_reason="stop",  # or "length" if capped
                )
            )
        return out
```

Report accurate `prompt_tokens`, `completion_tokens`, and `finish_reason`
(`"stop"` vs `"length"`). `Generation.truncated` relies on `finish_reason` so
the analysis can separate token-cap truncations from genuine syntax errors.
