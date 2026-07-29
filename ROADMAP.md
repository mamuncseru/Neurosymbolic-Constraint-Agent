# Roadmap — Neurosymbolic Constraint Agent

Living plan. Updated as phases land.

**Goal.** Give an LLM a constraint problem in English. Have it translate the
problem into a formal Z3 specification rather than answer directly. Run the
solver. When the solver fails, feed its error back and let the LLM repair the
spec. Measure whether this pipeline is more accurate *and more reliable* than
the same LLM answering the same problems on its own.

## The central question

The obvious framing — "does adding a solver make the LLM more accurate?" — is
not the interesting one, and it is not even the honest one. A repair loop is
built on an asymmetry that decides the whole result:

> **The solver can only report its own errors.** It reports syntax errors, type
> errors, timeouts, and unsatisfiability. It cannot report that the spec is a
> perfectly valid encoding of *the wrong problem*.

So the loop has a hard ceiling built into it. It repairs the failures it can
see, and is structurally blind to the failure that matters most. That gives the
project a question with a real edge:

> **How much of an LLM's failure on constraint problems is repairable by a
> solver that can only see its own errors — and how much is silent
> mis-formalization, which the loop can never detect and which converts a
> visibly-confused model into a confidently wrong one?**

Every neurosymbolic result gets split three ways, never reported as one number:

| Outcome | What it means | Operational cost |
| --- | --- | --- |
| **Solver-verified correct** | Spec ran, model found, answer matches truth | The win |
| **Loud failure** | Crash / timeout / unsat after repairs exhausted | Cheap — you *know* you failed |
| **Silent mis-formalization** | Spec ran clean, solver returned `sat`, answer is wrong | Expensive — a wrong answer wearing a proof's authority |

An LLM-only baseline has no third category because it has no second one: every
failure is silent. If the neurosymbolic arm's gain comes entirely from
converting silent failures into loud ones, that is a real and useful result, and
it is a different result from "it is more accurate." Both get reported.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| LLM | **Qwen2.5-Coder-7B-Instruct** on `nedc_012` (4× A40 48GB), escalating to 14B if 7B floors out | Coder variants write markedly better Z3Py than the general Qwen2.5 checkpoints already cached. Local means free, reproducible, and unaffected by a vendor updating the model under the benchmark |
| Formal target | **Z3Py**, executed in a locked-down subprocess | LLMs have seen far more Z3Py than SMT-LIB2, so translation quality is higher and — critically — Python tracebacks are far richer repair signal than SMT-LIB parse errors |
| Problems | 25, curated from **ZebraLogicBench, BBH `logical_deduction`, AR-LSAT** | Independently authored, so the benchmark cannot be unconsciously shaped to suit Z3. Every ground-truth answer re-verified locally |
| Grading | Structured `ANSWER_JSON` exact match, **identical across all arms** | Both arms emit the same schema, so no arm wins on answer-parsing leniency |
| Baseline | Single-shot CoT **and** a compute-matched self-consistency control | See "The fair-baseline problem" below. This is load-bearing |
| Reliability | k=5 seeds per problem per arm — 125 trials per arm | Reliability *is* cross-seed variance. One run per problem cannot measure it at all |
| Repair budget | R=3 repair rounds (4 LLM calls max) | Fixed and charged to the ledger, so the compute-matched baseline can be sized against it |

## The fair-baseline problem

The neurosymbolic arm gets up to 4 LLM calls per problem: one translation plus
three repairs. A single-shot baseline gets one. Comparing those two and
declaring the solver responsible for the difference is a rigged experiment —
part of any gain is simply that one arm was allowed to think four times.

So there are four arms, and the ablation structure is the point:

| Arm | Description | What it isolates |
| --- | --- | --- |
| **A** | LLM-only, single-shot CoT | The naive baseline |
| **B** | LLM-only, self-consistency, token-matched to arm D | Whether the gain is *the solver* or just *more compute* |
| **C** | Neurosymbolic, **no repair** — translate once, run, accept | Whether formalization alone helps, before any loop |
| **D** | Neurosymbolic, full repair loop (R=3) | The complete system |

A→D is the headline the brief asks for. **B→D is the one that is actually
defensible**, and C→D is the only comparison that isolates what the repair loop
itself contributes. If D beats A but not B, the honest conclusion is that the
solver bought nothing that four samples would not have bought — and that
conclusion gets written down.

Every LLM call in every arm charges one shared `TokenLedger`. No arm accounts
for its own cost.

## On n=25

Twenty-five problems is a small benchmark, and this needs saying up front rather
than in a footnote. The 95% CI on a single arm scoring 60% at n=25 is roughly
±19 points. Two arms 15 points apart are **not** distinguishable by their
error bars alone.

Three things are done about it, none of which is pretending otherwise:

1. **Paired testing.** All arms see identical problems and identical seeds, so
   the comparison uses a paired bootstrap / McNemar test over per-problem
   outcomes rather than comparing two independent proportions. Pairing recovers
   most of the lost power, because problem difficulty is the dominant variance
   term and pairing cancels it.
2. **k=5 seeds** turns 25 data points into 125 trials and, more importantly,
   separates *problem* variance from *model* variance — which is the whole
   reliability question.
3. **Effect sizes and CIs are reported on every number.** No bare percentages,
   and no claim of significance that the interval does not support.

If the headline gap turns out to be inside the noise, that is the finding.

## Phases

- [x] **Phase 0 — Scaffold & probe.** Repo, layout, this roadmap. Verify z3.
      Then the load-bearing measurement: hand Qwen2.5-Coder-7B three pilot
      problems and read its raw Z3Py. This confirms the operating point is not
      degenerate — a model that *never* emits runnable Z3Py makes the repair
      loop unmeasurable, and one that never errs makes it pointless.
      **Done — see "The operating point" below.**
- [x] **Phase 1 — Dataset.** 25 problems: 10 zebra, 10 ordering, 5 UNSAT, each
      family spanning easy/medium/hard. Every label re-derived locally and
      proved unique; the UNSAT family is derived mechanically rather than
      written. **Done — see "The 25 problems" below.**
- [ ] **Phase 2 — The sandbox.** Executing LLM-written Python is the one part of
      this system that can do real damage, so it is built and tested before
      anything generates code. AST allowlist screen, then a subprocess with
      `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_FSIZE=0` / `RLIMIT_NPROC`, no
      network, scratch cwd, hard wall-clock kill on the process group. Tested
      with a deliberately hostile corpus.
- [ ] **Phase 3 — Runtime.** `LLMBackend` (mock + hf), `TokenLedger`, the
      translation prompt, and the repair prompt that formats a solver failure
      into usable feedback. Mock backend first so every test runs GPU-free.
- [ ] **Phase 4 — Baseline arms.** A and B. Same `ANSWER_JSON` contract as the
      neurosymbolic arms, so grading is one code path.
- [ ] **Phase 5 — Neurosymbolic arms.** C and D. The failure taxonomy is
      recorded per attempt, not per problem, so the repair loop's trajectory is
      inspectable: what broke, what the solver said, what the LLM changed.
- [ ] **Phase 6 — Eval harness.** k seeds, resume/caching, the accuracy and
      reliability metric suite, paired significance tests.
- [ ] **Phase 7 — Report.** Markdown + self-contained HTML + JSON, with findings
      derived from the numbers.

## Metrics

**Accuracy** — exact-match on `ANSWER_JSON`, per arm, with paired bootstrap CIs.

**Reliability** — the part a single accuracy number hides:

- **Consistency profile.** Per problem, over k=5 seeds: solved 5/5 (reliably
  correct), 0/5 (reliably wrong), or in between (**flaky**). An arm at 60%
  built from 15 reliable problems is a different system from one at 60% built
  from 30 coin flips, and only the second is dangerous to deploy.
- **Failure-mode split.** Loud vs. silent, per the table above.
- **Selective accuracy.** If you only accept answers the arm signals confidence
  in — solver-verified `sat` for D, self-consistency agreement for B — what is
  the precision, and at what coverage? An arm that knows when to abstain is
  worth more than its raw accuracy suggests.
- **Repair dynamics.** Rounds to success, error class at each round, and the
  rate at which a repair *breaks* a previously-working spec.

## The 25 problems

| Family | n | Source | Difficulties |
| --- | --- | --- | --- |
| zebra | 10 | ZebraLogicBench `grid_mode`, 3×3 to 5×4 | 4 easy / 3 med / 3 hard |
| ordering | 10 | BBH `logical_deduction` 3, 5, 7 objects | 4 easy / 3 med / 3 hard |
| unsat | 5 | derived from verified problems (below) | 2 easy / 2 med / 1 hard |

**Labels are derived, not trusted.** ZebraLogicBench's public release redacts
its solution grids, so ground truth is re-derived here. Both curation scripts
are deliberately brittle — they refuse any clue they do not recognise, any
descriptor that does not resolve to exactly one value, and any problem whose
constraints are not *uniquely* satisfiable. Since these puzzles are generated to
have one solution, a dropped clue leaves the system under-constrained (≥2
solutions) and a mis-parsed one contradicts the intended solution (0 solutions);
either way it is rejected. BBH adds a third check that is not derived from
anything local: the derived ordering must imply exactly one option, and it must
be the one BBH published. **That check caught a real bug** — `"third-to-last"`
matching the bare superlative `"last"` — which had produced an ordering
consistent with every constraint the parser had understood, and which no amount
of internal validation would have found.

**The UNSAT family is derived, not written.** Public sources were chosen so the
benchmark could not be shaped to suit Z3, and hand-authoring five problems would
hand that back. Instead each takes a puzzle whose unique solution is already
verified and appends one clue contradicting it; unsatisfiability is then *proved*
with Z3 rather than assumed. Two refinements make them worth including: the added
clue uses the source's own vocabulary (a generic "is in position 3" would be a
stylistic tell), and it targets an object whose position the text never states
outright — contradicting an explicitly pinned object yields two adjacent
sentences that disagree, which is detectable without reasoning. The first
attempt produced exactly that (`"Mel finished last. Mel finished third."`) and
was rejected.

This family exists because it is the one place the solver can do something the
LLM structurally cannot: **prove a negative**. An LLM that fails to find a
solution has not shown there is none. Z3 returns `unsat` as a decision.

## The operating point

Phase 0 ran Qwen2.5-Coder-7B-Instruct greedily over the three pilot problems,
one A40, 1200 max new tokens. Three problems is a sanity check, not a
measurement — but it is enough to rule out both degenerate regimes:

| | result |
| --- | --- |
| Spec produced a gradable answer | 2/3 |
| Spec correct | 1/3 |
| **Silent mis-formalisation** | **1/3** (ran clean, `sat`, wrong answer) |
| Direct answer parsed | 2/3 |
| Direct answer correct | 0/3 |

Both failure modes the project needs are present in three problems. One spec
died on a real Z3 API error (`Const` with a misused `EnumSort`) — repairable
signal. One ran cleanly and returned a confident, wrong schedule, having
dropped the no-overlap constraint: the silent mis-formalisation this benchmark
exists to count, appearing unprompted on the first run. And the direct baseline
scored 0/3, so it will not ceiling.

Model load is ~136s and a single greedy spec takes 8–15s. At ~1100 generations
for the full sweep that is most of a day single-stream, which is why the
backend and the repair loop are both batch-first.

**A fairness bug this probe caught.** The model ended one direct answer with
`...}}**` — trailing markdown bold. Strict `json.loads` scored that as "no
answer produced". Left alone, the LLM-only arms would have lost points to
formatting while the neurosymbolic arms, printing JSON from a program, never
would — inflating the headline gap with a grader artefact. Extraction now reads
the first complete JSON value and ignores trailing prose
(`tests/test_answer_extraction.py`).

## Evaluation protocol

The 25 problems are the held-out test set and are read **once**, by the report.

Prompt wording, repair-message format, R, and decoding parameters are fixed on a
small **pilot set** of problems drawn from the same sources but disjoint from
the 25. Tuning any of these against the test set would turn the benchmark into
a training set; the pilot exists so that temptation never comes up.

## Known limitations

*(Written from results, not hopes. Populated as phases land.)*

## Layout

```
src/nsa/
  dataset.py     Problem schema, loading, ground-truth verification
  sandbox.py     AST screen + resource-capped subprocess execution
  solver.py      Z3 spec execution, outcome taxonomy, ANSWER_JSON extraction
  ledger.py      TokenLedger — single source of truth for compute spent
  prompts.py     Translation, repair, and direct-answer prompt construction
  backends/      base.py, mock.py, hf.py
  arms/          base.py, llm_only.py, self_consistency.py, neurosymbolic.py
  grading.py     Structured answer comparison, shared by every arm
  runner.py      k-seed evaluation, caching, resume
  metrics.py     Accuracy, consistency, failure taxonomy, selective accuracy
  analysis.py    Paired bootstrap, McNemar, effect sizes
  report.py      Markdown + HTML + JSON
  config.py      YAML config
  cli.py         probe | verify-data | run | eval | report
```
