# Concepts

This page explains the experimental framing, the four-arm ablation, the
three-way failure taxonomy, and the contracts enforced in code.

---

## The asymmetry at the heart of the repair loop

Giving an LLM a theorem prover and feeding errors back sounds like a clean win,
except for one structural asymmetry:

> **The solver can only report its own errors.** It catches syntax errors,
> runtime exceptions, timeouts, policy violations and unsatisfiability. It
> cannot tell you that a valid Z3 program encodes *the wrong problem*.

Every trial therefore lands in one of three operational buckets
(`src/nsa/arms/base.py`):

| Bucket (`failure_mode`) | Meaning | Operational cost |
| --- | --- | --- |
| `correct` | Produced a gradable answer and it matches ground truth | The win |
| `loud_failure` | Produced nothing gradable (crashed, timed out, policy refused, no marker) after repairs exhausted | Cheap — the system *knows* it failed |
| `silent_wrong` | Produced a gradable answer (e.g. clean `sat` or direct JSON) and it is wrong | Expensive — a wrong answer wearing a proof's authority |

An LLM-only baseline has almost no access to `loud_failure`: whenever it prints
an `ANSWER_JSON:` line and gets the puzzle wrong, it fails silently. Separating
the three buckets lets the benchmark distinguish "the solver raised accuracy"
from "the solver converted silent errors into loud ones". Both are real results,
and they are different results.

---

## The nine-class spec outcome taxonomy

Before grading against ground truth, `solver.run_spec` (`src/nsa/solver.py`)
classifies every executed Z3 program into one of nine outcomes:

| Outcome | Answering? | Repairable? | Meaning |
| --- | --- | --- | --- |
| `solved` | Yes | No (final) | Spec ran clean and asserted `satisfiable: true` with all required keys |
| `unsat_asserted` | Yes | No (final) | Spec ran clean and asserted `satisfiable: false` |
| `no_answer` | No | Yes | Spec ran clean but never printed `ANSWER_JSON:` |
| `bad_answer` | No | Yes | `ANSWER_JSON:` was malformed JSON or missing required keys |
| `policy_rejected` | No | Yes | Static AST screen refused an import, builtin, or dunder access |
| `syntax_error` | No | Yes | Python source failed `ast.parse` |
| `runtime_error` | No | Yes | Subprocess exited non-zero (Python exception, Z3 API misuse) |
| `timeout` | No | Yes | Exceeded wall-clock limit; entire process group killed |
| `killed` | No | Yes | Terminated by a signal (typically memory cap `RLIMIT_AS`) |

A tenth outcome, `no_code`, is recorded by `NeurosymbolicArm` when the LLM's
reply contains no extractable Python code block at all.

**Why execution and grading live in separate modules.** `solved` and
`unsat_asserted` are *assertions*, not verdicts. `NeurosymbolicArm` stops as
soon as `res.answered` is true, without ever consulting ground truth. Grading
happens afterward in `grading.grade`. That separation is what makes silent
mis-formalisation countable and prevents the repair loop from accidentally
acting as an oracle.

---

## The four arms and the fair-baseline problem

Arm D is allowed up to 4 LLM calls per trial (1 translation + 3 repairs).
Comparing Arm D against a single-shot baseline (Arm A) and crediting the solver
for the difference confounds mechanism with compute. The benchmark therefore
defines four arms:

| Arm | Class (`src/nsa/arms/`) | Strategy | What it isolates |
| --- | --- | --- | --- |
| **A** | `SingleShotArm` (`A_llm_single`) | 1 greedy CoT call | Naive baseline |
| **B** | `SelfConsistencyArm` (`B_llm_selfconsistency`) | `n_samples` sampled CoT calls, majority vote | Compute-matched control: solver vs. more samples |
| **C** | `NeurosymbolicArm(max_repairs=0)` (`C_nosymbolic_repair`) | Translate once, run, accept | Formalisation alone, before any repair loop |
| **D** | `NeurosymbolicArm(max_repairs=3)` (`D_neurosymbolic`) | Translate + up to 3 repair rounds | Complete neurosymbolic repair system |

- **A → D** is the headline comparison.
- **B → D** is the defensible comparison at matched compute.
- **C → D** isolates what the repair loop itself contributes.

Every call in every arm is billed by the backend (`LLMBackend.generate`) to a
single `TokenLedger` (`src/nsa/ledger.py`), recording both prompt and completion
tokens. Counting prompt tokens matters because repair prompts re-send the
entire failed program plus the traceback and grow rapidly.

---

## The answer contract and shared grading

Every arm — direct or neurosymbolic — must emit one final line:

```text
ANSWER_JSON: {"satisfiable": true, "assignment": {"key": value, ...}}
```

or, for an over-constrained problem:

```text
ANSWER_JSON: {"satisfiable": false}
```

Requiring `"satisfiable"` explicitly means an arm must *assert* unsatisfiability
to earn credit on the UNSAT family; crashing or printing nothing never earns
credit by accident.

Two extraction and grading rules keep the comparison fair across arms:

1. **First complete JSON value (`solver.extract_answer`).** A Z3 script prints
   bare JSON, whereas an LLM writing prose frequently appends trailing markdown
   like `...}}**` or a period. Using `json.JSONDecoder.raw_decode` from the
   first `{` after the last `ANSWER_JSON:` marker prevents the LLM-only arms
   from losing points to formatting noise.
2. **Narrow normalisation (`grading.normalize`).** Absorbs pure notation
   differences (`3` vs `3.0` vs `"3"`, `"Blue"` vs `"blue"`, surrounding
   whitespace) while checking `bool` before `int`/`float` so `True` never
   matches `1`. It never guesses at prose like `"house 3"` for `3`.

---

## Why the loop is round-synchronous

`LLMBackend.generate` operates on batches of `Request` objects rather than one
prompt at a time. `NeurosymbolicArm.run` translates every active trial in one
batch, executes every resulting spec, then repairs all remaining failures in
the next batch. On a 7B model with ~1100 total generations across the planned
sweep, batching reduces wall time from roughly a day to roughly an hour.
`HFBackend` also groups requests by seed so sampling RNG stays deterministic
within each batch composition, and measures prompt tokens from the attention
mask rather than padded tensor width.
