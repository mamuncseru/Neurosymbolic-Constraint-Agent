# Neurosymbolic Constraint Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-059669)](https://mamuncseru.github.io/Neurosymbolic-Constraint-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

An LLM reads a constraint problem in English, writes a **Z3 specification**
instead of an answer, and the solver decides in a locked-down sandbox. When the
solver fails, its error is fed back and the LLM repairs the spec. This benchmark
measures whether that pipeline is more accurate — and more *reliable* — than the
same model answering directly at matched compute.

📖 **Documentation:** <https://mamuncseru.github.io/Neurosymbolic-Constraint-Agent/>

## The question

> How much of an LLM's failure on constraint problems is repairable by a solver
> that can only see its own errors — and how much is **silent
> mis-formalisation**, which the loop can never detect and which converts a
> visibly confused model into a confidently wrong one?

A repair loop can only see the solver's **own** errors: syntax errors, type
errors, timeouts, policy refusals and unsatisfiability. It is structurally blind
to a spec that runs cleanly and encodes *the wrong problem*. So every
neurosymbolic result is split three ways and never reported as one accuracy
number:

- **Solver-verified correct** — spec ran, model found (or `unsat` asserted),
  answer matches ground truth.
- **Loud failure** — crash, timeout, policy refusal, or missing answer after
  repairs are exhausted. Cheap: you *know* you failed.
- **Silent mis-formalisation** — spec ran clean, solver returned `sat`, answer
  is wrong, wearing a proof's authority.

## Headline result

**The full 25-problem benchmark has not run yet.** The verified 25-problem set,
the sandbox, the shared token ledger and all four arms (A, B, C, D) are built
and tested offline. The only GPU run so far is the **Phase 0 capability probe**
(`bench/probe.py`), which ran `Qwen2.5-Coder-7B-Instruct` greedily on three
hand-written pilot problems (1× A40, 1200 max new tokens) to confirm the
operating point is not degenerate:

| Metric (3 pilot problems, `Qwen2.5-Coder-7B-Instruct`) | Result |
| --- | --- |
| Spec produced a gradable answer | 2/3 |
| Spec correct | 1/3 |
| **Silent mis-formalisation** (clean `sat`, wrong answer) | **1/3** |
| Direct answer parsed | 2/3 |
| Direct answer correct | 0/3 |

Three problems is a sanity check, not a measurement, but both failure modes the
benchmark exists to separate appeared on the first run: one spec died on a real
Z3 API error (`Const` misused with `EnumSort`), one ran cleanly and returned a
confident wrong schedule after dropping the no-overlap constraint, and the
direct baseline scored 0/3. The probe also caught a grader fairness bug
(trailing markdown `**` after `ANSWER_JSON:` in direct replies), now fixed and
regression-tested. See
[Results](https://mamuncseru.github.io/Neurosymbolic-Constraint-Agent/results/)
for the full probe breakdown and the planned metric suite.

## Quick start

Tests and offline arms need only `z3-solver` — no GPU and no network:

```bash
git clone https://github.com/mamuncseru/Neurosymbolic-Constraint-Agent.git
cd Neurosymbolic-Constraint-Agent
pip install -r requirements.txt

python3 -m pytest -q                             # 117 tests, offline CPU
```

Rebuild the verified problem pools and assemble the 25-problem set (needs
network to fetch ZebraLogicBench and BBH, ~2 min):

```bash
python3 scripts/curate_zebra.py --per-size 3 --audit
python3 scripts/curate_bbh.py   --per-config 20 --audit
python3 scripts/build_dataset.py
```

Run the Phase 0 capability probe on a GPU:

```bash
python3 bench/probe.py                           # or via Slurm: bench/probe.sh
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **A real sandbox:** AST allowlist + dunder ban + resource-capped subprocess with scrubbed env | `src/nsa/sandbox.py`, 31 hostile attacks in `tests/test_sandbox.py` |
| **Derived labels:** ZebraLogicBench solutions re-derived and proved unique; BBH orderings cross-checked against published options; UNSAT problems derived and proved unsatisfiable | `scripts/curate_zebra.py`, `scripts/curate_bbh.py`, `scripts/build_dataset.py` |
| **Fair baselines:** Arm D gets up to 4 LLM calls, so Arm B (self-consistency) is sized against it, Arm C (no repair) isolates the loop, and every call bills one shared ledger | `src/nsa/ledger.py`, `src/nsa/arms/` |
| **One grader, no peeking:** Every arm emits `ANSWER_JSON:` and is graded by one function; the repair loop sees only verbatim solver output and accepts any answering spec as final | `src/nsa/grading.py`, `src/nsa/arms/neurosymbolic.py` |

## Status

| Phase | State |
| --- | --- |
| 0 — Scaffold, capability probe on `Qwen2.5-Coder-7B` | ✅ Done |
| 1 — 25-problem verified dataset (10 zebra, 10 ordering, 5 derived UNSAT) | ✅ Done |
| 2 — Hostile-tested AST + subprocess sandbox | ✅ Built and tested (31 attacks) |
| 3 — Runtime (`LLMBackend` mock + hf, `TokenLedger`, prompts, extraction) | ✅ Built and tested |
| 4–5 — All four arms (A single-shot, B self-consistency, C no-repair, D repair loop) | ✅ Built and tested on mock |
| 6 — Eval harness (`runner.py`, `metrics.py`, `analysis.py`, k=5 GPU sweep) | ⏳ Not started |
| 7 — Report (`report.py`, `config.py`, `cli.py`, findings) | ⏳ Not started |

The full living plan, methodological commitments and ablation design are in
[ROADMAP.md](ROADMAP.md).

## Layout

```
src/nsa/
  dataset.py      Problem schema, JSONL loading, answer contract
  sandbox.py      AST allowlist screen + resource-capped subprocess
  solver.py       Z3 spec execution, outcome taxonomy, ANSWER_JSON extraction
  extract.py      Code-block extraction and <think> stripping
  grading.py      Shared structured grader and narrow normalisation
  ledger.py       TokenLedger — single source of truth for compute spent
  prompts.py      Matched translation, repair, and direct-answer prompts
  backends/       LLMBackend interface, offline MockBackend, batched HFBackend
  arms/           Arm interface, SingleShotArm (A), SelfConsistencyArm (B), NeurosymbolicArm (C/D)
scripts/          Dataset curation (curate_zebra.py, curate_bbh.py, build_dataset.py)
bench/            Phase 0 capability probe (probe.py, probe.sh)
data/             Pilot set (pilot.jsonl) and held-out 25 (problems.jsonl)
tests/            117 offline tests, including the 31-attack sandbox corpus
docs/             This project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
