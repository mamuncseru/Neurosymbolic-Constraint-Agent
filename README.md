# Neurosymbolic Constraint Agent

An LLM reads a constraint problem in English, writes a **Z3 specification**
instead of an answer, and the solver decides. When the solver fails, its error
is fed back and the LLM repairs the spec. The question is whether that pipeline
is more accurate — and more *reliable* — than the same model answering directly.

See [ROADMAP.md](ROADMAP.md) for the full plan, the ablation structure, and the
methodological commitments. The short version of what makes this more than a
wrapper around a solver:

> A repair loop can only see the solver's **own** errors. It fixes syntax,
> types, timeouts and unsatisfiability, and is structurally blind to a spec that
> runs perfectly and encodes the wrong problem. So results are never reported as
> one accuracy number — they are split into **solver-verified correct**, **loud
> failure** (crash/unsat, you know you failed), and **silent
> mis-formalisation** (clean `sat`, wrong answer, wearing a proof's authority).

## Status

| Phase | State |
| --- | --- |
| 0 — Scaffold, sandbox, capability probe | in progress |
| 1 — 25-problem verified dataset | pools built, selection pending |
| 2–7 | not started |

## Layout

```
src/nsa/        runtime package (see ROADMAP.md § Layout)
scripts/        dataset curation — curate_zebra.py, curate_bbh.py
bench/          capability probes and their Slurm wrappers
data/           problem pools and the final 25
tests/          69 tests, all offline
```

## Running things

Tests need no GPU and no network:

```bash
python3 -m pytest tests/ -q
```

Rebuild the problem pools (needs network, ~2 min):

```bash
python3 scripts/curate_zebra.py --per-size 3 --audit
python3 scripts/curate_bbh.py   --per-config 20 --audit
```

Capability probe on the A40 node:

```bash
sbatch --export=ALL,NSA_ROOT=$PWD bench/probe.sh
```

## Two things worth knowing

**The sandbox is real.** `src/nsa/sandbox.py` executes model-written Python. It
screens the AST against a module *allowlist* (not a denylist), refuses all
dunder attribute access, then runs the program in a resource-capped subprocess
with a scrubbed environment in a fresh session. `tests/test_sandbox.py` is a
31-entry hostile corpus — `__subclasses__` walks, `__globals__` reads, dynamic
`getattr`, fork bombs, memory bombs — and asserts each is rejected *before*
execution, not merely survived.

**The labels are derived, not trusted.** ZebraLogicBench's public release ships
its solution grids redacted, so ground truth is re-derived locally. Both
curation scripts are deliberately brittle: they refuse any clue they do not
recognise, any descriptor that does not resolve uniquely, and any problem whose
constraint system is not *uniquely* satisfiable. For BBH there is a third,
independent check — the derived ordering must imply exactly one option, and it
must be the one BBH published. That check paid for itself immediately by
catching a real parser bug (`"third-to-last"` resolving to last place), which
had produced a self-consistent but wrong ordering that no amount of internal
validation would have caught.

## Environment

Slurm, `gpu` partition, node `nedc_012` (4× A40 48GB). Compute nodes have no
DNS, so model loading resolves to a local snapshot path and runs with
`HF_HUB_OFFLINE=1`.
