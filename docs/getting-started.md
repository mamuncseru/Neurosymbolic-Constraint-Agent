# Getting Started

This page takes you from a fresh clone to a passing test suite and a live run of
the repair loop in a few minutes. Nothing here needs a GPU or a model download.

!!! warning "Work in progress"
    The sandbox, runtime, verified 25-problem dataset, Phase 0 capability probe
    and all four arms (A, B, C, D) are built and tested offline. The k-seed
    evaluation harness (Phase 6), the full GPU sweep on `Qwen2.5-Coder-7B` and
    the report generator (Phase 7) are not started yet. See the
    [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- `z3-solver >= 4.13`, `numpy`, `pyyaml`, `matplotlib` for the sandbox, dataset
  and offline arms.
- `torch >= 2.2`, `transformers >= 4.40` and `huggingface_hub >= 0.20` only for
  the Hugging Face backend (`HFBackend`) and the GPU capability probe.
- `pandas` and `huggingface_hub` if you rebuild the dataset pools from upstream.

## Install

```bash
git clone https://github.com/mamuncseru/Neurosymbolic-Constraint-Agent.git
cd Neurosymbolic-Constraint-Agent

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

There is no package installation step. `pytest.ini` sets `pythonpath = src` for
tests, and the scripts under `scripts/` and `bench/` add `src/` to `sys.path`
themselves. For your own scripts or interactive sessions, set:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
python3 -m pytest -q
```

You should see **117 passed** in a few seconds, completely offline. Two test
files carry the heaviest guarantees:

- `tests/test_sandbox.py` runs a 31-entry hostile corpus (dunder subclass walks,
  `__globals__` reads, dynamic `getattr`, banned imports, fork and memory bombs)
  and asserts that every attack is rejected *before* execution, plus checks
  resource limits, output truncation and environment scrubbing.
- `tests/test_arms.py` drives all four arms (`SingleShotArm`,
  `SelfConsistencyArm`, and `NeurosymbolicArm` with `max_repairs=0` and
  `max_repairs=3`) through `MockBackend`, checking repair trajectories,
  three-way failure classification and shared `TokenLedger` accounting.

## Step 2: Inspect the held-out 25 problems

```bash
PYTHONPATH=src python3 -c "
from collections import Counter
from nsa import dataset
probs = dataset.load('data/problems.jsonl')
print(f'Loaded {len(probs)} problems')
for (fam, diff), n in sorted(Counter((p.family, p.difficulty) for p in probs).items()):
    print(f'  {fam:<10} {diff:<8} {n}')
"
```

Output:

```text
Loaded 25 problems
  ordering   easy     4
  ordering   hard     3
  ordering   medium   3
  unsat      easy     2
  unsat      hard     1
  unsat      medium   2
  zebra      easy     4
  zebra      hard     3
  zebra      medium   3
```

The 25 problems in `data/problems.jsonl` are the held-out test set. Prompt
development and sanity checks use the disjoint 3-problem pilot file
`data/pilot.jsonl`.

## Step 3: Run a Z3 spec in the sandbox

```bash
PYTHONPATH=src python3 -c "
from nsa import solver
code = '''
import json
from z3 import Int, Solver, sat
x = Int('x')
s = Solver()
s.add(x * x == 49, x > 0)
s.check()
print('ANSWER_JSON:', json.dumps({'satisfiable': True, 'assignment': {'x': s.model()[x].as_long()}}))
'''
res = solver.run_spec(code, answer_keys=('x',))
print(res.outcome, res.answer)
"
```

Output:

```text
solved {'satisfiable': True, 'assignment': {'x': 7}}
```

---

## What next

- Follow the full pipeline in the [End-to-End Guide](end-to-end.md).
- Work through the four CPU-only [Tutorials](tutorials/index.md).
- Read [Concepts](concepts.md) for the three-way failure split, the four arms
  and the answer contract.
- Check the Phase 0 probe output and planned metrics on [Results](results.md).
