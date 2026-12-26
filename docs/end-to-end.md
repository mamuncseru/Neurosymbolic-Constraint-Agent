# End-to-End Guide

The project is organised as a staged pipeline: build verified problems from
public sources, verify the model's operating point on a disjoint pilot set, then
evaluate all four arms against the held-out 25 problems under a single token
ledger and grader.

```mermaid
flowchart LR
  A["curate_zebra.py<br/>curate_bbh.py"] --> B["build_dataset.py<br/>data/problems.jsonl"]
  C["data/pilot.jsonl<br/>3 pilots"] --> D["bench/probe.py<br/>Phase 0 probe"]
  B --> E["Arms A, B, C, D<br/>src/nsa/arms/"]
  D --> E
  E -.-> F["runner.py / metrics.py<br/>Phase 6, planned"]
  F -.-> G["report.py<br/>Phase 7, planned"]
```

| Stage | Script / Module | Output | Needs | Status |
| --- | --- | --- | --- | --- |
| Curate zebra pool | `scripts/curate_zebra.py` | `data/zebra_pool.jsonl` | Network, CPU | Done |
| Curate BBH pool | `scripts/curate_bbh.py` | `data/bbh_pool.jsonl` | Network, CPU | Done |
| Assemble 25-problem set | `scripts/build_dataset.py` | `data/problems.jsonl` | Pools, CPU | Done |
| Phase 0 capability probe | `bench/probe.py` | `bench/probe_results.json` | 1× GPU (local HF weights) | Done |
| Arms A, B, C, D | `src/nsa/arms/` | `list[TrialResult]` + `TokenLedger` | Mock: CPU; `HFBackend`: GPU | Built, tested on mock |
| k-seed eval harness | `src/nsa/runner.py`, `metrics.py`, `analysis.py` | `runs/*.json` | GPU for full sweep | Planned (Phase 6) |
| Report & CLI | `src/nsa/report.py`, `cli.py` | Markdown + HTML + JSON | Eval outputs | Planned (Phase 7) |

The intermediate pools (`data/*_pool.jsonl`) and raw probe dump
(`bench/probe_results.json`) are gitignored; `data/pilot.jsonl` and
`data/problems.jsonl` are committed.

---

## 1. Curate the verified problem pools

Public constraint benchmarks either redact their answers (ZebraLogicBench) or
expose only a single multiple-choice letter (BBH `logical_deduction`). Both
curation scripts re-derive complete ground truth locally with Z3 and reject
anything that is not uniquely satisfiable:

```bash
python3 scripts/curate_zebra.py --per-size 3 --audit
python3 scripts/curate_bbh.py   --per-config 20 --audit
```

See [Rebuilding the dataset](guides/dataset.md) for the exact rejection rules
and the independent BBH cross-check.

## 2. Assemble the held-out 25 problems

```bash
python3 scripts/build_dataset.py
```

This draws 10 zebra puzzles and 10 BBH orderings spread across easy, medium and
hard, then takes 5 *unused* donor puzzles and appends one contradicting clue
written in the source's own phrasing. Each derived UNSAT problem is proved
unsatisfiable with Z3 before being written to `data/problems.jsonl`.

## 3. Run the Phase 0 capability probe

Before touching the held-out 25, `bench/probe.py` checks whether the target
model sits in a measurable regime on the 3-problem `data/pilot.jsonl`:

```bash
python3 bench/probe.py \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --max-new-tokens 1200 \
  --data data/pilot.jsonl \
  --out bench/probe_results.json
```

On a Slurm cluster, `bench/probe.sh` wraps this command with offline Hugging
Face settings. See [Running on a GPU cluster](guides/cluster.md).

## 4. Exercise all four arms offline

All four arms share the `Arm` interface (`src/nsa/arms/base.py`) and run
identically on `MockBackend` (CPU) or `HFBackend` (GPU):

- `SingleShotArm` (`A_llm_single`) — one greedy CoT call per trial.
- `SelfConsistencyArm` (`B_llm_selfconsistency`) — `n_samples` sampled CoT
  calls per trial, aggregated by normalised majority vote.
- `NeurosymbolicArm(max_repairs=0)` (`C_nosymbolic_repair`) — translate once
  to Z3Py, execute in sandbox, accept outcome.
- `NeurosymbolicArm(max_repairs=3)` (`D_neurosymbolic`) — translate and repair
  up to 3 rounds from verbatim solver feedback.

Every call in every arm is billed to a shared `TokenLedger` by the backend
itself, so no arm reports its own compute. [Tutorial 03](tutorials/repair-loop.md)
and [Tutorial 04](tutorials/baselines.md) walk through running them.

## 5. Planned: k-seed sweep and report (Phases 6–7)

Once `runner.py`, `metrics.py`, `analysis.py` and `report.py` land, the full
evaluation will run k=5 seeds across all 25 problems (125 trials per arm),
size Arm B's sample budget from Arm D's ledger spend, and emit paired bootstrap
confidence intervals, McNemar tests, consistency profiles and selective-accuracy
curves.
