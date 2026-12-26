# Roadmap

The full living plan — including locked-in decisions, the n=25 power discussion
and the evaluation protocol — lives in
[`ROADMAP.md`](https://github.com/mamuncseru/Neurosymbolic-Constraint-Agent/blob/main/ROADMAP.md)
in the repository.

| Phase | What | Status |
| --- | --- | --- |
| 0 | Scaffold, Z3 check, capability probe on `Qwen2.5-Coder-7B` | ✅ Done |
| 1 | 25-problem verified dataset (10 zebra, 10 ordering, 5 derived UNSAT) | ✅ Done |
| 2 | AST allowlist + resource-capped subprocess sandbox, 31-attack hostile corpus | ✅ Built and tested |
| 3 | Runtime: `LLMBackend` (`mock` + `hf`), `TokenLedger`, matched prompts, extraction | ✅ Built and tested |
| 4 | Baseline arms: `SingleShotArm` (A), `SelfConsistencyArm` (B), shared `grading.py` | ✅ Built and tested on mock |
| 5 | Neurosymbolic arms: `NeurosymbolicArm` (C no-repair, D R=3 repair loop) | ✅ Built and tested on mock |
| 6 | Eval harness: `runner.py`, `metrics.py`, `analysis.py` (k=5 seeds, paired bootstrap, McNemar) | ⏳ Not started |
| 7 | Report & CLI: `report.py`, `config.py`, `cli.py`, written findings | ⏳ Not started |

---

## Bugs caught early by the verification checks

**`"third-to-last"` parsed as `"last"` (Phase 1).** In `scripts/curate_bbh.py`,
a naive superlative check matched `"last"` inside `"third-to-last"`, producing
a self-consistent ordering that satisfied every constraint the parser had
understood. No internal uniqueness check could have caught it; the independent
cross-check against BBH's published multiple-choice answer caught it
immediately.

**One-line UNSAT giveaways (Phase 1).** The first draft of
`scripts/build_dataset.py` scanned the intro sentence of BBH problems when
looking for already-pinned objects, which marked every object as pinned and
fell back to contradicting an explicitly stated fact (`"Mel finished last. Mel
finished third."`). Dropping the intro sentence and skipping donors where every
object is already pinned ensures every UNSAT contradiction requires multi-step
inference.

**Trailing markdown on direct answers (Phase 0 probe).** `Qwen2.5-Coder-7B`
ended a direct reply with `...}}**`. Strict `json.loads` scored that as no
answer, which would have handicapped Arms A and B relative to Z3 scripts that
print bare JSON. `solver.extract_answer` now parses the first complete JSON
object with `raw_decode`.

---

## Evaluation protocol

The 25 problems in `data/problems.jsonl` are held out and read **once**, by the
final report. Prompt wording, repair feedback formatting, repair budget (R=3)
and decoding parameters are fixed on the disjoint pilot set (`data/pilot.jsonl`)
before the test sweep runs.
