# Rebuilding the dataset

The held-out 25 problems live in `data/problems.jsonl` and are committed to the
repository. You only need to run the curation scripts if you want to audit the
derivation, inspect rejected puzzles, or assemble a larger pool.

Rebuilding the pools requires network access to Hugging Face Hub plus `pandas`
and `huggingface_hub`.

---

## 1. Curate the ZebraLogicBench pool

`allenai/ZebraLogicBench` (`grid_mode`) ships its solution grids redacted
(`___`). `scripts/curate_zebra.py` parses each puzzle's attribute header and
clues into Z3 constraints and accepts a puzzle **only** if:

1. Every attribute bullet and clue matches a known pattern (unrecognised clues
   raise `ParseError` rather than being skipped).
2. Every descriptor resolves uniquely to one attribute value.
3. The Z3 constraint system has **exactly one** satisfying assignment.

```bash
python3 scripts/curate_zebra.py \
  --sizes "3*3,3*4,4*3,4*4,4*5,5*4" \
  --per-size 3 \
  --out data/zebra_pool.jsonl \
  --audit
```

Pass `--audit` to print each accepted puzzle alongside its derived solution for
manual inspection.

## 2. Curate the BBH `logical_deduction` pool

`lukaemon/bbh` ships `logical_deduction` as multiple choice (one true letter
per puzzle). `scripts/curate_bbh.py` derives the **complete ordering** over all
3, 5, or 7 objects and requires three independent conditions to agree:

1. The Z3 constraint system has **exactly one** solution.
2. Evaluated against that solution, **exactly one** of the multiple-choice
   options is true.
3. That option is **the one BBH published**.

```bash
python3 scripts/curate_bbh.py \
  --configs logical_deduction_three_objects,logical_deduction_five_objects,logical_deduction_seven_objects \
  --per-config 20 \
  --out data/bbh_pool.jsonl \
  --audit
```

Direction conventions (for example "position 1 is the leftmost and position N is
the rightmost") are written explicitly into each emitted problem's `nl` text so
no arm is graded on guessing an unstated convention.

## 3. Assemble the 25-problem benchmark

`scripts/build_dataset.py` selects 10 zebra puzzles and 10 BBH orderings spread
across `easy`, `medium` and `hard`, then derives 5 UNSAT problems from **unused**
donors in the pools:

```bash
python3 scripts/build_dataset.py \
  --zebra 10 --ordering 10 --unsat 5 \
  --seed 20260728 \
  --out data/problems.jsonl
```

For each UNSAT problem, the script:

- Selects an object whose position is *not* explicitly pinned in the original
  text (so the contradiction requires multi-step inference rather than spotting
  two adjacent sentences that disagree).
- Appends one contradicting clue in the source's own phrasing.
- Proves unsatisfiability with Z3 (`prove_unsat_zebra` / `prove_unsat_ordering`)
  before accepting it.

## 4. Verify with the offline tests

```bash
python3 -m pytest tests/test_dataset.py tests/test_curation.py tests/test_pilot_groundtruth.py -q
```
