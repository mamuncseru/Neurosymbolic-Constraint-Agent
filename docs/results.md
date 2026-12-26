# Results

<div class="ag-verdict" markdown>

**Status: no full benchmark results yet.** The 25-problem held-out set, the
sandbox and all four arms are built and tested offline, but the k=5 GPU sweep
(Phase 6) has not run. The only measured numbers so far come from the **Phase 0
capability probe** (`bench/probe.py`) on three disjoint pilot problems.

</div>

---

## Phase 0 capability probe (3 pilot problems)

The probe ran `Qwen2.5-Coder-7B-Instruct` greedily (`temperature=0.0`,
`max_new_tokens=1200`) on `data/pilot.jsonl` using one A40 (48 GB). Three
problems is a sanity check, not a benchmark measurement — its job is to rule out
a degenerate operating point (a model that never emits runnable Z3Py, or a
baseline that already ceilings at 3/3) before the held-out 25 are touched.

### Summary

| Metric | Result |
| --- | --- |
| Spec produced a gradable answer | **2 / 3** |
| Spec correct | **1 / 3** |
| Silent mis-formalisation (ran clean, `sat`, wrong answer) | **1 / 3** |
| Direct answer parsed | **2 / 3** |
| Direct answer correct | **0 / 3** |

### Per-problem breakdown

From `bench/probe_results.json`:

| Pilot | Family | Spec outcome | Spec verdict | Direct verdict |
| --- | --- | --- | --- | --- |
| `pilot-zebra-1` | zebra | `runtime_error` | Loud failure: `Const` misused with `EnumSort` (15.1 s) | Wrong: `house2_pet=None`, expected `'fish'` (15.9 s) |
| `pilot-sched-1` | scheduling | `solved` | **Silent mis-formalisation**: `start_D=0`, expected `4` (10.5 s) | Wrong: `start_B=2`, `start_D=0` (27.3 s) |
| `pilot-order-1` | ordering | `solved` | **Correct**: all 5 keys match (7.9 s) | Parse failure on trailing `**`, fixed after probe (30.1 s) |

### What the probe established

1. **Both failure modes appear immediately.** `pilot-zebra-1` failed loudly on a
   real Z3Py API mistake (`EnumSort` returns `(sort, values)` and the model
   passed the tuple to `Const`) — exactly the kind of traceback a repair round
   can act on. `pilot-sched-1` ran cleanly and returned `sat` with a wrong
   schedule because the model dropped the no-overlap constraint — the silent
   mis-formalisation this project exists to count.
2. **The direct baseline does not ceiling.** It scored 0/3 on the easy pilot
   problems.
3. **Throughput requires batching.** Model load took ~136s and single-stream
   generations took 7.9–30.1s. At ~1100 generations for the full 4-arm × 5-seed
   sweep, single-stream execution would take most of a day, which is why
   `LLMBackend` and `NeurosymbolicArm` are batch-first.
4. **A fairness bug was caught before the benchmark ran.** On `pilot-order-1`,
   the direct answer ended with `...}}**` (trailing markdown bold). Strict
   `json.loads` rejected it as unparseable, whereas Z3 programs print bare JSON.
   `solver.extract_answer` now uses `JSONDecoder.raw_decode` to read the first
   complete JSON object and ignore trailing prose (`tests/test_answer_extraction.py`).

---

## What the full benchmark will measure (Phase 6)

When the k=5 evaluation harness runs across the 25 held-out problems (125 trials
per arm), results will be reported along four axes rather than as a single
accuracy number:

1. **Accuracy with paired CIs.** Exact-match on `ANSWER_JSON:` for Arms A, B, C
   and D, with paired bootstrap confidence intervals and McNemar tests over
   per-problem outcomes (pairing cancels problem difficulty, the dominant
   variance term at n=25).
2. **Failure-mode split.** Fraction of trials in `correct`, `loud_failure` and
   `silent_wrong`, per arm and per family (`zebra`, `ordering`, `unsat`).
3. **Consistency profile.** Over k=5 seeds per problem: reliably correct (5/5),
   reliably wrong (0/5), or flaky (1/5–4/5).
4. **Selective accuracy & repair dynamics.** Precision vs. coverage when
   accepting only confident outputs (solver-verified `sat`/`unsat` for D,
   majority-vote agreement for B), plus rounds-to-success and error classes per
   repair round.

---

## Known limitations

- **n = 25 is small.** A single proportion of 60% at n=25 has a 95% CI of
  roughly ±19 points. Paired testing and k=5 seeds recover power on arm
  differences, and every reported number will carry an interval; if the gap is
  inside the noise, that is the finding.
- **Batch-composition dependence in `HFBackend`.** PyTorch sampling RNG is
  process-global, so `HFBackend` groups requests by seed and re-seeds per chunk.
  Exact reproducibility depends on deterministic trial ordering, which
  `Arm.trials` enforces by sorting `(seed, problem.id)`.
- **One model family so far.** Planned runs target `Qwen2.5-Coder-7B-Instruct`
  (with escalation to 14B only if 7B floors out).
