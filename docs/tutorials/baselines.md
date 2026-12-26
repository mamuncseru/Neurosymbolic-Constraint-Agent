# 04 · Fair baselines and the token ledger

Arm D can make up to 4 LLM calls per trial (1 translation + 3 repairs). To keep
the comparison honest, Arm B (`SelfConsistencyArm`) spends multiple samples on
the LLM-only side and votes across them, and **every** backend call charges one
shared `TokenLedger`.

## Run Arms A, B and D on one shared ledger

```python
import json
from nsa import dataset
from nsa.arms import NeurosymbolicArm, SelfConsistencyArm, SingleShotArm
from nsa.backends.mock import BROKEN_NAME, MockBackend, working_spec
from nsa.ledger import TokenLedger

pilot = dataset.load("data/pilot.jsonl")[2]  # pilot-order-1
right_json = "ANSWER_JSON: " + json.dumps(pilot.expected)
wrong_json = "ANSWER_JSON: " + json.dumps(
    {"satisfiable": True, "assignment": {k: 1 for k in pilot.answer_keys}}
)

shared_ledger = TokenLedger()

# Arm A: single-shot gets it wrong
res_a = SingleShotArm().run(
    [pilot], seeds=[0], backend=MockBackend(wrong_json, ledger=shared_ledger)
)

# Arm B: 4 samples (1 wrong, 3 right) -> majority vote wins
b_backend = MockBackend.from_sequence(
    [wrong_json, right_json, right_json, right_json], ledger=shared_ledger
)
res_b = SelfConsistencyArm(n_samples=4).run([pilot], seeds=[0], backend=b_backend)

# Arm D: fails once, repairs on round 1
d_backend = MockBackend.failing_then(
    [BROKEN_NAME], working_spec(pilot.answer), ledger=shared_ledger
)
res_d = NeurosymbolicArm(max_repairs=3).run([pilot], seeds=[0], backend=d_backend)

for r in [*res_a, *res_b, *res_d]:
    print(
        f"{r.arm:<22} correct={str(r.correct):<5} "
        f"mode={r.failure_mode:<13} calls={r.n_calls} reason={r.grade_reason}"
    )

print("\nShared TokenLedger summary:")
print(shared_ledger.summary())
```

Output:

```text
A_llm_single           correct=False mode=silent_wrong  calls=1 reason=4 of 5 keys wrong or missing: Ana=1 (expected 4), Ben=1 (expected 3), Dan=1 (expected 2), Eve=1 (expected 5)
B_llm_selfconsistency  correct=True  mode=correct       calls=4 reason=all keys match [vote 3/4 of 4]
D_neurosymbolic        correct=True  mode=correct       calls=2 reason=all keys match

Shared TokenLedger summary:
arm         calls   prompt  completion     total  tok/trial
A_llm_single      1      408          45       453        453
B_llm_selfconsistency      4     1632         180      1812        453
D_neurosymbolic      2     1088          84      1172       1172
```

## Reading the ledger

- **No arm reports its own spend.** `LLMBackend.generate` charges
  `self.ledger` directly on every batch, recording `arm`, `problem_id`, `seed`,
  `stage` (`direct`, `translate`, or `repair`), `prompt_tokens` and
  `completion_tokens`.
- **Prompt tokens matter.** Notice `D_neurosymbolic` spent 1,088 prompt tokens
  across 2 calls (453 on `A_llm_single`'s 1 call) because the repair prompt
  re-sends the failed program and solver feedback. Counting only completions
  would hide most of what the repair loop costs.
- **Per-sample seeds in Arm B.** `SelfConsistencyArm` derives each sample's
  request seed as `seed * 1000 + sample` so draws are independent. That is why
  `total` is `1812` across `4` calls while `tok/trial` (grouped by
  `(problem_id, seed)`) shows `453` per sample draw.
- **Normalised voting.** `SelfConsistencyArm._vote` normalises candidate
  answers through `grading.normalize` before counting votes, so `"3"` and `3`
  vote together rather than splitting the election. Unparseable replies abstain
  rather than voting for "no answer".
