# 03 · The repair loop on a mock backend

`MockBackend` (`src/nsa/backends/mock.py`) lets you script multi-round
trajectories and test Arm C (`max_repairs=0`) and Arm D (`max_repairs=3`)
completely offline. This tutorial runs three scenarios on `pilot-order-1`:

1. A model that fails twice (`BANNED_IMPORT`, then `BROKEN_NAME`) and succeeds
   on repair round 2.
2. A model that emits a syntactically valid Z3 program with the wrong answer —
   demonstrating **silent mis-formalisation**.
3. Arm C (no repair) on a failing first attempt — demonstrating **loud
   failure**.

## Run all three scenarios

```python
from nsa import dataset, ledger
from nsa.arms import NeurosymbolicArm
from nsa.backends.mock import (
    BANNED_IMPORT,
    BROKEN_NAME,
    MockBackend,
    working_spec,
)

pilot = dataset.load("data/pilot.jsonl")[2]  # pilot-order-1
print(f"Pilot problem: {pilot.id} ({pilot.family}), expected={pilot.expected['assignment']}")

# Case 1: fails twice (banned import, NameError), then succeeds on repair 2
led = ledger.TokenLedger()
backend = MockBackend.failing_then(
    [BANNED_IMPORT, BROKEN_NAME],
    working_spec(pilot.answer),
    ledger=led,
)
arm_d = NeurosymbolicArm(max_repairs=3)
[res] = arm_d.run([pilot], seeds=[0], backend=backend)
print(f"\nCase 1 (repaired): correct={res.correct} mode={res.failure_mode} calls={res.n_calls} repairs={res.repair_rounds}")
for a in res.attempts:
    print(f"  round={a.round} stage={a.stage:<9} outcome={a.outcome}")

# Case 2: silent mis-formalisation (clean sat, wrong assignment)
wrong_ans = {k: 1 for k in pilot.answer_keys}
backend_silent = MockBackend(working_spec(wrong_ans))
[res_silent] = arm_d.run([pilot], seeds=[0], backend=backend_silent)
print(f"\nCase 2 (silent):   correct={res_silent.correct} mode={res_silent.failure_mode} calls={res_silent.n_calls} reason={res_silent.grade_reason}")

# Case 3: arm C (no repair) on the same failing-then-working sequence
backend_c = MockBackend.failing_then([BANNED_IMPORT], working_spec(pilot.answer))
arm_c = NeurosymbolicArm(max_repairs=0)
[res_c] = arm_c.run([pilot], seeds=[0], backend=backend_c)
print(f"\nCase 3 (arm C):    correct={res_c.correct} mode={res_c.failure_mode} calls={res_c.n_calls} outcome={res_c.outcome}")
```

Output:

```text
Pilot problem: pilot-order-1 (ordering), expected={'Ana': 4, 'Ben': 3, 'Cleo': 1, 'Dan': 2, 'Eve': 5}

Case 1 (repaired): correct=True mode=correct calls=3 repairs=2
  round=0 stage=translate outcome=policy_rejected
  round=1 stage=repair    outcome=runtime_error
  round=2 stage=repair    outcome=solved

Case 2 (silent):   correct=False mode=silent_wrong calls=1 reason=4 of 5 keys wrong or missing: Ana=1 (expected 4), Ben=1 (expected 3), Dan=1 (expected 2), Eve=1 (expected 5)

Case 3 (arm C):    correct=False mode=loud_failure calls=1 outcome=policy_rejected
```

## What to notice

- **In Case 1**, `res.attempts` records the full trajectory (`round`, `stage`,
  `outcome`, `feedback`, `code`, `wall_seconds`), so later analysis can group
  failures by error class and round.
- **In Case 2**, Arm D stops after **1 call** even though 3 repair rounds
  remain. Because the spec ran cleanly and printed a well-formed `ANSWER_JSON:`,
  the solver reported no error — and the loop never peeks at ground truth. The
  trial lands in `silent_wrong`.
- **In Case 3**, Arm C (`max_repairs=0`) does not repair the policy rejection
  and lands in `loud_failure`.
