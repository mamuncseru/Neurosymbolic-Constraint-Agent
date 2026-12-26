# 01 · The 25 problems and the answer contract

Every arm in this benchmark is graded by the same function against the same
`ANSWER_JSON:` schema. This tutorial loads the held-out dataset, inspects its
composition, and exercises `solver.extract_answer` and `grading.grade`.

## 1. Load `data/problems.jsonl`

`dataset.load` validates every record on load: closed family and difficulty
sets, unique IDs, exact key match between `answer_keys` and `answer` for
satisfiable problems, and `answer=None` for unsatisfiable ones.

```python
from collections import Counter
from nsa import dataset

problems = dataset.load("data/problems.jsonl")
print(f"Loaded {len(problems)} problems")
counts = Counter((p.family, p.difficulty) for p in problems)
for (fam, diff), n in sorted(counts.items()):
    print(f"  {fam:<10} {diff:<8} {n}")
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

## 2. Inspect a problem and its `expected` target

`Problem.expected` returns the exact JSON object shape an arm must emit:

```python
p = problems[0]
print(f"Example: {p.id} ({p.family}, {p.difficulty}, sat={p.satisfiable})")
print(f"Source:  {p.source}")
print(f"Keys ({len(p.answer_keys)}): {p.answer_keys[:4]} ...")
print("Expected:", p.expected)
```

Output:

```text
Example: zebra-3x3-002 (zebra, easy, sat=True)
Source:  ZebraLogicBench/grid_mode/lgp-test-3x3-11
Keys (9): ('house1_name', 'house1_food', 'house1_haircolor', 'house2_name') ...
Expected: {'satisfiable': True, 'assignment': {'house3_name': 'Arnold', 'house2_name': 'Eric', 'house1_name': 'Peter', 'house1_food': 'grilled cheese', 'house3_food': 'spaghetti', 'house2_food': 'pizza', 'house2_haircolor': 'blonde', 'house1_haircolor': 'black', 'house3_haircolor': 'brown'}}
```

## 3. Extraction and narrow normalisation

Direct-answer arms often wrap or follow `ANSWER_JSON:` with markdown (for
example trailing `**` bold markers, observed on the Phase 0 probe).
`solver.extract_answer` uses `json.JSONDecoder.raw_decode` to read the first
complete JSON object and ignore trailing prose, and `grading.grade` normalises
purely notational differences (`"2"` vs `2`, `3.0` vs `3`, case, whitespace):

```python
from nsa import grading, solver

ok = grading.grade(p.expected, p.expected, p.answer_keys)
print("Exact match:", ok)

raw_reply = (
    'Reasoning: ...\n'
    'ANSWER_JSON: {"satisfiable": true, "assignment": {"Ida": "2", "Jon": 3.0, "Kai": 1}}**'
)
payload, err = solver.extract_answer(raw_reply)
print("Extracted payload:", payload)
g = grading.grade(
    payload,
    {"satisfiable": True, "assignment": {"Ida": 2, "Jon": 3, "Kai": 1}},
    ("Ida", "Jon", "Kai"),
)
print("Graded with normalisation:", g)
```

Output:

```text
Exact match: Grade(correct=True, reason='all keys match', wrong_keys=())
Extracted payload: {'satisfiable': True, 'assignment': {'Ida': '2', 'Jon': 3.0, 'Kai': 1}}
Graded with normalisation: Grade(correct=True, reason='all keys match', wrong_keys=())
```

## 4. Grading UNSAT problems

On the `unsat` family, an arm must explicitly assert `{"satisfiable": false}`.
Failing to produce an answer (`None`) never earns credit:

```python
unsat_p = next(x for x in problems if not x.satisfiable)
print(f"UNSAT example: {unsat_p.id} ({unsat_p.difficulty})")
print("  Correct UNSAT:", grading.grade({"satisfiable": False}, unsat_p.expected, unsat_p.answer_keys))
print("  No answer:    ", grading.grade(None, unsat_p.expected, unsat_p.answer_keys))
```

Output:

```text
UNSAT example: unsat-bbh-position-3-008 (easy)
  Correct UNSAT: Grade(correct=True, reason='correctly asserted no solution exists', wrong_keys=())
  No answer:     Grade(correct=False, reason='no answer produced', wrong_keys=())
```
