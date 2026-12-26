# 02 · The sandbox and the outcome taxonomy

Executing LLM-written Python is the only genuinely hazardous part of this
system. `src/nsa/sandbox.py` enforces two layers — a static AST allowlist
screen, followed by a resource-capped subprocess with a scrubbed environment —
and `src/nsa/solver.py` maps every execution into a nine-class outcome taxonomy
with repair-usable feedback.

## 1. Feed eight test cases to `solver.run_spec`

This snippet runs an escape attempt, a banned import, a syntax error, a runtime
error, an infinite loop, a silent exit, a malformed answer, and a valid Z3 spec
through `solver.run_spec`:

```python
from nsa import solver

cases = [
    ("escape_dunder", "print(().__class__.__base__.__subclasses__())"),
    ("banned_import", "import os\nprint(os.listdir('.'))"),
    ("syntax_error",  "def broken(\n"),
    ("runtime_error", "from z3 import Int\nx = Intt('x')"),
    ("timeout",       "while True:\n    pass"),
    ("no_answer",     "from z3 import Int\nx = Int('x')\nprint('finished')"),
    ("bad_answer",    "import json\nprint('ANSWER_JSON:', json.dumps({'satisfiable': True, 'assignment': {'a': 1}}))"),
    ("solved",        "import json\nfrom z3 import Int, Solver, sat\nx = Int('x')\ns = Solver()\ns.add(x == 7)\ns.check()\nprint('ANSWER_JSON:', json.dumps({'satisfiable': True, 'assignment': {'x': s.model()[x].as_long()}}))"),
]

for label, src in cases:
    res = solver.run_spec(src, answer_keys=("x",), timeout_seconds=1.5)
    first_line = res.feedback.splitlines()[0] if res.feedback else ""
    print(f"{label:<15} -> outcome={res.outcome:<16} answered={str(res.answered):<5} {first_line[:68]}")
```

Output:

```text
escape_dunder   -> outcome=policy_rejected  answered=False The program was refused before execution:
banned_import   -> outcome=policy_rejected  answered=False The program was refused before execution:
syntax_error    -> outcome=syntax_error     answered=False The program does not parse as Python.
runtime_error   -> outcome=runtime_error    answered=False The program raised an exception.
timeout         -> outcome=timeout          answered=False The program did not finish within 1.5 seconds. This usually means th
no_answer       -> outcome=no_answer        answered=False The program ran without error but never printed a line containing 'A
bad_answer      -> outcome=bad_answer       answered=False 'assignment' is missing required keys: ['x']. It must contain exactl
solved          -> outcome=solved           answered=True  
```

## 2. How the two layers divide responsibility

- **Static screen (`sandbox.screen`).** Parses the AST before spawning any
  process. Every `import` must be in `ALLOWED_MODULES` (18 modules: `z3`,
  `itertools`, `math`, `json`, `functools`, `collections`, `re`, `string`,
  `fractions`, `decimal`, `operator`, `typing`, `dataclasses`, `enum`, `copy`,
  `heapq`, `bisect`, `abc`). Dynamic escape builtins (`eval`, `exec`, `open`,
  `getattr`, `globals`, `__import__`, ...) and all dunder names/attributes
  other than `__name__` raise `PolicyViolation`.
- **Subprocess (`sandbox.run`).** Starts `python -s -B` in a fresh temporary
  directory, in a new session (`os.setsid()`) so a timeout SIGKILLs the entire
  process group, with `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_CORE=0`,
  `RLIMIT_FSIZE=0`, and a scrubbed environment (`_clean_env`) that hides
  credentials and project paths while keeping `z3` importable.
- **Path scrubbing (`solver._clean`).** Strips the temporary `/tmp/nsa-sandbox-.../`
  directory name from tracebacks before handing `feedback` to the repair loop
  so identical errors group cleanly.

## 3. Run the 31-attack hostile corpus

```bash
python3 -m pytest tests/test_sandbox.py -q
```

Every hostile payload is asserted to return `status="rejected"` *before* any
subprocess is launched.
