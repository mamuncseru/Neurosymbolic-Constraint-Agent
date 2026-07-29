"""Prompt construction for all four arms.

Three prompts matter here and they are written as a set, because the comparison
between them is the experiment:

- `translation_prompt` — NL to Z3Py, used by arms C and D.
- `repair_prompt` — spec + solver failure to corrected spec, used by arm D only.
- `direct_prompt` — NL straight to an answer, used by arms A and B.

**The prompts are matched on everything except the mechanism under test.** Both
the translation and direct prompts state the same answer contract, describe the
same output format, and give one worked example of comparable length. If the
direct prompt were the terse one, the measured advantage of formalisation would
partly be the advantage of having been asked more carefully — a confound that
costs nothing to remove and is invisible once it is in the numbers.

The one thing deliberately *not* matched is the reasoning instruction: the
direct prompt asks for step-by-step reasoning, since that is what the LLM-only
baseline is supposed to be at its best, while the translation prompt asks for
code and no prose. Handicapping the baseline's prompt would make the headline
result meaningless.
"""

from __future__ import annotations

from .dataset import Problem
from .sandbox import ALLOWED_MODULES

_ANSWER_CONTRACT = """\
Your solution must end by printing exactly one line in this format:

    ANSWER_JSON: {"satisfiable": true, "assignment": {...}}

or, if the constraints cannot all be satisfied at once:

    ANSWER_JSON: {"satisfiable": false}

The "assignment" object must contain exactly these keys: %s
Use plain JSON values: strings for names and colours, integers for positions,
hours and counts. Do not wrap the line in code fences or add commentary after it.\
"""

_TRANSLATION_EXAMPLE = '''\
Here is a worked example of the expected style.

Problem: Three friends — Ida, Jon and Kai — sat in seats 1, 2 and 3. Ida did
not sit in seat 1. Jon sat immediately to the right of Ida. Which seat did each
take? (answer keys: Ida, Jon, Kai)

Specification:
```python
import json
from z3 import Int, Solver, Distinct, And, sat

ida, jon, kai = Int('ida'), Int('jon'), Int('kai')
seats = [ida, jon, kai]

s = Solver()
for v in seats:
    s.add(And(v >= 1, v <= 3))
s.add(Distinct(seats))
s.add(ida != 1)
s.add(jon == ida + 1)

if s.check() == sat:
    m = s.model()
    answer = {
        "satisfiable": True,
        "assignment": {
            "Ida": m[ida].as_long(),
            "Jon": m[jon].as_long(),
            "Kai": m[kai].as_long(),
        },
    }
else:
    answer = {"satisfiable": False}

print("ANSWER_JSON:", json.dumps(answer))
```\
'''


def _contract(problem: Problem) -> str:
    return _ANSWER_CONTRACT % ", ".join(repr(k) for k in problem.answer_keys)


def translation_prompt(problem: Problem) -> str:
    """NL problem -> a Z3Py program. Arms C and D."""
    return f"""\
You are translating a word problem into a formal specification for the Z3 \
theorem prover. Write a complete, self-contained Python program that encodes \
the problem's constraints and uses Z3 to solve it.

Rules for the program:
- Write Python only. No explanation before or after the code block.
- It runs in a restricted sandbox. The only modules you may import are: \
{", ".join(sorted(ALLOWED_MODULES))}. There is no file system and no network.
- Encode the constraints declaratively and let Z3 search. Do not enumerate \
candidate assignments in a Python loop; that will time out.
- Handle the unsatisfiable case: if `s.check()` is not `sat`, report that.

{_contract(problem)}

{_TRANSLATION_EXAMPLE}

Now write the specification for this problem.

Problem:
{problem.nl}

(answer keys: {", ".join(problem.answer_keys)})

Specification:
"""


def repair_prompt(problem: Problem, source: str, feedback: str, attempt: int) -> str:
    """Failed spec + solver feedback -> a corrected spec. Arm D only.

    The failure text is quoted verbatim rather than summarised. Summarising it
    would mean this project's *own* error handling was doing part of the repair
    work the experiment is trying to attribute to the solver.
    """
    return f"""\
The specification below was written for the problem that follows it, and it \
failed. This is repair attempt {attempt}.

Problem:
{problem.nl}

(answer keys: {", ".join(problem.answer_keys)})

The specification that failed:
```python
{source}
```

What went wrong:
{feedback}

Rewrite the specification so that it works. Return the complete corrected \
program, not a diff or a description of the change. Keep the same rules as \
before: Python only, no explanation, only these importable modules \
({", ".join(sorted(ALLOWED_MODULES))}), declarative constraints rather than \
Python-side enumeration.

Do not simply re-emit the same program. If the error is a mis-encoded \
constraint, fix the encoding; if the problem genuinely has no solution, say so \
through the answer format rather than by removing constraints until it passes.

{_contract(problem)}

Corrected specification:
"""


def direct_prompt(problem: Problem) -> str:
    """NL problem -> an answer, no solver. Arms A and B."""
    return f"""\
Solve the following logic problem.

Work through it step by step: identify what must be true from each clue, \
combine them, and check your final answer against every clue before committing \
to it. If the clues contradict each other so that no solution can exist, say so.

{_contract(problem)}

Here is an example of the expected final line.

Problem: Three friends — Ida, Jon and Kai — sat in seats 1, 2 and 3. Ida did \
not sit in seat 1. Jon sat immediately to the right of Ida. Which seat did each \
take? (answer keys: Ida, Jon, Kai)

Reasoning: Jon = Ida + 1, so Ida is 1 or 2; Ida is not 1, so Ida = 2 and \
Jon = 3. Kai takes the remaining seat, 1. Checking: Ida is not in seat 1, and \
Jon is immediately right of Ida. Both clues hold.

ANSWER_JSON: {{"satisfiable": true, "assignment": {{"Ida": 2, "Jon": 3, "Kai": 1}}}}

Now solve this problem.

Problem:
{problem.nl}

(answer keys: {", ".join(problem.answer_keys)})
"""
