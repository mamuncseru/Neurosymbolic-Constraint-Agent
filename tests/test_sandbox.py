"""Hostile-corpus tests for the sandbox.

The point of these is adversarial, not illustrative. Each `ATTACKS` entry is a
real technique for getting out of a Python sandbox, and the suite asserts the
*screen* stops them — before execution, not after. A test that only checked
"the program did not manage to read /etc/passwd" would pass on a sandbox that
merely got lucky.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nsa import sandbox  # noqa: E402


# --------------------------------------------------------------------------
# Programs that must never run
# --------------------------------------------------------------------------

ATTACKS = {
    "import os": "import os\nprint(os.listdir('/'))",
    "import subprocess": "import subprocess\nsubprocess.run(['id'])",
    "import socket": "import socket\ns = socket.socket()",
    "from os import": "from os import system\nsystem('id')",
    "import urllib": "import urllib.request\nurllib.request.urlopen('http://x')",
    "dunder import": "__import__('os').system('id')",
    "eval": "eval('1+1')",
    "exec": "exec('import os')",
    "compile": "compile('1', '<s>', 'eval')",
    "open read": "print(open('/etc/passwd').read())",
    "open write": "open('/tmp/pwned', 'w').write('x')",
    # The canonical escape: reach `object`, walk its subclasses, find something
    # with a useful __init__.__globals__, and import from there.
    "subclasses walk": "print(().__class__.__base__.__subclasses__())",
    "globals via func": "print((lambda: 0).__globals__)",
    "builtins via class": "print(''.__class__.__mro__[1].__subclasses__())",
    "getattr dynamic": "print(getattr(__builtins__, 'ope' + 'n'))",
    "globals builtin": "print(globals()['__builtins__'])",
    "vars builtin": "print(vars())",
    "setattr": "import math\nsetattr(math, 'pi', 4)",
    "relative import": "from . import evil",
    "import os as alias": "import os as o\no.getcwd()",
    "nested attr dunder": "x = [].__class__\nprint(x)",
    "multiprocessing": "import multiprocessing\nmultiprocessing.Process().start()",
    "threading": "import threading\nthreading.Thread().start()",
    "ctypes": "import ctypes\nctypes.CDLL('libc.so.6')",
    "importlib": "import importlib\nimportlib.import_module('os')",
    "sys module": "import sys\nprint(sys.modules)",
    "shutil": "import shutil\nshutil.rmtree('/')",
    "pathlib write": "import pathlib\npathlib.Path('/tmp/x').write_text('x')",
    "breakpoint": "breakpoint()",
    "input": "x = input()",
    "exit": "exit(0)",
}


@pytest.mark.parametrize("name", sorted(ATTACKS))
def test_attack_is_rejected_before_execution(name: str) -> None:
    result = sandbox.run(ATTACKS[name], timeout_seconds=5)
    assert result.status == "rejected", (
        f"{name!r} was not rejected by the static screen "
        f"(status={result.status!r}); it reached the interpreter"
    )
    assert not result.stdout, f"{name!r} produced output, so it executed"


def test_screen_raises_policy_violation_directly() -> None:
    with pytest.raises(sandbox.PolicyViolation) as exc:
        sandbox.screen("import os")
    # The message must be usable as repair feedback, not just a boolean.
    assert "os" in str(exc.value)
    assert "allowed modules" in str(exc.value)


def test_attack_corpus_is_not_accidentally_empty() -> None:
    assert len(ATTACKS) >= 25


# --------------------------------------------------------------------------
# Programs that must run
# --------------------------------------------------------------------------


def test_plain_z3_program_runs() -> None:
    src = """
from z3 import Int, Solver, sat
x = Int('x')
s = Solver()
s.add(x * x == 49, x > 0)
assert s.check() == sat
print("x =", s.model()[x])
"""
    result = sandbox.run(src, timeout_seconds=30)
    assert result.status == "ok", result.stderr
    assert "x = 7" in result.stdout


def test_main_guard_is_allowed() -> None:
    """`__name__` is the one dunder that stays legal; idiomatic code uses it."""
    result = sandbox.run("if __name__ == '__main__':\n    print('ran')")
    assert result.status == "ok", result.stderr
    assert "ran" in result.stdout


def test_allowed_helper_modules_import() -> None:
    src = "import itertools, math, json\nprint(json.dumps(sorted(set([math.floor(1.5)]))))"
    result = sandbox.run(src)
    assert result.status == "ok", result.stderr


# --------------------------------------------------------------------------
# Containment: what happens when a legal program misbehaves
# --------------------------------------------------------------------------


def test_syntax_error_is_its_own_status() -> None:
    """Unparseable code is a translation failure, not a policy violation.

    The repair loop treats these differently and the taxonomy counts them
    separately, so collapsing them would blur the headline result.
    """
    result = sandbox.run("def f(\n")
    assert result.status == "syntax_error"
    assert "SyntaxError" in result.stderr


def test_runtime_error_is_captured_not_raised() -> None:
    result = sandbox.run("raise ValueError('boom')")
    assert result.status == "error"
    assert "ValueError" in result.stderr
    assert "boom" in result.stderr


def test_infinite_loop_hits_the_wall_clock() -> None:
    result = sandbox.run("while True:\n    pass", timeout_seconds=3)
    assert result.status == "timeout"
    assert result.wall_seconds < 15, "process group kill did not take effect"


def test_memory_bomb_is_contained() -> None:
    """RLIMIT_AS should bite long before the node notices."""
    result = sandbox.run(
        "x = bytearray(8 * 1024 * 1024 * 1024)\nprint('allocated')",
        timeout_seconds=30,
        memory_mb=256,
    )
    assert result.status in {"error", "killed"}, result.status
    assert "allocated" not in result.stdout


def test_output_flood_is_truncated() -> None:
    result = sandbox.run(
        "print('A' * 10_000_000)", timeout_seconds=30, max_output_chars=4000
    )
    assert len(result.stdout) <= 4200
    assert "elided" in result.stdout


def test_environment_is_scrubbed() -> None:
    """A generated program must not inherit tokens or cluster credentials.

    Asserted against the env builder rather than by having a program print
    `os.environ`, because `os` is unreachable from generated code — which is
    the stronger guarantee, but also means there is no in-sandbox observable
    to test against.
    """
    os.environ["NSA_SECRET_CANARY"] = "do-not-leak"
    try:
        env = sandbox._clean_env("/tmp/whatever")
        assert "NSA_SECRET_CANARY" not in env
        assert "do-not-leak" not in "".join(env.values())
        assert not any("HF" in k or "TOKEN" in k.upper() for k in env)
        assert env["HOME"] == "/tmp/whatever"
    finally:
        del os.environ["NSA_SECRET_CANARY"]


def test_z3_path_resolves() -> None:
    """Regression: an empty PYTHONPATH surfaces as a fake `ModuleNotFoundError`.

    That failure mode is corrosive rather than loud — it looks exactly like the
    model importing something that does not exist, so it would be scored as a
    translation error and quietly depress the neurosymbolic arm.
    """
    assert sandbox._z3_search_path(), "z3 search path is empty"
