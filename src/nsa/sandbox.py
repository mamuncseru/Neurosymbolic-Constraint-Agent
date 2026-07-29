"""Execute LLM-written Python without trusting a line of it.

This module is the project's only genuine hazard. Everything else is arithmetic
on results; this part hands generated source to a real interpreter. It is built
and tested before any model is allowed to emit code.

Two layers, in this order:

**1. A static allowlist screen.** The AST is walked before execution and the
program is rejected unless every import is on a short allowlist and no
escape-shaped construct appears. This is an *allowlist*, not a denylist: the
question asked of each import is "is it one of the fifteen modules a Z3
encoding could need", not "is it one of the dangerous ones I remembered". A
denylist of `os`, `socket`, `subprocess`, ... is exactly the design that keeps
losing to `__builtins__` reached through `().__class__.__base__.__subclasses__()`,
which is why dunder attribute access is refused outright.

**2. A resource-capped subprocess.** Even a program that passes the screen runs
with its address space, CPU time, file size and process count bounded, in a
fresh session so the whole process *group* can be killed, in a scratch cwd,
with a scrubbed environment. The screen is what should stop an escape; the
subprocess is what contains one if the screen was wrong.

The environment is scrubbed rather than inherited because this process holds
things a generated program has no business reading — HuggingFace tokens,
cluster credentials, the user's home path. Inheriting `os.environ` into
untrusted code would leak all of it for no benefit.

A rejection is not a crash. It is fed back to the repair loop as a failure
message like any solver error, because "you may not import `os`" is exactly the
kind of thing an LLM can act on.
"""

from __future__ import annotations

import ast
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# Modules a Z3 encoding could legitimately need. Anything else is refused.
ALLOWED_MODULES = frozenset(
    {
        "z3",
        "itertools",
        "math",
        "json",
        "functools",
        "collections",
        "re",
        "string",
        "fractions",
        "decimal",
        "operator",
        "typing",
        "dataclasses",
        "enum",
        "copy",
        "heapq",
        "bisect",
        "abc",
    }
)

# Builtins that turn "run this program" into "run any program". `getattr` and
# friends are here because dynamic attribute access re-opens every hole the
# dunder rule closes.
BANNED_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "__import__",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "exit",
        "quit",
        "help",
        "license",
        "credits",
    }
)

# `__name__` is allowed because `if __name__ == "__main__":` is idiomatic and
# harmless. Every other dunder is an escape vector or close enough to one.
ALLOWED_DUNDER_NAMES = frozenset({"__name__"})


class PolicyViolation(Exception):
    """The static screen refused the program. Carries a repair-usable message."""


class _Screen(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: list[str] = []

    def _flag(self, node: ast.AST, msg: str) -> None:
        line = getattr(node, "lineno", "?")
        self.violations.append(f"line {line}: {msg}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root not in ALLOWED_MODULES:
                self._flag(
                    node,
                    f"import of {alias.name!r} is not permitted; "
                    f"allowed modules are {', '.join(sorted(ALLOWED_MODULES))}",
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:  # relative import — there is no package to import from
            self._flag(node, "relative imports are not permitted")
        elif node.module is None or node.module.split(".")[0] not in ALLOWED_MODULES:
            self._flag(
                node,
                f"import from {node.module!r} is not permitted; "
                f"allowed modules are {', '.join(sorted(ALLOWED_MODULES))}",
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        n = node.id
        if n in BANNED_BUILTINS:
            self._flag(node, f"use of {n!r} is not permitted")
        elif n.startswith("__") and n.endswith("__") and n not in ALLOWED_DUNDER_NAMES:
            self._flag(node, f"use of dunder name {n!r} is not permitted")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        a = node.attr
        if a.startswith("__") and a.endswith("__"):
            self._flag(
                node,
                f"access to dunder attribute {a!r} is not permitted "
                "(it is a sandbox-escape route, not a Z3 feature)",
            )
        elif a in BANNED_BUILTINS:
            self._flag(node, f"access to attribute {a!r} is not permitted")
        self.generic_visit(node)


def screen(source: str) -> None:
    """Raise `PolicyViolation` if `source` breaks the static policy.

    A `SyntaxError` is deliberately *not* caught here. Unparseable code is an
    ordinary translation failure that the repair loop should see as a syntax
    error, not as a policy problem, and the two are counted separately.
    """
    tree = ast.parse(source)
    s = _Screen()
    s.visit(tree)
    if s.violations:
        raise PolicyViolation(
            "The program was refused before execution:\n  "
            + "\n  ".join(s.violations)
        )


@dataclass(frozen=True)
class SandboxResult:
    """What happened when a program was run. `status` drives the taxonomy."""

    status: str  # ok | rejected | syntax_error | error | timeout | killed
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    wall_seconds: float = 0.0

    @property
    def ran(self) -> bool:
        return self.status in {"ok", "error", "killed"}

    @property
    def failed(self) -> bool:
        return self.status != "ok"


def _limits(memory_mb: int, cpu_seconds: int) -> None:
    """Applied in the child between fork and exec."""
    # New session: the timeout path can then kill the whole group, so a program
    # that spawns anything cannot outlive its parent by escaping the kill.
    os.setsid()
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # No file may be created or extended. Z3 works in memory; anything writing
    # to disk is doing something the task does not require.
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    # Defence in depth only: the import allowlist already makes forking
    # unreachable. Headroom is measured from current usage so this cannot fail
    # on a login node where the user already has many processes.
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        current = len(os.listdir("/proc")) if os.path.isdir("/proc") else 256
        cap = current + 64
        if hard != resource.RLIM_INFINITY:
            cap = min(cap, hard)
        resource.setrlimit(resource.RLIMIT_NPROC, (cap, hard))
    except (ValueError, OSError):
        pass  # non-fatal; the group kill and CPU cap still apply


def _z3_search_path() -> str:
    """Where the child must look to find `z3`.

    Resolved from the installed package rather than by filtering `sys.path` for
    the string "site-packages", which silently produces an empty path under a
    venv, a conda prefix, or an editable install — and an empty path fails as
    `ModuleNotFoundError: z3` inside the sandbox, i.e. as a fake translation
    error indistinguishable from the model's own mistakes.
    """
    paths: list[str] = []
    try:
        import z3  # noqa: PLC0415 - deliberately local; only needed here

        if z3.__file__:
            paths.append(str(Path(z3.__file__).resolve().parent.parent))
    except ImportError:
        pass
    paths.extend(p for p in sys.path if p and "packages" in p)
    seen: set[str] = set()
    return os.pathsep.join(p for p in paths if not (p in seen or seen.add(p)))


def _clean_env(workdir: str) -> dict[str, str]:
    """A minimal environment. Nothing inherited, nothing secret."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",  # deterministic set/dict iteration
        "PYTHONDONTWRITEBYTECODE": "1",  # RLIMIT_FSIZE=0 would fail the write
        "PYTHONIOENCODING": "utf-8",
        # Keep z3 and the stdlib importable without exposing the project tree.
        "PYTHONPATH": _z3_search_path(),
    }


def run(
    source: str,
    *,
    timeout_seconds: float = 20.0,
    memory_mb: int = 4096,
    max_output_chars: int = 16_000,
) -> SandboxResult:
    """Screen `source`, then execute it under hard limits.

    `timeout_seconds` is wall-clock and is enforced by the parent; `RLIMIT_CPU`
    is set one second higher so a program that genuinely burns CPU is caught by
    the wall clock first and reported as `timeout` rather than `killed`. The
    distinction matters downstream: a Z3 search that times out is a modelling
    problem the repair loop can address, a SIGKILL is not.
    """
    try:
        screen(source)
    except PolicyViolation as exc:
        return SandboxResult(status="rejected", stderr=str(exc))
    except SyntaxError as exc:
        return SandboxResult(
            status="syntax_error",
            stderr=f"SyntaxError: {exc.msg} (line {exc.lineno}, offset {exc.offset})",
        )

    workdir = tempfile.mkdtemp(prefix="nsa-sandbox-")
    script = Path(workdir) / "spec.py"
    script.write_text(source)
    started = time.monotonic()
    proc = None
    try:
        proc = subprocess.Popen(
            # `-s` drops the user site directory, `-B` writes no bytecode
            # (which RLIMIT_FSIZE=0 would refuse anyway). Deliberately *not*
            # `-I` or `-E`: both discard PYTHONPATH, and PYTHONPATH is how the
            # child finds z3. Isolation from this process's secrets comes from
            # the scrubbed environment below, not from the interpreter flags.
            [sys.executable, "-s", "-B", str(script)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=workdir,
            env=_clean_env(workdir),
            text=True,
            errors="replace",
            preexec_fn=lambda: _limits(memory_mb, int(timeout_seconds) + 1),
        )
        try:
            out, err = proc.communicate(timeout=timeout_seconds)
            status = "ok" if proc.returncode == 0 else "error"
            if proc.returncode is not None and proc.returncode < 0:
                status = "killed"
                sig = signal.Signals(-proc.returncode).name
                err = (err or "") + (
                    f"\n[sandbox] process terminated by {sig}"
                    + (
                        " — most likely the memory limit"
                        if sig in {"SIGKILL", "SIGSEGV", "SIGABRT"}
                        else ""
                    )
                )
            return SandboxResult(
                status=status,
                stdout=_truncate(out, max_output_chars),
                stderr=_truncate(err, max_output_chars),
                returncode=proc.returncode,
                wall_seconds=time.monotonic() - started,
            )
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            out, err = proc.communicate()
            return SandboxResult(
                status="timeout",
                stdout=_truncate(out or "", max_output_chars),
                stderr=_truncate(
                    (err or "") + f"\n[sandbox] exceeded {timeout_seconds:g}s wall clock",
                    max_output_chars,
                ),
                returncode=proc.returncode,
                wall_seconds=time.monotonic() - started,
            )
    finally:
        if proc is not None and proc.poll() is None:
            _kill_group(proc)
        shutil.rmtree(workdir, ignore_errors=True)


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the child's whole process group, then the child as a fallback."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _truncate(text: str, limit: int) -> str:
    """Cap output. A program that prints a gigabyte should not become one."""
    if len(text) <= limit:
        return text
    half = limit // 2
    dropped = len(text) - 2 * half
    return f"{text[:half]}\n... [{dropped} characters elided] ...\n{text[-half:]}"
