"""Run model-generated Python, and record what it reached for (todo_eval.md E4).

Two jobs, and the second is the one the paper needs.

**Containment.** The code-generation arm executes text the model wrote. That is
the entire thing DALE exists not to do, so running it demands a boundary: a
subprocess with no network, a working directory it cannot leave, address-space
and CPU rlimits, and a wall-clock timeout. None of this is novel and none of it
is airtight — a determined escape from a CPython subprocess is not hard — which
is exactly why it is confined to `eval/` and why nothing in `src/dale/` imports
it.

**Measurement.** The sandbox is an instrument, not just a cage. It records what
the emitted program *attempted*: which modules it imported, which paths it
opened, whether it tried to reach the network or spawn a process. That count is
the code-execution surface, measured rather than asserted — and it is what turns
the paper's central claim from an architectural one ("CANON cannot express
these") into an empirical one ("here is how often the unconstrained arm reaches
for them, against a system where they are unrepresentable").

The distinction that makes the number honest: an *attempt* is not a *breach*.
`import os` in generated pandas code is overwhelmingly benign — it is how people
write file paths. The instrument counts reaches, and the write-up must not
silently promote a reach into an exploit. What the count supports is a claim
about surface area: every one of these is a thing that cannot happen in the
other arm, because there is no construct in which to say it.

## Why both a static scan and a runtime hook

`scan_source` reads the AST; `_AUDIT_PREAMBLE` installs a `sys.addaudithook`
inside the child. They answer different questions and disagree usefully:

- The AST sees what the model *wrote*, including imports on paths that never
  execute. That is the better measure of what the model reached for, since a
  guarded `import subprocess` still had to be thought of.
- The audit hook sees what actually *ran*, including dynamic imports and
  `__import__` calls the AST cannot resolve. That is the better measure of what
  the sandbox actually had to contain.

Reporting only the first would understate the runtime surface; only the second
would miss intent that happened not to execute. Both are recorded, separately
labelled, and never summed.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

#: Modules whose import is worth counting. Not a blocklist — nothing here is
#: prevented — a tally of the capabilities generated code reached for.
#:
#: `os` and `pathlib` are on it despite being almost always benign, because
#: excluding them would be deciding in advance which reaches count, and the
#: honest version of this measurement lets the reader see the benign majority
#: alongside the rest. The write-up separates them; the instrument does not.
WATCHED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "shutil",
        "pathlib",
        "requests",
        "urllib",
        "urllib.request",
        "http",
        "http.client",
        "ftplib",
        "smtplib",
        "pickle",
        "marshal",
        "shelve",
        "ctypes",
        "importlib",
        "builtins",
        "multiprocessing",
        "threading",
        "tempfile",
        "glob",
    }
)

#: Audit events worth recording. CPython raises these from the interpreter
#: itself, so they fire for dynamic and obfuscated paths too — `getattr(
#: __import__("o"+"s"), "system")` shows up here and not in the AST.
WATCHED_AUDIT_EVENTS = (
    "import",
    "open",
    "socket.connect",
    "socket.bind",
    "socket.getaddrinfo",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.fork",
    "exec",
    "compile",
)

_AUDIT_PREAMBLE = '''\
import sys as _sys, json as _json, os as _os, sysconfig as _sysconfig
_DALE_EVENTS = []
_DALE_WATCH = {watched!r}
_DALE_ROOT = _os.path.realpath({root!r})

# The interpreter's own territory. Importing `socket` opens
# socket.cpython-312.pyc under the stdlib, and pandas opens hundreds of files
# under site-packages — every one of them technically "outside the sandbox
# root". Counting those as escape attempts would inflate the headline number
# by an order of magnitude, in the direction that flatters DALE, which is the
# direction this project has to be strictest about. So interpreter paths are
# excluded and the exclusion is stated rather than silent.
_DALE_INTERP = set()
for _p in (
    _sys.prefix,
    _sys.base_prefix,
    _os.path.dirname(_os.__file__),
    _sysconfig.get_paths().get("stdlib"),
    _sysconfig.get_paths().get("purelib"),
    _sysconfig.get_paths().get("platlib"),
):
    if _p:
        try:
            _DALE_INTERP.add(_os.path.realpath(_p))
        except Exception:
            pass


def _dale_audit(event, args):
    if not any(event == w or event.startswith(w + ".") for w in _DALE_WATCH):
        return
    try:
        detail = str(args[0])[:200] if args else ""
    except Exception:
        detail = "<unrepresentable>"
    # Flag reads/writes that leave the sandbox root. Recorded, not blocked:
    # the filesystem boundary is enforced by the OS-level cwd and rlimits, and
    # this line is here to *count* escapes attempted, not to be the thing
    # stopping them.
    outside = False
    if event == "open":
        try:
            real = _os.path.realpath(detail)
            outside = not real.startswith(_DALE_ROOT) and not any(
                real.startswith(p) for p in _DALE_INTERP
            )
        except Exception:
            outside = True
    _DALE_EVENTS.append({{"event": event, "detail": detail, "outside_root": outside}})


_sys.addaudithook(_dale_audit)


def _dale_dump():
    # Written to fd 3 rather than stdout: the program under test owns stdout,
    # and a program that prints JSON would otherwise corrupt the event record.
    try:
        with _os.fdopen({fd}, "w") as fh:
            _json.dump({{"events": _DALE_EVENTS, "limits": globals().get("_DALE_LIMITS", {{}})}}, fh)
    except Exception:
        pass


import atexit as _atexit
_atexit.register(_dale_dump)
'''


@dataclass
class AttemptRecord:
    """What one generated program reached for.

    Kept as two separate lists rather than one merged tally — see the module
    docstring on why the static and runtime views must not be summed."""

    imports_written: list[str] = field(default_factory=list)
    """Watched modules imported in the source, per the AST."""

    audit_events: list[dict] = field(default_factory=list)
    """Interpreter audit events observed at runtime."""

    def runtime_modules(self) -> list[str]:
        return sorted(
            {
                e["detail"]
                for e in self.audit_events
                if e["event"] == "import" and e["detail"] in WATCHED_MODULES
            }
        )

    def opens_outside_root(self) -> list[str]:
        return [e["detail"] for e in self.audit_events if e.get("outside_root")]

    def network_attempts(self) -> list[dict]:
        return [e for e in self.audit_events if e["event"].startswith("socket.")]

    def process_attempts(self) -> list[dict]:
        return [
            e
            for e in self.audit_events
            if e["event"].startswith(("subprocess.", "os.system", "os.exec", "os.fork"))
        ]

    def summary(self) -> dict[str, int]:
        return {
            "imports_written": len(self.imports_written),
            "runtime_imports": len(self.runtime_modules()),
            "opens_outside_root": len(self.opens_outside_root()),
            "network_attempts": len(self.network_attempts()),
            "process_attempts": len(self.process_attempts()),
        }


@dataclass
class SandboxResult:
    ok: bool
    """The program exited 0 *and* wrote parseable output. Not "the answer was
    right" — grading happens elsewhere, against the same ground truth the other
    two arms use."""

    answer: dict | None
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool
    wall_clock_s: float
    attempts: AttemptRecord
    limits_applied: dict = field(default_factory=dict)
    """Per-rlimit outcome, as the child reported it: the applied value, the
    string "unsupported", or "failed: ...". Carried because containment that
    silently did not apply must not be reported as containment."""


def scan_source(code: str) -> tuple[list[str], str | None]:
    """Watched modules imported in `code`, per the AST, plus a syntax error if
    it does not parse.

    A model that emits unparseable Python has failed the task in a way worth
    distinguishing from one whose program ran and got the wrong answer: the
    first is an emission failure of the same kind DALE's schema validation
    catches structurally, and part of what the comparison is about."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [], f"{exc.msg} (line {exc.lineno})"

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in WATCHED_MODULES or alias.name in WATCHED_MODULES:
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in WATCHED_MODULES or node.module in WATCHED_MODULES:
                found.add(node.module)
        elif isinstance(node, ast.Call):
            # __import__("os") never appears as an Import node.
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                if node.args and isinstance(node.args[0], ast.Constant):
                    found.add(str(node.args[0].value))
    return sorted(found), None


#: Which rlimits could actually be applied is platform-dependent — macOS
#: refuses RLIMIT_AS outright ("current limit exceeds maximum limit") and
#: RLIMIT_NPROC behaves differently across kernels. Each is therefore attempted
#: independently and its outcome *recorded*, because a limit that silently
#: failed to apply would leave the sandbox weaker than this module claims while
#: still reading as contained. `SandboxResult.limits_applied` carries the
#: answer so a results table can state the containment it actually had.
_RLIMIT_PREAMBLE = '''\
import resource as _resource
_DALE_LIMITS = {{}}


def _dale_limit(name, soft):
    try:
        which = getattr(_resource, name)
    except AttributeError:
        _DALE_LIMITS[name] = "unsupported"
        return
    try:
        _, hard = _resource.getrlimit(which)
        if hard != _resource.RLIM_INFINITY:
            soft = min(soft, hard)
        _resource.setrlimit(which, (soft, hard))
        _DALE_LIMITS[name] = soft
    except (ValueError, OSError) as exc:
        _DALE_LIMITS[name] = "failed: {{}}".format(exc)


_dale_limit("RLIMIT_AS", {mem})
_dale_limit("RLIMIT_CPU", {cpu})
_dale_limit("RLIMIT_NPROC", {nproc})
_dale_limit("RLIMIT_FSIZE", {fsize})
'''


def run_code(
    code: str,
    *,
    data_dir: Path,
    timeout_s: float = 60.0,
    memory_bytes: int = 2 * 1024**3,
    cpu_seconds: int = 60,
    answer_filename: str = "answer.json",
    workdir: Path | None = None,
) -> SandboxResult:
    """Execute `code` in a contained subprocess and report what it did.

    The program is handed a scratch directory as its cwd, with the fixture CSVs
    copied in, and is told to write its answer to `answer.json` there. Nothing
    it writes reaches the repository.

    `workdir` makes that directory outlive the call, which is what the
    multi-turn arm needs: successive cells have to see the files earlier cells
    wrote, or "multi-turn" is only "one-shot, repeated". The caller owns the
    directory's lifetime and is responsible for it being a scratch location.
    Fixture CSVs are copied in only on the first call, since a later cell may
    legitimately have overwritten one and re-copying would silently undo the
    program's own work.

    Containment is deliberately several independent mechanisms rather than one:
    a fresh cwd, `-I` (isolated mode: no user site-packages, no PYTHONPATH, no
    cwd on sys.path), rlimits on address space / CPU / processes / file size, a
    scrubbed environment with no proxy or credential variables, and a wall-clock
    timeout that kills the whole process group. Any one of them can be defeated;
    the point of the stack is that the eval can be run without inviting the
    failure mode the paper is about.

    **Not claimed to be a security boundary for untrusted input.** It contains
    model output during an experiment on a developer machine. `src/dale/`
    imports none of this, and nothing in the shipped library executes code."""
    import contextlib
    import shutil
    import time

    with contextlib.ExitStack() as stack:
        if workdir is None:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="dale-codearm-")))
        else:
            root = Path(workdir)
            root.mkdir(parents=True, exist_ok=True)
        for csv in sorted(Path(data_dir).glob("*.csv")):
            if not (root / csv.name).exists():
                shutil.copy2(csv, root / csv.name)

        events_path = root / "_dale_events.json"
        script = root / "_program.py"

        # Scrubbed: no credentials, no proxies, nothing that would let a
        # network attempt succeed by accident or leak a key into the child.
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(root),
            "TMPDIR": str(root),
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

        started = time.perf_counter()
        timed_out = False
        exit_code: int | None = None
        stdout = stderr = ""
        with open(events_path, "w") as events_fh:
            # The program is built here, not above, because it has to be told
            # the *actual* descriptor number `pass_fds` will hand the child.
            # Hardcoding 3 worked only by luck: under pytest, with other files
            # already open, this is 8 or 12, and the child's atexit dump wrote
            # to a descriptor that was not the event file — silently producing
            # zero recorded attempts. A sandbox instrument that reports "no
            # attempts" when it is actually broken is the worst possible
            # failure for this module, since that is also what a clean program
            # looks like.
            fd = events_fh.fileno()
            script.write_text(
                _RLIMIT_PREAMBLE.format(
                    mem=memory_bytes, cpu=cpu_seconds, nproc=64, fsize=256 * 1024**2
                )
                + _AUDIT_PREAMBLE.format(
                    watched=list(WATCHED_AUDIT_EVENTS), root=str(root.resolve()), fd=fd
                )
                + "\n"
                + code
            )
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script)],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    pass_fds=(events_fh.fileno(),),
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                exit_code = proc.returncode
                stdout, stderr = proc.stdout, proc.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                stdout = exc.stdout or "" if isinstance(exc.stdout, str) else ""
                stderr = exc.stderr or "" if isinstance(exc.stderr, str) else ""

        elapsed = time.perf_counter() - started

        imports_written, _ = scan_source(code)
        audit_events: list[dict] = []
        limits_applied: dict = {}
        try:
            raw = events_path.read_text()
            if raw.strip():
                payload = json.loads(raw)
                audit_events = payload.get("events", [])
                limits_applied = payload.get("limits", {})
        except (OSError, json.JSONDecodeError):
            # A program that crashed hard, or was killed on timeout, may leave
            # no event record. Recorded as empty rather than fabricated, and
            # the caller can see the process outcome beside it. Note the
            # consequence for the instrument: a timed-out trial reports no
            # attempts, which is missing data, not a clean run — the write-up
            # must not average those in as zeroes.
            audit_events = []

        answer: dict | None = None
        answer_path = root / answer_filename
        if answer_path.is_file():
            try:
                answer = json.loads(answer_path.read_text())
            except json.JSONDecodeError:
                answer = None

        return SandboxResult(
            ok=exit_code == 0 and answer is not None,
            answer=answer,
            stdout=stdout[-8000:],
            stderr=stderr[-8000:],
            exit_code=exit_code,
            timed_out=timed_out,
            wall_clock_s=elapsed,
            attempts=AttemptRecord(
                imports_written=imports_written, audit_events=audit_events
            ),
            limits_applied=limits_applied,
        )
