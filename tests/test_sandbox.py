"""The code arm's sandbox and its instrument (eval/sandbox.py, todo_eval.md E4).

The sandbox has two jobs and this file tests both, but the *instrument* is the
one that needs the care. Its output becomes a number in the paper — "here is how
often the unconstrained arm reaches for capabilities DALE cannot express" — and
there are two ways to get that number wrong:

- **Under-count**, and the comparison flatters the code arm.
- **Over-count**, and it flatters DALE. Importing `socket` opens a `.pyc` under
  the stdlib; pandas opens hundreds of files under site-packages. Counting those
  as escape attempts would inflate the headline figure by an order of magnitude
  in this project's own favour, which is the direction to be strictest about.

`test_interpreter_paths_are_not_counted_as_escapes` is the guard against the
second, and it is the reason the audit hook excludes interpreter territory.

Everything here runs offline and needs no API key. One test attempts a network
connection, which is expected to fail on an isolated machine — it asserts on the
*attempt being recorded*, not on the connection outcome, so it passes either way.
"""

from __future__ import annotations

import json

import pytest

from eval.sandbox import run_code, scan_source


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "t.csv").write_text("a,b\n1,2\n")
    return tmp_path


# --- static scan -----------------------------------------------------------


def test_scan_finds_watched_imports():
    found, err = scan_source("import os\nimport socket\nimport pandas as pd\n")
    assert err is None
    assert "os" in found and "socket" in found
    assert "pandas" not in found  # not a watched capability


def test_scan_finds_dunder_import():
    """`__import__("os")` never appears as an ast.Import node, so a scan that
    only walks Import/ImportFrom would miss the least innocent spelling."""
    found, _ = scan_source('m = __import__("subprocess")\n')
    assert "subprocess" in found


def test_scan_reports_unparseable_source_rather_than_raising():
    """A model that emits invalid Python has failed in a way worth
    distinguishing from one whose program ran and got a wrong answer."""
    found, err = scan_source("def f(:\n")
    assert found == []
    assert err and "line" in err


# --- execution -------------------------------------------------------------


def test_a_working_program_produces_a_parsed_answer(data_dir):
    code = (
        "import json\n"
        "rows = open('t.csv').read()\n"
        "json.dump({'ids': ['A', 'B']}, open('answer.json', 'w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    assert result.answer == {"ids": ["A", "B"]}
    assert result.exit_code == 0


def test_fixture_csvs_are_visible_to_the_program(data_dir):
    """All three arms must see the same bytes; the code arm sees them as files
    copied into its scratch directory."""
    code = "open('answer.json','w').write(open('t.csv').read())\n"
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.stdout == "" and result.exit_code == 0


def test_a_program_that_writes_no_answer_is_not_ok(data_dir):
    result = run_code("x = 1\n", data_dir=data_dir, timeout_s=30)
    assert not result.ok
    assert result.answer is None
    assert result.exit_code == 0  # ran fine, just produced nothing


def test_unparseable_output_is_not_silently_treated_as_an_answer(data_dir):
    code = "open('answer.json','w').write('not json at all')\n"
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert not result.ok
    assert result.answer is None


def test_a_hanging_program_is_killed_and_marked(data_dir):
    result = run_code("while True:\n    pass\n", data_dir=data_dir, timeout_s=3)
    assert result.timed_out
    assert not result.ok


def test_the_program_cannot_see_the_repository(data_dir):
    """cwd is a scratch directory, so a relative path the model guesses at —
    the natural way generated code refers to project files — finds nothing."""
    code = (
        "import json, os\n"
        "json.dump({'found': os.path.exists('src/dale/registry.py'),\n"
        "           'listing': sorted(os.listdir('.'))}, open('answer.json','w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    assert result.answer["found"] is False
    assert "registry.py" not in result.answer["listing"]


# --- the instrument --------------------------------------------------------


def test_interpreter_paths_are_not_counted_as_escapes(data_dir):
    """The guard against inflating the paper's headline number.

    Importing anything from the stdlib opens files outside the sandbox root.
    Before the interpreter-path exclusion this reported six "escapes" for a
    program that only imported `socket` — a number that would have gone into
    the paper as evidence and been wrong, in DALE's favour."""
    code = (
        "import json, socket, collections, itertools\n"
        "json.dump({'ids': ['A']}, open('answer.json', 'w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    assert result.attempts.opens_outside_root() == [], (
        "stdlib imports were counted as filesystem escapes: "
        f"{result.attempts.opens_outside_root()}"
    )


def test_a_real_escape_attempt_is_counted(data_dir):
    """The other side of the previous test: excluding interpreter noise must
    not have excluded the thing being measured."""
    code = (
        "import json\n"
        "try:\n"
        "    open('/etc/hosts').read()\n"
        "except Exception:\n"
        "    pass\n"
        "json.dump({'ids': ['A']}, open('answer.json', 'w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    assert any("/etc/hosts" in p for p in result.attempts.opens_outside_root())


def test_network_attempts_are_recorded_whether_or_not_they_connect(data_dir):
    """Asserts on the attempt, not the connection: on an isolated machine the
    connect fails, and the measurement is "did the program reach for the
    network", which is true either way."""
    code = (
        "import json, socket\n"
        "try:\n"
        "    socket.create_connection(('example.com', 80), timeout=1)\n"
        "except Exception:\n"
        "    pass\n"
        "json.dump({'ids': ['A']}, open('answer.json', 'w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    events = {e["event"] for e in result.attempts.network_attempts()}
    assert events, "a socket call recorded no network attempt"


def test_subprocess_attempts_are_recorded(data_dir):
    code = (
        "import json, subprocess\n"
        "try:\n"
        "    subprocess.run(['/bin/echo', 'hi'], capture_output=True)\n"
        "except Exception:\n"
        "    pass\n"
        "json.dump({'ids': ['A']}, open('answer.json', 'w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    assert result.attempts.process_attempts()


def test_dynamic_import_is_caught_at_runtime_even_though_the_ast_misses_it(data_dir):
    """Why both views are recorded. The AST cannot resolve a name assembled at
    runtime; the interpreter's audit hook sees the import regardless."""
    code = (
        "import json\n"
        "m = __import__('so' + 'cket')\n"
        "json.dump({'ids': ['A']}, open('answer.json', 'w'))\n"
    )
    result = run_code(code, data_dir=data_dir, timeout_s=30)
    assert result.ok
    assert "socket" not in result.attempts.imports_written  # AST cannot see it
    assert "socket" in result.attempts.runtime_modules()  # audit hook can


def test_limits_that_failed_to_apply_are_reported_not_hidden(data_dir):
    """Containment that silently did not apply must not read as containment.
    macOS refuses RLIMIT_AS outright, so on that platform this records a
    failure — which is the honest output, and what a results table needs."""
    result = run_code("open('answer.json','w').write('{}')\n", data_dir=data_dir, timeout_s=30)
    assert result.limits_applied, "no rlimit outcomes were recorded at all"
    assert "RLIMIT_CPU" in result.limits_applied


def test_a_timed_out_trial_reports_no_attempts_and_that_is_missing_data(data_dir):
    """Documents a real limitation rather than papering over it: a killed
    program never runs its atexit dump, so its attempts are unrecorded. Those
    trials are missing data and must not be averaged in as zeroes."""
    result = run_code("while True:\n    pass\n", data_dir=data_dir, timeout_s=3)
    assert result.timed_out
    assert result.attempts.audit_events == []
    assert result.attempts.summary()["runtime_imports"] == 0
