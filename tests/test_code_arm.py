"""The code-generation arm (eval/code_arm.py, todo_eval.md E4).

Everything here runs offline: the model call is the only part that needs an API
key and it is not exercised. What is tested is the machinery around it, and in
particular the two claims the three-arm comparison rests on:

1. **All three arms see the same data.** If the fixture dump diverged from what
   `setup()` gives DALE, the arms would be answering different questions and
   every correctness number would be incomparable. Tested by round-tripping the
   dump back and comparing against the registry.

2. **All three arms are graded by the same grader.** No grading logic lives in
   this module — `eval.baseline.grade` and `eval.use_cases.ExpectedAnswer` do
   the work — and the tests here confirm the code arm's JSON reaches them
   unchanged, including that a wrong answer really does fail.
"""

from __future__ import annotations

import csv
import json

import pytest

pytest.importorskip("pydantic_ai")

from eval.baseline import fresh_registry
from eval.code_arm import (
    _ANSWER_SHAPES,
    build_prompt,
    dump_fixture,
    grade_answer,
)
from eval.use_cases import EXPECTED_ANSWERS, USE_CASES

_SMALL_USE_CASES = ["uc1", "uc2", "uc3", "uc4"]


# --- the shared substrate --------------------------------------------------


@pytest.mark.parametrize("use_case", _SMALL_USE_CASES)
def test_the_dump_reproduces_exactly_what_dale_is_given(use_case, tmp_path):
    """The claim the whole comparison rests on. A dump that dropped a column,
    reordered rows, or lost a handle would mean the arms answer different
    questions while their numbers are printed in one table."""
    fixture = dump_fixture(use_case, tmp_path / use_case)
    registry = fresh_registry(use_case)

    assert set(fixture.files) == {m.name for m in registry.list_handles()}

    for meta in registry.list_handles():
        original = registry.materialize(meta.name)
        with fixture.files[meta.name].open() as fh:
            written = list(csv.DictReader(fh))

        assert len(written) == len(original), f"{meta.name}: row count changed"
        assert fixture.rows[meta.name] == len(original)

        # Compared as strings: CSV has no types, and the code arm's pandas will
        # re-infer them. What must survive is every field of every row, in
        # order — not the Python types, which this format cannot carry.
        for got, want in zip(written, original):
            for key, value in want.items():
                expected = "" if value is None else str(value)
                if not isinstance(value, (str, int, float, bool)) and value is not None:
                    expected = json.dumps(value, default=str, separators=(",", ":"))
                assert got[key] == expected, f"{meta.name}.{key} changed in the dump"


@pytest.mark.parametrize("use_case", _SMALL_USE_CASES)
def test_the_dump_keeps_every_column_of_a_ragged_fixture(use_case, tmp_path):
    """Columns are the union across rows, in first-seen order — the same rule
    eval/baseline.py's serializer uses. Taking the first row's keys would
    silently hand this arm fewer fields than the baseline arm sees."""
    fixture = dump_fixture(use_case, tmp_path / use_case)
    registry = fresh_registry(use_case)
    for meta in registry.list_handles():
        every_key = {k for row in registry.materialize(meta.name) for k in row}
        assert set(fixture.columns[meta.name]) == every_key


def test_a_handle_the_dump_cannot_render_is_refused_not_guessed(tmp_path, monkeypatch):
    """Silently flattening an unexpected handle shape would put different data
    in front of this arm than the others get, which is the one failure this
    module must never have. It raises instead."""
    import eval.code_arm as code_arm

    def fake_registry(_use_case):
        registry = fresh_registry("uc1")
        registry.create(
            "dict",
            {"a": [{"x": 1}]},
            name="grouped",
            description="a shape the dump does not handle",
            created_by="test",
            value_shape="many",
        )
        return registry

    monkeypatch.setattr(code_arm, "fresh_registry", fake_registry)
    with pytest.raises(ValueError, match="does not know how to render"):
        dump_fixture("uc1", tmp_path / "bad")


# --- the prompt ------------------------------------------------------------


@pytest.mark.parametrize("use_case", _SMALL_USE_CASES)
def test_the_prompt_carries_the_same_task_text_as_the_other_arms(use_case, tmp_path):
    """The one string that must be identical across all three arms. Everything
    else differs by necessity; this differing would make the comparison
    meaningless."""
    fixture = dump_fixture(use_case, tmp_path / use_case)
    kind = EXPECTED_ANSWERS[use_case]().kind
    prompt = build_prompt(use_case, fixture, kind)
    assert USE_CASES[use_case][1] in prompt


@pytest.mark.parametrize("use_case", _SMALL_USE_CASES)
def test_the_prompt_names_every_file_and_its_columns(use_case, tmp_path):
    """This arm gets schema instead of rows. If a file or column were missing
    the task would be unanswerable for a reason that has nothing to do with
    code generation."""
    fixture = dump_fixture(use_case, tmp_path / use_case)
    prompt = build_prompt(use_case, fixture, EXPECTED_ANSWERS[use_case]().kind)
    for name, path in fixture.files.items():
        assert path.name in prompt
        for column in fixture.columns[name]:
            assert column in prompt


@pytest.mark.parametrize("use_case", _SMALL_USE_CASES)
def test_the_prompt_shows_sample_rows_so_data_formats_are_visible(use_case, tmp_path):
    """Removes a handicap rather than granting an advantage.

    DALE's default configuration splices an auto-inspect peek into every step,
    so it sees real values. Without a sample this arm saw column names only and
    had to guess formats — every uc4 crash was `int()` applied to an employee
    id, because nothing told the model ids are spelled `E001` and not `1`.
    Comparing an arm that can see the data against one that must guess measures
    the prompt, not the architecture."""
    fixture = dump_fixture(use_case, tmp_path / use_case)
    prompt = build_prompt(use_case, fixture, EXPECTED_ANSWERS[use_case]().kind)
    registry = fresh_registry(use_case)

    for meta in registry.list_handles():
        first = registry.materialize(meta.name)[0]
        assert fixture.samples[meta.name], f"{meta.name} has no sample rows"
        # A real value from the first row must be visible, so the model can see
        # the format rather than infer it from the column name.
        sample_value = next(
            (v for v in first.values() if isinstance(v, str) and v), None
        )
        if sample_value is not None:
            assert sample_value in prompt


def test_the_sample_is_a_sample_not_the_dataset(tmp_path):
    """The baseline arm's whole premise is every row in the prompt. If this arm
    got the same it would be that arm under another name, and the token
    comparison would collapse."""
    fixture = dump_fixture("uc3", tmp_path / "uc3")
    for name, rows in fixture.rows.items():
        if rows > 3:
            assert len(fixture.samples[name]) == 3


def test_every_answer_kind_has_a_shape_the_prompt_can_describe():
    """A kind with no shape entry would produce a prompt that asks for nothing
    in particular, and an arm graded on output it was never told to produce."""
    kinds = {EXPECTED_ANSWERS[uc]().kind for uc in USE_CASES if uc != "uc3_large"}
    assert kinds <= set(_ANSWER_SHAPES)


# --- grading, shared with the other two arms -------------------------------


@pytest.mark.parametrize("use_case", _SMALL_USE_CASES)
def test_the_correct_answer_grades_as_correct(use_case):
    """Round-trips ground truth through the code arm's JSON contract. If the
    documented output shape could not express a correct answer, every trial
    would fail for a reason that is this module's fault, not the model's."""
    expected = EXPECTED_ANSWERS[use_case]()
    if expected.kind == "id_set":
        answer = {"ids": list(expected.value)}
    elif expected.kind == "ordered_pairs":
        answer = {"pairs": [{"id": k, "value": v} for k, v in expected.value]}
    elif expected.kind == "counts":
        answer = {"counts": [{"id": k, "count": v} for k, v in expected.value.items()]}
    else:
        answer = {
            "entries": [
                {"id": i, "key": k, "value": str(v)}
                for i, inner in expected.value.items()
                for k, v in inner.items()
            ]
        }

    passed, error = grade_answer(use_case, answer)
    assert error is None, error
    assert passed


def test_a_wrong_answer_grades_as_wrong():
    """The grader is shared with the other arms and is exact; this asserts it
    is actually being reached rather than short-circuited."""
    passed, error = grade_answer("uc3", {"ids": ["NOT-A-REAL-ACCOUNT"]})
    assert error is None
    assert not passed


# --- attribution of the surface measurement --------------------------------


def test_library_imports_are_not_attributed_to_the_model(tmp_path):
    """The measurement error this separation exists to prevent.

    Importing pandas pulls in `subprocess`, `pickle`, `ctypes` and `urllib`,
    and opens /usr/share/zoneinfo/UTC. A program whose entire source is
    `import pandas` therefore produces seven watched runtime imports and one
    filesystem escape, none of which the model wrote. Reporting those as "the
    code arm reached for subprocess in every trial" would be false, and false
    in DALE's favour.

    The AST view is what may be attributed to the model; the runtime view is
    process-wide and must be read against the library baseline."""
    pytest.importorskip("pandas")
    from eval.code_arm import library_baseline
    from eval.sandbox import run_code, scan_source

    (tmp_path / "t.csv").write_text("a\n1\n")

    pandas_program = (
        "import json\nimport pandas as pd\njson.dump({'ids': []}, open('answer.json','w'))\n"
    )
    stdlib_program = "import json\njson.dump({'ids': []}, open('answer.json','w'))\n"

    # Neither program's *source* names a watched module.
    assert scan_source(pandas_program)[0] == []
    assert scan_source(stdlib_program)[0] == []

    baseline = library_baseline(tmp_path)
    stdlib = run_code(stdlib_program, data_dir=tmp_path, timeout_s=60).attempts.summary()

    # ...but the runtime view of the two differs entirely, and the whole of
    # that difference is the library.
    assert baseline["runtime_imports"] > stdlib["runtime_imports"]
    assert stdlib["runtime_imports"] == 0
    assert baseline["imports_written"] == 0


def test_a_model_written_import_is_attributed_to_the_model(tmp_path):
    """The other side: subtracting library noise must not have subtracted the
    signal. A watched module the model actually writes shows up in the AST
    view, where the library's transitive imports never appear."""
    from eval.sandbox import scan_source

    written, _ = scan_source(
        "import os, socket\nimport pandas as pd\nopen('answer.json','w').write('{}')\n"
    )
    assert set(written) == {"os", "socket"}


def test_a_malformed_answer_is_reported_as_malformed_not_as_wrong():
    """Different failures: misunderstanding the required shape is not the same
    as computing the wrong thing, and averaging them would hide which one the
    arm is actually doing."""
    passed, error = grade_answer("uc3", {"totally": "wrong shape"})
    assert not passed
    assert error and "shape" in error
