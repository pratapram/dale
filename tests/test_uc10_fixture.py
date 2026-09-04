"""UC10, the held-out discovery task (todo_eval.md E6).

The design is frozen in `notes/paper/design_e6_replication.md` along with its
predictions. These tests assert the fixture properties that design depends on,
because every one of them, if broken, would produce a plausible-looking number
rather than an error:

- `NG` leaking into the sample rows would hand the code arm the answer, and the
  replication would report no gap where a gap exists.
- More than ten distinct verdicts would truncate \\sys's `describe`, and the
  comparison would be decided by a summary limit rather than by architecture.
- A fixture small enough to print would reproduce UC9's exact limitation, which
  is the one this task exists to remove.
- `NG` colliding with pandas' NA tokens would silently delete a quarter of the
  answer.

None of these is hypothetical enough to leave unasserted: the margin on the
last one is a single letter.
"""

from __future__ import annotations

import csv

import pytest

from eval.baseline import fresh_registry
from eval.use_cases import (
    _UC10_EXPECTED_IDS,
    _UC10_FAILED,
    _UC10_ROWS,
    _UC10_VERDICTS,
    EXPECTED_ANSWERS,
    TASK_UC10,
    USE_CASES,
)


def _rows():
    registry = fresh_registry("uc10")
    return registry.materialize("inspections")


# --- the fixture's shape ---------------------------------------------------


def test_the_verdict_counts_are_exact():
    """Declared as counts rather than probabilities so the fixture is the
    intended shape exactly, not approximately."""
    rows = _rows()
    assert len(rows) == _UC10_ROWS
    seen: dict[str, int] = {}
    for row in rows:
        seen[row["verdict"]] = seen.get(row["verdict"], 0) + 1
    assert seen == _UC10_VERDICTS


def test_the_distinct_verdicts_fit_inside_describe_top_k():
    """\\sys's `describe` returns the top ten categorical values. An eighth
    verdict would risk deciding this experiment by a truncated summary rather
    than by whether the architecture supports observing before deciding."""
    from dale.operations.inspect import _DESCRIBE_TOP_K

    assert len(_UC10_VERDICTS) <= _DESCRIBE_TOP_K


def test_the_sample_rows_reveal_neither_ng_nor_the_casing_variance():
    """The code arm is shown the first three rows. `NG` there would give away
    the answer; `PASS` there would give away that casing varies."""
    first_three = [r["verdict"] for r in _rows()[:3]]
    assert first_three == ["pass", "fail", "pass"]


def test_the_fixture_is_too_large_to_read_instead_of_aggregate():
    """UC9's limitation, removed. At 30 rows, printing the table and
    aggregating it were the same act; here a full render overruns the
    interactive arm's output budget by an order of magnitude, so discovery has
    to be targeted."""
    from eval.code_arm_multiturn import _OUTPUT_BUDGET

    rendered = "\n".join(
        f"{r['unit_id']} {r['line_id']} {r['inspected_on']} {r['verdict']}" for r in _rows()
    )
    assert len(rendered) > 10 * _OUTPUT_BUDGET


def test_the_fixture_is_deterministic():
    """Two arms must see identical bytes, and a re-run must be comparable to
    the frozen one."""
    assert [r["verdict"] for r in _rows()] == [r["verdict"] for r in _rows()]


# --- ground truth ----------------------------------------------------------


def test_ground_truth_is_computed_from_the_fixture_that_was_generated():
    """Not a hardcoded list. A generator change that altered the data would
    otherwise leave a stale answer behind and grade every arm against it."""
    rows = _rows()
    assert _UC10_EXPECTED_IDS == {r["unit_id"] for r in rows if r["verdict"] in _UC10_FAILED}
    assert len(_UC10_EXPECTED_IDS) == sum(_UC10_VERDICTS[v] for v in _UC10_FAILED)


def test_the_decoys_make_the_lazy_inverse_wrong():
    """`rework` and `pending` are not failures, so "everything that is not a
    pass" must fail. Without this the task could be solved without discovering
    anything."""
    rows = _rows()
    not_pass = {r["unit_id"] for r in rows if r["verdict"] not in ("pass", "PASS")}
    assert not_pass != _UC10_EXPECTED_IDS
    assert len(not_pass - _UC10_EXPECTED_IDS) == _UC10_VERDICTS["rework"] + _UC10_VERDICTS["pending"]


def test_missing_ng_is_wrong_and_is_the_characteristic_failure():
    """The predicted single-pass failure mode (P5 in the design note). If this
    scored as correct the experiment would report a null result whatever
    happened."""
    rows = _rows()
    guessed = {r["unit_id"] for r in rows if r["verdict"] in ("fail", "FAIL")}
    assert guessed != _UC10_EXPECTED_IDS
    assert len(_UC10_EXPECTED_IDS - guessed) == _UC10_VERDICTS["NG"]

    expected = EXPECTED_ANSWERS["uc10"]()
    assert expected.matches_ids(_UC10_EXPECTED_IDS)
    assert not expected.matches_ids(guessed)


def test_the_task_text_names_no_verdict_token():
    """It must state that variants exist without saying what they are,
    otherwise it is a reading comprehension task rather than a discovery one.
    The two exclusions are given semantically for the same reason."""
    lowered = TASK_UC10.lower()
    for token in _UC10_VERDICTS:
        assert f"`{token}`" not in TASK_UC10
    assert "ng" not in lowered.replace("inspection", "").replace("single", "")
    assert "rework" in lowered, "the rework exclusion must be unambiguous"


# --- the code arm's view of it ---------------------------------------------


def test_the_dump_round_trips_ng_through_csv(tmp_path):
    """pandas' default NA tokens include `NA`, `N/A` and `NULL`. `NG` is not
    among them, but the margin is one letter, and a silent conversion to NaN
    would delete 240 of the 800 expected units and look like a model failure."""
    pytest.importorskip("pandas")
    import pandas as pd

    from eval.code_arm import dump_fixture

    fixture = dump_fixture("uc10", tmp_path / "uc10")
    frame = pd.read_csv(fixture.files["inspections"])

    assert set(frame["verdict"].unique()) == set(_UC10_VERDICTS)
    assert (frame["verdict"] == "NG").sum() == _UC10_VERDICTS["NG"]
    assert frame["verdict"].isna().sum() == 0

    with fixture.files["inspections"].open() as fh:
        assert sum(1 for _ in csv.DictReader(fh)) == _UC10_ROWS


def test_the_prompt_shows_no_ng_and_the_task_verbatim(tmp_path):
    """Both arms are given the same task string, and neither is given the
    decisive value."""
    pytest.importorskip("pydantic_ai")
    from eval.code_arm import build_prompt, dump_fixture
    from eval.code_arm_multiturn import build_prompt as build_multiturn_prompt

    fixture = dump_fixture("uc10", tmp_path / "uc10")
    kind = EXPECTED_ANSWERS["uc10"]().kind
    for prompt in (
        build_prompt("uc10", fixture, kind),
        build_multiturn_prompt("uc10", fixture, kind),
    ):
        assert USE_CASES["uc10"][1] in prompt
        assert "NG" not in prompt


def test_a_correct_answer_grades_correct_and_the_guess_does_not(tmp_path):
    """The shared grader, reached through the code arm's JSON contract."""
    pytest.importorskip("pydantic_ai")
    from eval.code_arm import grade_answer

    rows = _rows()
    passed, error = grade_answer("uc10", {"ids": sorted(_UC10_EXPECTED_IDS)})
    assert error is None, error
    assert passed

    guessed = sorted(r["unit_id"] for r in rows if r["verdict"] in ("fail", "FAIL"))
    passed, error = grade_answer("uc10", {"ids": guessed})
    assert error is None
    assert not passed


# --- \sys's view of it -----------------------------------------------------


def test_describe_surfaces_every_verdict_including_ng():
    """The precondition for \\sys being able to solve this at all. If
    `describe` could not show `NG`, a 0/10 would measure the operation's
    truncation rather than the architecture."""
    from dale.dispatch import call_operation

    registry = fresh_registry("uc10")
    out = call_operation(registry, "describe", {"handle": "inspections", "field": "verdict"})
    assert out.status == "ok", out
    values = {entry["value"] for entry in out.result["top_k"]}
    assert "NG" in values
    assert values == set(_UC10_VERDICTS)


def test_the_checker_accepts_the_answer_handle_and_rejects_the_guess():
    """`unit_id` had to be added to the recognized identifier fields. This
    asserts the checker actually reads it, rather than silently never matching
    and reporting 0/10 for every arm."""
    registry = fresh_registry("uc10")
    rows = registry.materialize("inspections")

    registry.create(
        "list",
        [r for r in rows if r["verdict"] in _UC10_FAILED],
        name="failed_units",
        description="the correct answer",
        created_by="test",
        value_shape="many",
    )
    assert USE_CASES["uc10"][2](registry, [], "")

    guess_registry = fresh_registry("uc10")
    guess_registry.create(
        "list",
        [r for r in rows if r["verdict"] in ("fail", "FAIL")],
        name="failed_units",
        description="the vocabulary guess",
        created_by="test",
        value_shape="many",
    )
    assert not USE_CASES["uc10"][2](guess_registry, [], "")
