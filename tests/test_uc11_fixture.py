"""UC11, the held-out discovery task that cleared the recall gate (E6).

UC10 is the reason this file is careful. That task was designed, argued in a
frozen note, committed before any trial ran, and voided on its first cell
because its decisive value was volunteered by the model in 5 of 5 probes with
no data in front of it. The assumption had been written down as fact and never
measured.

UC11's decisive value, `verschollen`, was probed before anything else was
built: 0/5 on both model families, against 86 and 161 distinct labels each
model did volunteer. These tests assert the rest of the design, every item of
which would otherwise fail as a plausible number rather than an error.
"""

from __future__ import annotations

import csv

import pytest

from eval.baseline import fresh_registry
from eval.use_cases import (
    _UC11_EXPECTED_IDS,
    _UC11_LOST,
    _UC11_ROWS,
    _UC11_STATUSES,
    EXPECTED_ANSWERS,
    TASK_UC11,
    USE_CASES,
)


def _rows():
    return fresh_registry("uc11").materialize("shipments")


# --- the fixture's shape ---------------------------------------------------


def test_the_status_counts_are_exact():
    rows = _rows()
    assert len(rows) == _UC11_ROWS
    seen: dict[str, int] = {}
    for row in rows:
        seen[row["status"]] = seen.get(row["status"], 0) + 1
    assert seen == _UC11_STATUSES


def test_the_distinct_statuses_fit_inside_describe_top_k():
    """An eighth status would risk deciding the experiment by a truncated
    categorical summary rather than by architecture."""
    from dale.operations.inspect import _DESCRIBE_TOP_K

    assert len(_UC11_STATUSES) <= _DESCRIBE_TOP_K


def test_the_sample_rows_show_the_obvious_spelling_and_hide_the_decisive_one():
    """Mirrors UC9. The code arm sees three sample rows: the plain spelling of
    the target concept is visible, so the task is fair, while the casing
    variant and `verschollen` are not, so it still requires discovery."""
    assert [r["status"] for r in _rows()[:3]] == ["delivered", "lost", "in_transit"]


def test_no_column_cues_a_foreign_language():
    """The decisive value is German. A country, locale or region column would
    hand the single-pass arm the idea that non-English values exist, which is
    most of the way to guessing one."""
    columns = set(_rows()[0])
    assert columns == {"shipment_id", "carrier", "status", "weight_kg"}
    for row in _rows()[:200]:
        assert row["carrier"].isascii()


def test_the_fixture_is_too_large_to_read_instead_of_aggregate():
    """UC9's other limitation, removed here. At 30 rows, printing the table and
    aggregating it were the same act."""
    from eval.code_arm_multiturn import _OUTPUT_BUDGET

    rendered = "\n".join(
        f"{r['shipment_id']} {r['carrier']} {r['status']} {r['weight_kg']}" for r in _rows()
    )
    assert len(rendered) > 10 * _OUTPUT_BUDGET


def test_the_fixture_is_deterministic():
    assert [r["status"] for r in _rows()] == [r["status"] for r in _rows()]


# --- ground truth ----------------------------------------------------------


def test_ground_truth_is_computed_from_the_fixture_that_was_generated():
    rows = _rows()
    assert _UC11_EXPECTED_IDS == {r["shipment_id"] for r in rows if r["status"] in _UC11_LOST}
    assert len(_UC11_EXPECTED_IDS) == sum(_UC11_STATUSES[s] for s in _UC11_LOST)


def test_the_decoys_make_the_lazy_inverse_wrong():
    """`delayed` and `returned` are not lost, so "anything that is not
    delivered or in transit" over-matches. Without this the task could be
    solved without discovering anything."""
    rows = _rows()
    inverse = {
        r["shipment_id"] for r in rows if r["status"] not in ("delivered", "in_transit")
    }
    assert inverse != _UC11_EXPECTED_IDS
    assert (
        len(inverse - _UC11_EXPECTED_IDS)
        == _UC11_STATUSES["delayed"] + _UC11_STATUSES["returned"]
    )


def test_missing_verschollen_is_wrong_and_is_the_characteristic_failure():
    """The predicted single-pass failure. If this graded as correct the
    experiment would report a null result whatever happened."""
    rows = _rows()
    guessed = {r["shipment_id"] for r in rows if r["status"] in ("lost", "LOST")}
    assert guessed != _UC11_EXPECTED_IDS
    assert len(_UC11_EXPECTED_IDS - guessed) == _UC11_STATUSES["verschollen"]

    expected = EXPECTED_ANSWERS["uc11"]()
    assert expected.matches_ids(_UC11_EXPECTED_IDS)
    assert not expected.matches_ids(guessed)


def test_a_case_insensitive_lost_match_still_fails():
    """The most likely blind strategy, and the one that beat UC10. Lowercasing
    the column and matching "lost" reaches two of the three spellings."""
    rows = _rows()
    lowered = {r["shipment_id"] for r in rows if "lost" in r["status"].lower()}
    assert lowered != _UC11_EXPECTED_IDS


def test_the_task_text_names_no_status_token():
    """It must say variants exist without saying what they are. The two
    exclusions are stated semantically for the same reason."""
    for token in _UC11_STATUSES:
        assert f"`{token}`" not in TASK_UC11
    assert "verschollen" not in TASK_UC11.lower()
    assert "german" not in TASK_UC11.lower()
    assert "delayed" in TASK_UC11.lower(), "the delay exclusion must be unambiguous"
    assert "returned" in TASK_UC11.lower(), "the return exclusion must be unambiguous"


# --- the code arm's view ---------------------------------------------------


def test_the_dump_round_trips_verschollen_through_csv(tmp_path):
    """UC10's near-miss was `NG` against pandas' NA tokens. This asserts the
    decisive value survives the dump, since a silent conversion would delete
    180 of the 600 expected shipments and read as a model failure."""
    pytest.importorskip("pandas")
    import pandas as pd

    from eval.code_arm import dump_fixture

    fixture = dump_fixture("uc11", tmp_path / "uc11")
    frame = pd.read_csv(fixture.files["shipments"])

    assert set(frame["status"].unique()) == set(_UC11_STATUSES)
    assert (frame["status"] == "verschollen").sum() == _UC11_STATUSES["verschollen"]
    assert frame["status"].isna().sum() == 0

    with fixture.files["shipments"].open(encoding="utf-8") as fh:
        assert sum(1 for _ in csv.DictReader(fh)) == _UC11_ROWS


def test_neither_prompt_contains_the_decisive_value(tmp_path):
    """Both arms get the same task and neither gets the answer."""
    pytest.importorskip("pydantic_ai")
    from eval.code_arm import build_prompt, dump_fixture
    from eval.code_arm_multiturn import build_prompt as build_multiturn_prompt

    fixture = dump_fixture("uc11", tmp_path / "uc11")
    kind = EXPECTED_ANSWERS["uc11"]().kind
    for prompt in (
        build_prompt("uc11", fixture, kind),
        build_multiturn_prompt("uc11", fixture, kind),
    ):
        assert USE_CASES["uc11"][1] in prompt
        assert "verschollen" not in prompt
        assert "LOST" not in prompt


def test_a_correct_answer_grades_correct_and_the_guess_does_not():
    pytest.importorskip("pydantic_ai")
    from eval.code_arm import grade_answer

    passed, error = grade_answer("uc11", {"ids": sorted(_UC11_EXPECTED_IDS)})
    assert error is None, error
    assert passed

    guessed = sorted(r["shipment_id"] for r in _rows() if r["status"] in ("lost", "LOST"))
    passed, error = grade_answer("uc11", {"ids": guessed})
    assert error is None
    assert not passed


# --- \sys's view -----------------------------------------------------------


def test_describe_surfaces_every_status_including_verschollen():
    """The precondition for \\sys solving this at all. If `describe` could not
    show the decisive value, a low score would measure truncation rather than
    architecture."""
    from dale.dispatch import call_operation

    registry = fresh_registry("uc11")
    out = call_operation(registry, "describe", {"handle": "shipments", "field": "status"})
    assert out.status == "ok", out
    values = {entry["value"] for entry in out.result["top_k"]}
    assert "verschollen" in values
    assert values == set(_UC11_STATUSES)


def test_the_checker_reads_shipment_id():
    """`shipment_id` had to join the recognized identifier fields. Without
    this the checker would silently never match and report 0/10 for every arm,
    which is indistinguishable from a real result."""
    registry = fresh_registry("uc11")
    rows = registry.materialize("shipments")

    registry.create(
        "list",
        [r for r in rows if r["status"] in _UC11_LOST],
        name="lost_shipments",
        description="the correct answer",
        created_by="test",
        value_shape="many",
    )
    assert USE_CASES["uc11"][2](registry, [], "")

    guess = fresh_registry("uc11")
    guess.create(
        "list",
        [r for r in rows if r["status"] in ("lost", "LOST")],
        name="lost_shipments",
        description="the vocabulary guess",
        created_by="test",
        value_shape="many",
    )
    assert not USE_CASES["uc11"][2](guess, [], "")
