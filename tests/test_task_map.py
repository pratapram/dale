"""The DABench task map's keyword rules and bucketing (eval/dabench/task_map.py).

Uses hand-written Task records, not the benchmark files, which are gitignored.
"""

from __future__ import annotations

from eval.dabench.source import Task
from eval.dabench.task_map import bucket_of, needs_of


def _task(question: str, constraints: str = "") -> Task:
    return Task(
        id=1,
        question=question,
        constraints=constraints,
        answer_format="",
        file_name="t.csv",
        level="easy",
        concepts=(),
        answers=(("x", "1"),),
    )


def _bucket(question: str, constraints: str = "") -> tuple[str, str]:
    return bucket_of(needs_of(_task(question, constraints)))


def test_a_plain_mean_should_pass():
    assert _bucket("Calculate the mean fare paid by the passengers.") == ("should-pass", "")


def test_a_p_value_in_the_constraints_blocks_a_correlation_question():
    """DABench's correlation questions usually ask for significance in the
    constraints; the earlier missing need is the one reported."""
    assert _bucket(
        "Calculate the correlation between A and B.",
        "Assess the significance with a two-tailed test and report the p-value.",
    ) == ("blocked", "hypothesis test")


def test_missing_beats_expensive():
    assert _bucket("Remove outliers by z-score, then fit a linear regression.") == (
        "blocked",
        "machine learning",
    )


def test_an_outlier_question_is_expensive_not_blocked():
    assert _bucket("How many outliers does the column have using the z-score?") == (
        "expensive",
        "z-score/IQR outliers",
    )


def test_the_three_misreadings_found_by_hand_are_now_blocked():
    assert _bucket("Calculate the percentage change in Close from the previous day.")[0] == (
        "blocked"
    )
    assert _bucket("Create Title by extracting the title from the Name column.")[1] == (
        "string ops"
    )
    assert _bucket("Which column(s) contain missing values?")[1] == "column names"


def test_no_rule_matched_is_unclear():
    assert _bucket("Describe the data.") == ("unclear", "")
