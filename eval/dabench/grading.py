"""Grading a DABench answer against the official label.

A separate module from `eval/use_cases.py` on purpose. That file's four
`ExpectedAnswer` kinds are frozen ground truth for the paper's other
experiments, and widening them to fit a benchmark with a different answer
contract would put those results at risk for no gain here.

The comparison rules, all deliberately strict:

- **Precision comes from the label**, not from the prose. DABench states it in
  words ("rounded to two decimal places") and writes it in the label ("34.65"),
  and the label is the thing being compared against.
- **Rounding is Python's `round`**, which is banker's rounding, the same rule
  `numpy.round` follows. The labels came from a pandas/numpy reference
  implementation, so any other rounding rule would manufacture disagreements at
  the .5 boundary.
- **A missing or extra field fails.** The design document says so, and it
  matters: a task with four answers that returns three is not 75% correct, it
  is an unusable answer.
- **Strings normalize whitespace and case only.** No stemming, no synonyms, no
  fuzzy matching. "Switzerland" is the answer or it is not.

A `blocked` result is graded neither correct nor incorrect. It is its own
outcome, because a model declining a task the catalog genuinely cannot express
is the system working, and scoring it as a wrong answer would hide exactly the
signal this evaluation is trying to read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from eval.dabench.source import Task

#: DABench states each answer's shape as `@field_name[value]`, and that text is
#: part of the question we pass through verbatim. Models therefore sometimes
#: answer *in* that notation, which is the benchmark's own convention and which
#: the official harness parses. Not accepting it here scored a run wrong that
#: had the right value by the right route: task 427 answered
#: `@null_entries_count[101]` against a label of `101`, in one correct
#: operation call. That was a grader defect, and it is recorded in this run's
#: provenance with the before/after the design document requires.
_NOTATION = re.compile(r"^@\s*[A-Za-z0-9_ .%-]+\s*\[(?P<value>.*)\]\s*$", re.DOTALL)


@dataclass(frozen=True)
class FieldGrade:
    field: str
    expected: str
    given: str | None
    correct: bool
    reason: str


@dataclass(frozen=True)
class Grade:
    task_id: int
    outcome: str
    fields: tuple[FieldGrade, ...]

    @property
    def correct(self) -> bool:
        return self.outcome == "correct"


def parse_number(text: str) -> tuple[float, int] | None:
    """`("36.45")` -> `(36.45, 2)`. Returns None when the text is not a number.

    Thousands separators and a trailing percent sign are tolerated because
    models write them and the benchmark does not forbid them; the *value* is
    what is being graded, not its typography. A percent sign is stripped rather
    than divided by 100, since the label for a percentage answer is already in
    percentage units.
    """
    cleaned = text.strip().replace(",", "").rstrip("%").strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    decimals = len(cleaned.split(".")[1]) if "." in cleaned else 0
    return value, decimals


def strip_answer_notation(text: str) -> tuple[str, bool]:
    """`"@mean_fare[34.65]"` -> `("34.65", True)`; anything else is returned as is.

    Only a *whole* value in the benchmark's notation is unwrapped, anchored at
    both ends, so a value that merely contains a bracket is left alone.
    """
    match = _NOTATION.match(text.strip())
    if match is None:
        return text, False
    return match.group("value").strip(), True


def compare(expected: str, given: str | None) -> tuple[bool, str]:
    if given is None:
        return False, "no value given"

    given, unwrapped = strip_answer_notation(str(given))
    suffix = " (unwrapped @field[...] notation)" if unwrapped else ""

    target = parse_number(expected)
    if target is None:
        same = " ".join(str(given).split()).casefold() == " ".join(expected.split()).casefold()
        return same, ("string match" if same else "string mismatch") + suffix

    value, decimals = target
    supplied = parse_number(str(given))
    if supplied is None:
        return False, f"expected a number, got {given!r}{suffix}"

    if abs(round(supplied[0], decimals) - round(value, decimals)) < 1e-9:
        return True, f"numeric match at {decimals} dp{suffix}"
    return False, f"numeric mismatch at {decimals} dp: {supplied[0]} vs {value}{suffix}"


def grade(
    task: Task,
    answers: dict[str, str | None],
    *,
    status: str = "ok",
    blocked_code: str | None = None,
) -> Grade:
    """Grade one task's answer.

    `outcome` is one of `correct`, `wrong`, `incomplete`, `declined`, or
    `extra-fields`. They are kept apart rather than collapsed into a boolean
    because they mean different things about the catalog: `declined` is the
    agent reporting its own reach, `incomplete` is a partial pipeline, and
    `wrong` is an answer that was produced and is not right.
    """
    if status == "blocked":
        return Grade(
            task_id=task.id,
            outcome="declined",
            fields=tuple(
                FieldGrade(name, label, None, False, f"declined: {blocked_code or 'no code'}")
                for name, label in task.answers
            ),
        )

    official = dict(task.answers)
    if unexpected := set(answers) - set(official):
        return Grade(
            task_id=task.id,
            outcome="extra-fields",
            fields=tuple(
                FieldGrade(name, official.get(name, ""), answers.get(name), False, "unexpected field")
                for name in sorted(unexpected)
            ),
        )

    grades = []
    for name, label in task.answers:
        correct, reason = compare(label, answers.get(name))
        grades.append(FieldGrade(name, label, answers.get(name), correct, reason))

    if all(g.correct for g in grades):
        outcome = "correct"
    elif any(g.given is None for g in grades):
        outcome = "incomplete"
    else:
        outcome = "wrong"

    return Grade(task_id=task.id, outcome=outcome, fields=tuple(grades))
