"""The strict arm: DALE under its real output contract, unmodified.

`eval/dabench/agent.py` runs a *weakened* DALE. It replaces the paragraph in
`src/dale/agent/prompt.py` that says "your final output must point at the real
result, never restate it" and swaps `DaleResult` for a per-task model with
free-typed string fields. That was necessary to run DABench at all — a mean from
`describe` lives in no handle — but it means the model can state a value it
computed in its own context, and any accuracy figure from that arm includes
whatever the model did in its head.

This module measures the other thing: DALE exactly as shipped. `build_agent` is
called with no `system_prompt` override, so `output_type` stays `DaleResult`
(`src/dale/agent/__init__.py:275`) and an `ok` result must carry `handle` or
`exported_to` (`usage.py:82`). The answer is then read **host-side** out of the
registry. The model never states a value, so there is nothing for it to have
computed.

The gap between the two arms is the quantity worth reporting: how much of
DALE's benchmark performance depends on being allowed to state values rather
than point at them.

## The grading rule, frozen before the run

Reading an answer out of a handle needs a rule, and a rule invented after seeing
results is not a rule. An answer counts as delivered by exactly two routes:

- **named-field.** Some field of the handle's records is named (after
  normalization) like the benchmark's answer field, and its value matches.
  Requires the records to agree on it, so a 900-row handle cannot supply an
  answer by accident.
- **row-count.** The expected answer is a non-negative integer and the handle's
  row count equals it. This is how a "how many X" question is answered in DALE
  with no arithmetic at all.

Both are the model saying where the answer is.

There is a third case that is **not** counted as correct: the handle holds a
single record, one of whose fields matches the expected value, but nothing
names it as the answer. That is the grader searching rather than the model
telling, so it gets its own outcome, `unlabelled-answer`, and counts as
incorrect.

An earlier version of this module scored that case correct under a third tier.
It was dropped: the whole point of the strict arm is that the model, not the
grader, identifies the answer, and a rule that goes looking gives that back.
Three tasks were affected, task 114 among them, and the reason it fails is
itself a finding — see below.

Nothing reads `note`. It is free text, and grading free text is the practice
this whole evaluation is arranged to avoid.

## Why `unlabelled-answer` is a finding, not a technicality

Task 114 asks which country has the highest happiness score. DALE does exactly
the right thing: `describe` for the maximum, `filter_where` to that value, one
record left, Switzerland. The pipeline is correct and the answer is sitting in
the handle. It fails because the record's field is `Country` while the
benchmark's answer field is `country_with_highest_score`.

The catalog has no rename and no projection operation, so the model cannot
label its answer even when it wants to. That is the same family of limit as the
single-pointer one below, and it is a property of the action space rather than
of the grading.

## The structural limit this arm will expose

`DaleResult` carries **one** handle. A task with several answer fields
(DABench has 204 such fields beyond the first across its 257 tasks) needs them
all reachable from that single pointer. Where the values are computed scalars
there is no operation that puts them in a record at all, so those tasks are not
answerable under the real contract. That is not a harness limitation to work
around; it is the finding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from eval.dabench.grading import parse_number
from eval.dabench.source import Task

#: Appended to every task, identical for all 257. It tells the model where to
#: leave the answer, which is the invoker's job in every DALE use case
#: (`eval/use_cases.py`'s task constants do the same). It says nothing about
#: *how* to compute anything, so it is not a task-specific hint.
DELIVERABLE = (
    "Leave the answer in a handle and point your final output at it.\n"
    "- If the answer is a count of records, the handle should contain exactly "
    "the records being counted; its size is the answer.\n"
    "- If the answer is one or more values, the handle should contain the "
    "record or records carrying them, with the fields named as the question "
    "names them where you can.\n"
    "If the operations available cannot produce the answer, set status to "
    "'blocked' rather than describing it in prose."
)


#: The two routes that count as the model delivering an answer.
ROUTES = ("named-field", "row-count")


@dataclass(frozen=True)
class FieldVerdict:
    field: str
    expected: str
    #: "named-field" or "row-count" when delivered, else None.
    route: str | None
    found: Any = None
    #: Set when the value was present in a single-record handle but nothing
    #: identified it as the answer. Not correct; see the module docstring.
    unlabelled: Any = None

    @property
    def correct(self) -> bool:
        return self.route is not None


@dataclass(frozen=True)
class StrictGrade:
    task_id: int
    outcome: str
    fields: tuple[FieldVerdict, ...]

    @property
    def routes_used(self) -> set[str]:
        return {f.route for f in self.fields if f.route}


def _normalize(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", name.lower())


def _values_agree(records: list[dict], field: str) -> tuple[bool, Any]:
    seen = {r.get(field) for r in records if isinstance(r, dict)}
    if len(seen) != 1:
        return False, None
    return True, next(iter(seen))


def _matches(candidate: Any, expected: str) -> bool:
    target = parse_number(expected)
    if target is None:
        return candidate is not None and str(candidate).strip().casefold() == expected.strip().casefold()
    if isinstance(candidate, bool) or not isinstance(candidate, (int, float)):
        supplied = parse_number(str(candidate)) if candidate is not None else None
        if supplied is None:
            return False
        value = supplied[0]
    else:
        value = float(candidate)
    if value != value:  # NaN
        return False
    return abs(round(value, target[1]) - round(target[0], target[1])) < 1e-9


def grade_strict(
    task: Task,
    registry: Any,
    handle_name: str | None,
    *,
    status: str = "ok",
    blocked_code: str | None = None,
) -> StrictGrade:
    if status == "blocked":
        return StrictGrade(
            task.id,
            "declined",
            tuple(FieldVerdict(n, v, None) for n, v in task.answers),
        )
    if not handle_name:
        return StrictGrade(
            task.id,
            "no-handle",
            tuple(FieldVerdict(n, v, None) for n, v in task.answers),
        )

    try:
        meta = registry.meta(handle_name)
        value = registry.get(handle_name)
    except Exception:  # noqa: BLE001 - a dangling pointer is a failed answer
        return StrictGrade(
            task.id,
            "bad-handle",
            tuple(FieldVerdict(n, v, None) for n, v in task.answers),
        )

    records = value if isinstance(value, list) else []
    if isinstance(value, dict):
        records = [r for bucket in value.values() for r in (bucket if isinstance(bucket, list) else [bucket])]
    records = [r for r in records if isinstance(r, dict)]

    by_normalized: dict[str, str] = {}
    for record in records[:1] or records:
        for key in record:
            by_normalized.setdefault(_normalize(key), key)

    verdicts = []
    for name, expected in task.answers:
        verdicts.append(_grade_field(name, expected, meta, records, by_normalized))

    if all(v.correct for v in verdicts):
        outcome = "correct"
    elif all(v.correct or v.unlabelled is not None for v in verdicts):
        # Every answer is present in the handle, and nothing says which field
        # it is. Incorrect, but for a reason worth keeping distinct from a
        # pipeline that produced the wrong number.
        outcome = "unlabelled-answer"
    else:
        outcome = "wrong"
    return StrictGrade(task.id, outcome, tuple(verdicts))


def _grade_field(
    name: str, expected: str, meta: Any, records: list[dict], by_normalized: dict[str, str]
) -> FieldVerdict:
    # named-field — a field named like the answer, agreed across the records.
    key = by_normalized.get(_normalize(name))
    if key is not None:
        agreed, found = _values_agree(records, key)
        if agreed and _matches(found, expected):
            return FieldVerdict(name, expected, "named-field", found)

    # row-count — the handle's size is the count being asked for.
    target = parse_number(expected)
    if target is not None and target[1] == 0 and float(target[0]).is_integer():
        if meta.size == int(target[0]):
            return FieldVerdict(name, expected, "row-count", meta.size)

    # Present but unlabelled. Recorded, never counted correct.
    if len(records) == 1:
        for _, candidate in records[0].items():
            if _matches(candidate, expected):
                return FieldVerdict(name, expected, None, None, unlabelled=candidate)

    return FieldVerdict(name, expected, None)
