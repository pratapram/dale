"""Did the operations produce the answer, or did the model compute it?

This is the measurement the whole design turns on, and it is the one number a
plain accuracy score cannot give you.

DALE's claim is that computation happens host-side, inside a closed set of
operations, and that the model only chooses which operation to call. DABench
tests that claim harder than any hand-written use case does, because it asks
for quantities the catalog has no operation for. A model can still answer some
of them by getting *ingredients* from operations and finishing the arithmetic
itself, in its own context.

Task 5 is the worked example. Pearson's r has no operation. But `compute_field`
can build `x*y`, `x**2` and `y**2` as per-record fields, and `describe` returns
the mean of each, so the model can obtain all five moments legitimately and then
do the subtraction, division and square root in its head. It answered 0.21,
exactly right. Counting that as "the catalog can compute correlation" would be
false; counting it as a failure would also be false. It is a third thing, and
this module names it.

The test is mechanical and needs no judgement: **an answer value the operations
produced appears somewhere in a tool return. One the model computed does not.**
`ActionLogEntry.result` holds the full structured payload (`log.py:127`),
recorded from `output.model_dump(exclude_none=True)`, and it is the same object
handed to the model, so scanning it sees exactly what the model saw.

Two honest limits, both reported rather than hidden:

- A value can appear in a tool return *by coincidence*, especially a small
  integer or zero. So "seen" is an upper bound on operation-produced answers,
  and `strict` restricts sightings to slots that could plausibly answer the
  question (`mean`, `count`, `min`, `max`, `distinct_count`, `null_rate`, or a
  handle's size) rather than any number anywhere.
- The prompt's initial auto-inspect block is not in the action log. It contains
  a three-row `peek`, so a *string* answer could be visible there without
  appearing in any logged return. Numeric statistics cannot: that describe call
  is made with no `field`, so it returns only a field-name-to-type map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

from dale.agent.log import ActionLog

#: Payload keys whose value could actually be the answer to a question, as
#: opposed to a number that merely occurs in a payload. Used by `strict`.
_ANSWER_SLOTS = frozenset(
    {"mean", "count", "min", "max", "distinct_count", "null_rate", "size", "rows"}
)


@dataclass(frozen=True)
class Sighting:
    step: int
    operation: str
    path: str
    raw: Any

    @property
    def in_answer_slot(self) -> bool:
        return self.path.rsplit(".", 1)[-1].split("[")[0] in _ANSWER_SLOTS


def walk(payload: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Every scalar in a nested payload, with a dotted path to it."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield from walk(value, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            yield from walk(value, f"{prefix}[{index}]")
    else:
        yield prefix, payload


def _matches(candidate: Any, label: str, decimals: int) -> bool:
    if isinstance(candidate, bool) or candidate is None:
        return False
    try:
        expected = float(label)
    except ValueError:
        return str(candidate).strip().casefold() == label.strip().casefold()
    if not isinstance(candidate, (int, float)):
        return False
    if candidate != candidate:  # NaN
        return False
    try:
        return abs(round(float(candidate), decimals) - expected) < 1e-9
    except (OverflowError, ValueError):
        return False


def sightings(log: ActionLog, value: str) -> list[Sighting]:
    """Every place in the action log where this answer value appears."""
    text = value.strip().replace(",", "").rstrip("%").strip()
    decimals = len(text.split(".")[1]) if "." in text and _is_number(text) else 0

    found: list[Sighting] = []
    for entry in log.entries:
        for path, scalar in walk(entry.result):
            if _matches(scalar, text, decimals):
                found.append(Sighting(entry.step, entry.operation, path, scalar))
    return found


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class LeakVerdict:
    field: str
    value: str
    #: The value appeared in a slot that could answer the question.
    seen_strict: bool
    #: The value appeared anywhere in any tool return.
    seen_loose: bool
    routes: tuple[str, ...]

    @property
    def computed_by_model(self) -> bool:
        """No sighting anywhere means the operations never produced this number."""
        return not self.seen_loose


def classify(log: ActionLog, answers: dict[str, str | None]) -> list[LeakVerdict]:
    verdicts = []
    for field, value in answers.items():
        if value is None:
            continue
        found = sightings(log, str(value))
        verdicts.append(
            LeakVerdict(
                field=field,
                value=str(value),
                seen_strict=any(s.in_answer_slot for s in found),
                seen_loose=bool(found),
                routes=tuple(f"{s.operation}.{s.path}" for s in found[:4]),
            )
        )
    return verdicts
