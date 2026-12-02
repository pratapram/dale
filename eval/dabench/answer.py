"""The per-task answer type, and how an answer is graded against the label.

Every other DALE experiment grades by inspecting registry state and never by
reading the model's text (`eval/harness.py:1-8`). That is not available here.
DABench answers are named scalars, and the scalar a task asks for usually comes
from `describe`, which returns a tool payload and creates no handle
(`src/dale/operations/inspect.py:436-441`). There is no handle to point at, so
`DaleResult`'s pointer contract cannot express the answer at all.

So this arm reads values out of the model's structured output, and pays a real
methodological cost for it: a wrong answer can mean a wrong pipeline *or* a
correct pipeline plus a copying error. `transcription.py` exists to tell those
apart mechanically rather than leaving it to judgement.

What is *not* given up: the `blocked` half of `DaleResult`. A task the catalog
cannot express should be declined, not guessed at, and the declining is the
measurement — it is the system under test reporting its own reach instead of a
classifier guessing on its behalf. `BlockedCode` is imported from
`dale.agent.usage` rather than redeclared, so the vocabulary stays one thing.
"""

from __future__ import annotations

import keyword
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from dale.agent.usage import BlockedCode
from eval.dabench.source import Task


def field_alias(name: str) -> str:
    """A Python-identifier form of a benchmark answer name.

    Benchmark names are mostly already identifiers (`mean_fare`), but nothing
    guarantees it, and a name that is not one cannot be a pydantic field. The
    mapping back to the official name is kept alongside the model, so the
    grader always compares against the published name.
    """
    slug = re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_")
    if not slug or slug[0].isdigit():
        slug = f"f_{slug}"
    if keyword.iskeyword(slug):
        slug = f"{slug}_"
    return slug


def answer_model(task: Task) -> tuple[type[BaseModel], dict[str, str]]:
    """Build the output type for one task, and the alias -> official name map.

    Answer values are typed `str`, not `float`. The labels are strings
    (`"34.65"`, `"Switzerland"`) and both kinds arrive through the same field;
    typing them as strings keeps a float round-trip out of the wire, so the
    precision the grader compares at is the precision the model actually stated.

    Validation is deliberately lenient about *missing* answer fields. A strict
    validator would make pydantic-ai retry the whole run, which costs a full
    extra pass over the tool schemas for what is already a gradeable outcome:
    an incomplete answer is a wrong answer, and the grader says so for free.
    """
    aliases: dict[str, str] = {}
    fields: dict[str, Any] = {}

    for official in task.answer_fields:
        alias = field_alias(official)
        while alias in aliases:  # two official names colliding after slugging
            alias = f"{alias}_"
        aliases[alias] = official
        fields[alias] = (
            str | None,
            Field(None, description=f"The value for {official!r}, as the question specifies."),
        )

    fields["status"] = (
        Literal["ok", "blocked"],
        Field(description="'ok' if you produced the answers, 'blocked' if you could not."),
    )
    fields["code"] = (
        BlockedCode | None,
        Field(None, description="Required when status is 'blocked': which kind of obstacle."),
    )
    fields["note"] = (
        str | None,
        Field(None, description="One sentence on how you got the answer, or what was missing."),
    )

    model = create_model(f"DabenchAnswer_{task.id}", **fields)
    return model, aliases


def answers_from(output: BaseModel, aliases: dict[str, str]) -> dict[str, str | None]:
    """The model's answers, keyed by the official benchmark field name."""
    return {official: getattr(output, alias, None) for alias, official in aliases.items()}
