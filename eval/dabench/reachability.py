"""Reachability search: which benchmark answers the frozen catalog can produce.

No model is involved. For each official answer value this searches a bounded
space of operation sequences and reports whether any of them *produces that
value*. A verdict therefore carries a proof — an operation sequence that was
executed and did return the number — rather than a judgement about what the
catalog looks capable of.

**This module was called `oracle.py`. Only the name changed.** In testing, an
oracle is the thing that supplies the correct answer; here the benchmark labels
already do that, and this program supplies a *route* to a known answer. The
borrowed word promised something the code does not do, and every explanation of
it needed a paragraph of setup, so it was renamed to what it does.

**It can prove yes and never no.** The search covers whole-column `describe`,
row counts after a single-predicate `filter_where`, `filter_where` then
`describe`, and argmax/argmin lookup. It does *not* enumerate `compute_field`
chains, so DABench #496 (three additions, a year filter, then a mean) is
genuinely expressible and still reads unreachable here. Every number this
produces is a minimum, and it is worth restating whenever one is quoted: the
live strict arm delivered 11 answers against this search's 5 deliverable, and
that is the search being narrow, not the agent outperforming a ceiling.

Two verdicts, and the distinction between them is the point:

- **reachable** — the catalog can compute the answer.
- **deliverable** — and DALE can emit it, because the value is a handle's row
  count or a field of a record in a handle. A `describe` mean is reachable and
  not deliverable: it exists only inside a tool return, and `DaleResult` has
  nothing to point at.

Two design points worth stating because they could look like corner-cutting:

*Search is done in plain Python, verification is done in DALE.* Executing every
candidate through `call_operation` would mean tens of millions of operations
across the 52 tables. So candidates are enumerated with logic that mirrors
`describe`'s exactly — `is_dale_numeric` and `numeric_stats` in `tables.py` are
transcriptions of `inspect.py:436` and `:375`, not paraphrases — and then every
candidate that matches a label is **re-executed for real** and must reproduce
the value or the verdict is discarded. Cost scales with the number of hits, not
with the size of the search space, and nothing is reported that did not run.

*Percentage answers are flagged, not silently credited.* DABench 58 asks for the
percentage of missing values (36.45) where `describe` yields `null_rate` 0.3645.
Nothing in the catalog multiplies a scalar tool return by 100 — `compute_field`
reads record fields, not scalars — so the model would have to do that arithmetic
itself. That is computation leaking back out of the closed action space, which
is the thing the design exists to prevent, so it is counted separately rather
than folded into the coverage number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Iterator

import dale

from eval.dabench.source import Task
from eval.dabench.tables import Table, is_dale_numeric, numeric_stats

#: Level-1 search (filters) is skipped above this row count. Enumerating
#: single-predicate filters costs O(low-cardinality columns x numeric columns x
#: rows), which is fine for a 5,000-row table and not for a 900,000-row one.
#: Skipping is recorded per table so the report can say where the floor is
#: additionally conservative, rather than quietly reporting a smaller number.
LEVEL1_MAX_ROWS = 50_000

#: Caps on the level-1 fan-out, for the same reason.
MAX_FILTER_COLUMNS = 25
MAX_TARGET_COLUMNS = 40

_STATS = ("mean", "min", "max", "count", "null_rate", "distinct_count")


@dataclass(frozen=True)
class Derivation:
    """One route to a value, executable and therefore checkable."""

    kind: str
    route: str
    operations: tuple[str, ...]
    value: Any
    #: Set when the catalog gets *close* — it produces a value the answer is a
    #: simple transform of — but the model must finish the arithmetic itself.
    requires_model_arithmetic: bool = False
    #: Payload for replay. Contents depend on `kind`.
    detail: dict[str, Any] | None = None
    #: Every column this route reads. The relevance gate needs them, and a
    #: route that reads a column the question never mentions is the shape a
    #: coincidental match takes.
    columns: tuple[str, ...] = ()
    #: How, if at all, this value could leave DALE under the real output
    #: contract. `DaleResult` points at a handle, so:
    #:   "row-count"   the value is a handle's size
    #:   "field-value" the value sits in a field of a record in a handle
    #:   None          the value exists only inside a `describe` tool return,
    #:                 which is in no handle and cannot be pointed at
    #: This distinction is the whole reason for the second version of this
    #: module: without it the search answered "can the catalog compute this",
    #: which is not the same question as "can DALE deliver this", and comparing
    #: the two arms on the first question made correct refusals look like the
    #: agent giving up.
    emits: str | None = None


@dataclass
class FieldVerdict:
    task_id: int
    field: str
    label: str
    reachable: bool
    verified: bool
    requires_model_arithmetic: bool
    route: str | None
    operations: tuple[str, ...]
    #: "row-count", "field-value", or None. See Derivation.emits.
    emits: str | None = None
    #: Reachable *and* expressible as a final answer under `DaleResult`. This is
    #: the number comparable to the strict arm; `reachable` alone is not.
    deliverable: bool = False


@dataclass
class TaskVerdict:
    task_id: int
    file_name: str
    level: str
    concepts: tuple[str, ...]
    fields: list[FieldVerdict]
    note: str = ""

    @property
    def reachable(self) -> bool:
        return bool(self.fields) and all(f.reachable for f in self.fields)

    @property
    def deliverable(self) -> bool:
        """Every answer field reachable *and* expressible under `DaleResult`.

        `DaleResult` carries one handle, so a task whose fields would need to
        come from different handles is not deliverable however reachable each
        field is on its own. That is checked here rather than per field: a
        multi-field task counts only if a single route could carry all of them,
        which for row-count answers means at most one field.
        """
        if not (self.fields and all(f.deliverable for f in self.fields)):
            return False
        if len(self.fields) == 1:
            return True
        # More than one answer field: they must all be field values of the same
        # record. Two row-counts would need two handles, and one pointer cannot
        # carry both.
        return all(f.emits == "field-value" for f in self.fields)

    @property
    def strictly_reachable(self) -> bool:
        return self.reachable and not any(f.requires_model_arithmetic for f in self.fields)

    @property
    def requires_model_arithmetic(self) -> bool:
        return self.reachable and any(f.requires_model_arithmetic for f in self.fields)


# ---------------------------------------------------------------------------
# Label matching
# ---------------------------------------------------------------------------


def parse_label(label: str) -> tuple[str, Any, int]:
    """Classify an official answer string.

    Returns `(kind, value, decimals)` where kind is `"number"` or `"string"`.
    The declared precision is taken from the label's own text: DABench states it
    in prose ("rounded to two decimal places") but writes it in the label, and
    the label is the thing being compared against.
    """
    text = label.strip()
    cleaned = text.replace(",", "").replace("%", "").strip()
    try:
        number = float(cleaned)
    except ValueError:
        return "string", text, 0
    decimals = len(cleaned.split(".")[1]) if "." in cleaned else 0
    return "number", number, decimals


def value_matches(candidate: Any, label: str) -> bool:
    """Does a derived value equal the official answer at its stated precision?

    Rounding uses Python's `round`, which is banker's rounding — the same rule
    `numpy.round` applies, and the labels were produced by a pandas/numpy
    reference implementation. Matching with a different rounding rule would
    manufacture disagreements at the .5 boundary.
    """
    kind, expected, decimals = parse_label(label)

    if kind == "number":
        if isinstance(candidate, bool) or not isinstance(candidate, (int, float)):
            return False
        if candidate != candidate:  # NaN, which compares unequal to everything
            return False
        try:
            return abs(round(float(candidate), decimals) - expected) < 1e-9
        except (OverflowError, ValueError):
            return False

    if candidate is None:
        return False
    return str(candidate).strip().casefold() == expected.casefold()


# ---------------------------------------------------------------------------
# Relevance gate
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", " ", text.lower()).strip()


def task_text(task: Task) -> str:
    """Everything the question says, normalized for column-name lookup."""
    return _normalize(
        " ".join(
            [task.question, task.constraints, task.answer_format, " ".join(task.answer_fields)]
        )
    )


def mentions_column(text: str, column: str) -> bool:
    """Does the question refer to this column by name?

    Word-boundary match on the normalized column name. Single-character names
    are refused outright: a column called `x` would otherwise match nearly any
    question and re-open the hole this gate exists to close.
    """
    name = _normalize(column)
    if len(name) < 2:
        return False
    return re.search(rf"(?<![0-9a-z]){re.escape(name)}(?![0-9a-z])", text) is not None


def is_relevant(task: Task, derivation: Derivation, text: str | None = None) -> bool:
    """Every column the route reads must be named in the question.

    This is a *necessary* condition for a genuine route, not a sufficient one,
    and it is deliberately conservative: it discards real routes to questions
    that refer to a column obliquely ("the third column"), which costs coverage
    in the only safe direction. Its purpose is the failure it prevents — a
    question about a regression's mean squared error being scored `reachable`
    because the mean of an unrelated `chill` column happened to equal 1.18.
    """
    if not derivation.columns:
        return True
    haystack = task_text(task) if text is None else text
    return all(mentions_column(haystack, column) for column in derivation.columns)


# ---------------------------------------------------------------------------
# Candidate enumeration
# ---------------------------------------------------------------------------


def candidates(table: Table) -> Iterator[Derivation]:
    """Every value the bounded search can reach, cheapest routes first."""
    yield from _level0(table)
    if table.row_count <= LEVEL1_MAX_ROWS:
        yield from _level1(table)


def _level0(table: Table) -> Iterator[Derivation]:
    yield Derivation(
        kind="handle_size",
        route=f"{table.handle}.size",
        operations=(),
        value=table.row_count,
        detail={},
        emits="row-count",
    )

    for name, column in table.columns.items():
        payload = column.describe
        for stat in _STATS:
            if stat in payload:
                yield Derivation(
                    kind="describe_stat",
                    route=f"describe({name}).{stat}",
                    operations=("describe",),
                    value=payload[stat],
                    detail={"field": name, "stat": stat},
                    columns=(name,),
                )
        if "null_rate" in payload:
            yield Derivation(
                kind="describe_stat",
                route=f"describe({name}).null_rate x 100",
                operations=("describe",),
                value=payload["null_rate"] * 100,
                requires_model_arithmetic=True,
                detail={"field": name, "stat": "null_rate", "scale": 100},
                columns=(name,),
            )


def _level1(table: Table) -> Iterator[Derivation]:
    records = table.records
    filter_columns = [c for c in table.columns.values() if c.low_cardinality][:MAX_FILTER_COLUMNS]
    numeric_columns = [c for c in table.columns.values() if c.numeric][:MAX_TARGET_COLUMNS]

    # Null / not-null counts. Cheap and they answer a whole family of DABench
    # preprocessing questions ("how many entries have a null min_p?").
    for column in table.columns.values():
        null_count = len(column.values) - len(column.non_null)
        for op, count in (("is_null", null_count), ("is_not_null", len(column.non_null))):
            yield Derivation(
                kind="filter_count",
                route=f"filter_where({column.name} {op}).size",
                operations=("filter_where",),
                value=count,
                detail={"predicate": {"field": column.name, "op": op}},
                columns=(column.name,),
                emits="row-count",
            )

    for column in filter_columns:
        buckets: dict[Any, list[dict]] = {}
        for record in records:
            if isinstance(record, dict):
                buckets.setdefault(record.get(column.name), []).append(record)

        for literal, subset in buckets.items():
            if literal is None:
                continue
            predicate = {"field": column.name, "op": "==", "value": literal}
            yield Derivation(
                kind="filter_count",
                route=f"filter_where({column.name} == {literal!r}).size",
                operations=("filter_where",),
                value=len(subset),
                detail={"predicate": predicate},
                columns=(column.name,),
                emits="row-count",
            )
            for target in numeric_columns:
                if target.name == column.name:
                    continue
                values = [r.get(target.name) for r in subset]
                non_null = [v for v in values if v is not None]
                if not is_dale_numeric(non_null):
                    continue
                stats = numeric_stats(non_null)
                for stat, value in stats.items():
                    yield Derivation(
                        kind="filter_stat",
                        route=(
                            f"filter_where({column.name} == {literal!r}) "
                            f"-> describe({target.name}).{stat}"
                        ),
                        operations=("filter_where", "describe"),
                        value=value,
                        detail={"predicate": predicate, "field": target.name, "stat": stat},
                        columns=(column.name, target.name),
                    )

    yield from _arg_extremes(table, numeric_columns)


def _arg_extremes(table: Table, numeric_columns: list) -> Iterator[Derivation]:
    """`describe` for the extreme, then filter to it, then read another column.

    This is the only route the catalog offers to "which country has the highest
    score" — there is no top-k, because `sort_by` takes no limit.
    """
    for column in numeric_columns:
        if not column.non_null:
            continue
        for stat, extreme in (("max", max(column.non_null)), ("min", min(column.non_null))):
            subset = [
                r for r in table.records if isinstance(r, dict) and r.get(column.name) == extreme
            ]
            if not subset:
                continue
            predicate = {"field": column.name, "op": "==", "value": extreme}
            for other, other_column in table.columns.items():
                if other == column.name:
                    continue
                distinct = {r.get(other) for r in subset if r.get(other) is not None}
                if len(distinct) != 1:
                    continue
                yield Derivation(
                    kind="argext_lookup",
                    route=(
                        f"describe({column.name}).{stat} -> "
                        f"filter_where({column.name} == that) -> {other}"
                    ),
                    operations=("describe", "filter_where"),
                    value=next(iter(distinct)),
                    detail={"predicate": predicate, "field": other},
                    columns=(column.name, other),
                    emits="field-value",
                )


# ---------------------------------------------------------------------------
# Verification: re-run the winning derivation for real
# ---------------------------------------------------------------------------


def verify(table: Table, derivation: Derivation) -> bool:
    """Execute the derivation through `dale.call_operation` and check the value.

    Nothing is reported reachable on the strength of the Python search alone.
    """
    registry = table.registry
    detail = derivation.detail or {}

    try:
        if derivation.kind == "handle_size":
            return registry.meta(table.handle).size == derivation.value

        if derivation.kind == "describe_stat":
            payload = dale.call_operation(
                registry, "describe", {"handle": table.handle, "field": detail["field"]}
            ).result
            value = payload.get(detail["stat"])
            if value is None:
                return False
            if detail.get("scale"):
                value = value * detail["scale"]
            return _same(value, derivation.value)

        name = _scratch_name(table)
        dale.call_operation(
            registry,
            "filter_where",
            {
                "handle": table.handle,
                "predicate": detail["predicate"],
                "name": name,
                "description": "reachability verification subset",
            },
        )
        try:
            if derivation.kind == "filter_count":
                return registry.meta(name).size == derivation.value

            if derivation.kind == "filter_stat":
                payload = dale.call_operation(
                    registry, "describe", {"handle": name, "field": detail["field"]}
                ).result
                return _same(payload.get(detail["stat"]), derivation.value)

            if derivation.kind == "argext_lookup":
                rows = registry.get(name)
                values = {r.get(detail["field"]) for r in rows if isinstance(r, dict)}
                return len(values) == 1 and _same(next(iter(values)), derivation.value)
        finally:
            dale.call_operation(registry, "release_handle", {"handle": name})
    except Exception:  # noqa: BLE001 - a derivation that raises is not a route
        return False

    return False


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not isinstance(left, bool) and not isinstance(right, bool):
            return abs(float(left) - float(right)) < 1e-9
    return left == right


_counter = {"n": 0}


def _scratch_name(table: Table) -> str:
    _counter["n"] += 1
    return f"reach_scratch_{_counter['n']}"


# ---------------------------------------------------------------------------
# Task-level verdicts
# ---------------------------------------------------------------------------


def judge(table: Table, tasks: list[Task], *, gate: bool = True) -> list[TaskVerdict]:
    """Decide, for every answer field of every task on this table, if it is reachable.

    Candidates are enumerated once for the table and reused across its tasks,
    because the search space depends only on the data. Exact (non-arithmetic)
    routes win over flagged ones: a field is only counted as an arithmetic leak
    if the catalog cannot produce it outright.

    `gate=False` disables the relevance check, which is what the permutation
    null needs: it measures how often a value matches by chance, and gating the
    null would measure the gate instead of the collision rate.
    """
    if table.load_error is not None:
        return [
            TaskVerdict(
                task_id=task.id,
                file_name=table.file_name,
                level=task.level,
                concepts=task.concepts,
                fields=[
                    FieldVerdict(task.id, name, label, False, False, False, None, ())
                    for name, label in task.answers
                ],
                note=f"load_csv refused the table: {table.load_error}",
            )
            for task in tasks
        ]

    texts = {task.id: task_text(task) for task in tasks}
    wanted = [(task, name, label) for task in tasks for name, label in task.answers]
    best: dict[tuple[int, str], Derivation] = {}

    for derivation in candidates(table):
        for task, name, label in wanted:
            key = (task.id, name)
            existing = best.get(key)
            if existing is not None and not existing.requires_model_arithmetic:
                continue
            if not value_matches(derivation.value, label):
                continue
            if gate and not is_relevant(task, derivation, texts[task.id]):
                continue
            if existing is None or not derivation.requires_model_arithmetic:
                best[key] = derivation

    note = ""
    if table.row_count > LEVEL1_MAX_ROWS:
        note = (
            f"level-1 search skipped: {table.row_count:,} rows exceeds the "
            f"{LEVEL1_MAX_ROWS:,} cap, so this table's floor is extra conservative"
        )

    verdicts = []
    for task in tasks:
        fields = []
        for name, label in task.answers:
            derivation = best.get((task.id, name))
            verified = bool(derivation) and verify(table, derivation)
            emits = derivation.emits if derivation else None
            # A field value only counts as deliverable when the record field
            # carrying it is named for the answer. Otherwise the strict arm
            # scores it `unlabelled-answer`, because the catalog has no rename
            # or projection operation with which to say "this one".
            deliverable = False
            if verified and emits == "row-count":
                deliverable = True
            elif verified and emits == "field-value" and derivation.detail:
                deliverable = _normalize(str(derivation.detail.get("field", ""))) == _normalize(name)
            fields.append(
                FieldVerdict(
                    task_id=task.id,
                    field=name,
                    label=label,
                    reachable=verified,
                    verified=verified,
                    requires_model_arithmetic=bool(
                        derivation and derivation.requires_model_arithmetic
                    ),
                    route=derivation.route if derivation else None,
                    operations=derivation.operations if derivation else (),
                    emits=emits,
                    deliverable=deliverable,
                )
            )
        verdicts.append(
            TaskVerdict(
                task_id=task.id,
                file_name=table.file_name,
                level=task.level,
                concepts=task.concepts,
                fields=fields,
                note=note,
            )
        )
    return verdicts
