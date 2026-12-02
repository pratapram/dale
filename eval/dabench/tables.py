"""Loading benchmark CSVs through DALE, and what DALE sees when it does.

Every other module here goes through `load_table`, so that what the search
searches and what the agent would receive are the same records, produced by the
same `load_csv`. Reading a CSV a second way — with `csv.reader`, or with pandas
— to decide what is reachable would measure a table DALE never sees.

`src/dale/` is not imported for modification anywhere in this package; it is
used exactly as an agent would use it.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import dale

#: Columns whose distinct count is at or below this are treated as categorical
#: for the purpose of enumerating equality filters. A bound is required: the
#: reachability search searches `filter_where(col == literal)` over real values, and on a
#: free-text or unique-id column that space is the size of the table.
LOW_CARDINALITY_MAX = 40


@dataclass
class Column:
    """One column as `describe` reports it, plus what the search needs."""

    name: str
    #: Exactly what `describe(handle, field)` returned. `mean` is present only
    #: when DALE took the numeric branch.
    describe: dict[str, Any]
    numeric: bool
    values: list[Any]
    non_null: list[Any]

    @property
    def distinct(self) -> list[Any]:
        seen: dict[Any, None] = {}
        for value in self.non_null:
            try:
                seen.setdefault(value, None)
            except TypeError:  # unhashable, cannot be an equality-filter literal
                return []
        return list(seen)

    @property
    def low_cardinality(self) -> bool:
        distinct = self.distinct
        return 0 < len(distinct) <= LOW_CARDINALITY_MAX


@dataclass
class Table:
    file_name: str
    path: Path
    handle: str
    registry: Any
    records: list[dict]
    columns: dict[str, Column] = field(default_factory=dict)
    #: Set when `load_csv` itself refused the file. A benchmark table DALE
    #: cannot ingest makes every task on it unsupported for a concrete,
    #: reportable reason, so the failure is data, not an exception to swallow.
    load_error: str | None = None

    @property
    def row_count(self) -> int:
        return len(self.records)


def handle_name_for(file_name: str) -> str:
    """A registry-legal handle name derived from a benchmark filename.

    `DataRegistry.create` requires `name.isidentifier()` and rejects keywords
    (`src/dale/registry.py:181`). `eval/use_cases.py:27` gets away with
    `path.stem` only because the example fixtures have tidy stems; over these 52
    files that fails on spaces (`beauty and the labor market`), on `=`/`+`
    (`DES=+2006261`), on dashes (`auto-mpg`), on dots inside the stem
    (`imp.score.ldlr.metabolome`), and on leading digits (`0020200722`).
    """
    stem = Path(file_name).stem.lower()
    slug = re.sub(r"[^0-9a-z]+", "_", stem).strip("_")
    if not slug or slug[0].isdigit():
        slug = f"t_{slug}" if slug else "t_table"
    if keyword.iskeyword(slug):
        slug = f"{slug}_"
    return f"{slug}_rows"


def load_table(path: Path, file_name: str) -> Table:
    """Register and load one benchmark CSV exactly as a trial's setup would.

    The virtual name is the published filename, verbatim and unsanitized.
    `FileRegistry.register` (`src/dale/files.py:47`) keeps it as a plain dict
    key, so awkward names register fine, and keeping them verbatim makes the
    mapping to the immutable source manifest one-to-one. Only the *handle* name
    has to be sanitized, because that one is an identifier.
    """
    registry = dale.DataRegistry(files=dale.FileRegistry())
    handle = handle_name_for(file_name)
    table = Table(
        file_name=file_name, path=path, handle=handle, registry=registry, records=[]
    )

    registry.files.register(file_name, path)
    try:
        dale.call_operation(
            registry,
            "load_csv",
            {
                "file": file_name,
                "name": handle,
                "description": f"rows loaded from {file_name}",
            },
        )
    except Exception as exc:  # noqa: BLE001 - a refusal is the measurement
        table.load_error = f"{type(exc).__name__}: {exc}"
        return table

    table.records = registry.get(handle)
    table.columns = _columns(registry, handle, table.records)
    return table


def _columns(registry: Any, handle: str, records: list[dict]) -> dict[str, Column]:
    names: list[str] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        for key in record:
            if key not in seen:
                seen.add(key)
                names.append(key)

    columns: dict[str, Column] = {}
    for name in names:
        payload = describe(registry, handle, name)
        values = [r.get(name) for r in records if isinstance(r, dict)]
        non_null = [v for v in values if v is not None]
        columns[name] = Column(
            name=name,
            describe=payload,
            numeric="mean" in payload,
            values=values,
            non_null=non_null,
        )
    return columns


def describe(registry: Any, handle: str, field_name: str | None = None) -> dict[str, Any]:
    """Call the real `describe` operation and return its payload."""
    params = {"handle": handle} if field_name is None else {"handle": handle, "field": field_name}
    return dale.call_operation(registry, "describe", params).result


def is_dale_numeric(non_null: list[Any]) -> bool:
    """DALE's own numeric test, reproduced exactly.

    `src/dale/operations/inspect.py:436-438`. All-or-nothing over the whole
    column and `bool` explicitly excluded. Reproduced rather than imported
    because it is an inline `all(...)` inside `describe`, not a named function —
    and the search must agree with it exactly or it will claim
    reachable values `describe` would never return.
    """
    return bool(non_null) and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null
    )


def numeric_stats(values: list[float]) -> dict[str, Any]:
    """`_numeric_stats` from `src/dale/operations/inspect.py:375`, reproduced."""
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }
