"""Keep chosen fields of every record, optionally under new names.

Exists so an answer can be labelled. DABench task 114 asks for
`country_with_highest_score`; the agent found the right row, but the value sat
in a field named `Country` and nothing in the catalog could rename it, so the
answer could not be delivered under the name the task asked for (issue #35).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from dale.catalog import OperationOutput, operation
from dale.errors import FieldNotFoundError, InvalidParamsError, TypeMismatchError
from dale.registry import DataRegistry


class FieldPick(BaseModel):
    # forbid, as every nested model in dale.grammar does: otherwise a misspelled
    # key ("rename" for "as") validates, is dropped, and the call reports ok.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    field: str
    as_: str | None = Field(
        None, alias="as", min_length=1, description="New name. Omit to keep the name."
    )


class SelectFieldsParams(BaseModel):
    handle: str
    fields: list[FieldPick] = Field(..., min_length=1)
    name: str
    description: str


@operation(
    "select_fields",
    SelectFieldsParams,
    io_signature="list → list",
    summary=(
        "Keep only the named fields of every record, optionally renaming them "
        "(SQL's `SELECT a, b AS c`). Use it to label an answer with the name "
        "the task asks for"
    ),
    bounded_by_input=True,
    creates_handle=True,
)
def select_fields(registry: DataRegistry, params: SelectFieldsParams) -> OperationOutput:
    """Keep only the listed fields of every record in a list handle, in the
    order listed. Each entry is {field, as}: `as` renames the field and may be
    omitted. Use it to give a result field the name the task asks for."""
    meta = registry.meta(params.handle)
    if meta.type != "list":
        raise TypeMismatchError(
            f"select_fields requires a list handle, got {meta.type!r}",
            details={"handle": params.handle, "type": meta.type},
        )

    out_names = [p.as_ or p.field for p in params.fields]
    duplicates = sorted({n for n in out_names if out_names.count(n) > 1})
    if duplicates:
        raise InvalidParamsError(
            f"select_fields output field names must be unique; repeated: {duplicates}",
            details={"duplicates": duplicates},
        )

    source = registry.get(params.handle)
    if not all(isinstance(r, dict) for r in source):
        raise TypeMismatchError(
            f"select_fields requires a list of records (dicts); handle {params.handle!r} "
            "holds other values",
            details={"handle": params.handle},
        )
    # Every record, not just the first: a field missing from some records is
    # an error rather than a silent null, the same rule reduce_by applies to
    # value_field.
    for record in source:
        for pick in params.fields:
            if pick.field not in record:
                raise FieldNotFoundError(
                    f"field {pick.field!r} not present on a record in handle {params.handle!r}",
                    details={"field": pick.field, "handle": params.handle},
                )

    result = [
        {out: record[pick.field] for pick, out in zip(params.fields, out_names)}
        for record in source
    ]

    new_meta = registry.create(
        "list",
        result,
        name=params.name,
        description=params.description,
        created_by="select_fields",
        source_handles=[params.handle],
    )
    return OperationOutput(status="ok", handle=new_meta)
