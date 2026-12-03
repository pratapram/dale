"""Compute statistics into a handle, so a computed answer can be returned.

`describe` computes the same statistics but hands them to the model as a tool
payload. Under DALE's output contract the final answer must be a handle, so a
mean that `describe` found could be read but never returned: on DABench the
agent repeatedly did the work and then had to decline (issue #35). This
operation puts the values in a handle instead, with field names the model
chooses, so the answer is host-computed and also deliverable.

Differences from `describe`, each one a silent-wrong path there:

- Only a list handle is accepted. `describe` on a `group_by` dict flattens the
  buckets and returns the global statistic with status ok; here grouping is a
  parameter, and a dict handle is a type error.
- A float NaN counts as missing, as in pandas. A "nan" cell loads as a real
  float, and `describe` lets it turn the mean into NaN.
- A non-numeric value under a numeric statistic is an error naming the field,
  not a quiet switch to categorical output.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from dale.catalog import OperationOutput, operation
from dale.errors import FieldNotFoundError, InvalidParamsError, TypeMismatchError
from dale.keys import make_key
from dale.registry import DataRegistry

Stat = Literal[
    "count", "null_rate", "min", "max", "mean", "sum", "std", "var", "median", "quantile"
]


class Metric(BaseModel):
    # forbid, as every nested model in dale.grammar does: otherwise a misspelled
    # key ("rename" for "as") validates, is dropped, and the call reports ok.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    as_: str = Field(
        alias="as", min_length=1, description="Name of the output field, e.g. mean_fare."
    )
    field: str
    stat: Stat
    q: float | None = Field(
        None, ge=0, le=1, description="For quantile only: 0.25, 0.5, 0.75, ..."
    )

    @model_validator(mode="after")
    def _q_only_for_quantile(self) -> Metric:
        if self.stat == "quantile" and self.q is None:
            raise ValueError("stat 'quantile' needs q, a number from 0 to 1")
        if self.stat != "quantile" and self.q is not None:
            raise ValueError(f"q applies only to stat 'quantile', not {self.stat!r}")
        return self


class AggregateParams(BaseModel):
    handle: str
    metrics: list[Metric] = Field(..., min_length=1)
    group_by: list[str] | None = Field(
        None,
        min_length=1,
        description="Key fields. Omit for one record over the whole list; "
        "give them for one record per group.",
    )
    name: str
    description: str


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _group_key(record: dict, group_fields: list[str], handle: str) -> Any:
    """make_key, with NaN folded into None first. Every "nan" cell load_csv
    reads is a separate float object, and NaN never equals itself, so without
    this each NaN row would become its own group. Missing keys form one
    visible None group (SQL's GROUP BY keeps NULL) rather than being dropped,
    which is what pandas does by default."""
    normalized = {
        f: (None if _is_missing(record[f]) else record[f]) for f in group_fields if f in record
    }
    return make_key({**record, **normalized}, group_fields, handle=handle)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _compute(records: list[dict], metric: Metric, handle: str) -> Any:
    values = [r.get(metric.field) for r in records]
    present = [v for v in values if not _is_missing(v)]

    if metric.stat == "count":
        return len(present)
    if metric.stat == "null_rate":
        return 1 - len(present) / len(values) if values else 0.0

    for v in present:
        if not _is_number(v):
            # The type, never the value: an error message is model-visible,
            # and under privacy_mode a cell value must not leak through it.
            raise TypeMismatchError(
                f"aggregate stat {metric.stat!r} needs numbers, but field "
                f"{metric.field!r} holds a {type(v).__name__}",
                details={"field": metric.field, "handle": handle, "stat": metric.stat},
            )
    return _numeric_stat(present, metric)


def _numeric_stat(values: list[float], metric: Metric) -> Any:
    """Each statistic as pandas computes it, because DABench's labels came from
    pandas and a user comparing against a notebook will expect the same. Where
    pandas returns NaN (the mean of nothing, the std of one value) this returns
    None: a null in a record, not a float that poisons later arithmetic."""
    n = len(values)
    if metric.stat == "sum":
        # pandas: the sum of no values is 0. Exact for all-int input.
        if all(isinstance(v, int) for v in values):
            return sum(values)
        return math.fsum(values)
    if n == 0:
        return None
    if metric.stat == "min":
        return min(values)
    if metric.stat == "max":
        return max(values)
    if metric.stat == "mean":
        return sum(values) / n  # the same expression as describe, so the two agree exactly
    if metric.stat in ("std", "var"):
        # Sample statistics (ddof=1), pandas' default; numpy's default is
        # ddof=0, a different number. Two-pass, as pandas does.
        if n < 2:
            return None
        mean = math.fsum(values) / n
        var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
        return var if metric.stat == "var" else math.sqrt(var)
    ordered = sorted(values)
    q = 0.5 if metric.stat == "median" else metric.q
    # Linear interpolation between the two nearest ranks: pandas' default for
    # quantile, and identical to the textbook median at q=0.5.
    position = q * (n - 1)
    low = math.floor(position)
    high = min(low + 1, n - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


@operation(
    "aggregate",
    AggregateParams,
    io_signature="list → list",
    summary=(
        "Compute statistics (count/null_rate/min/max/mean/sum/std/var/median/"
        "quantile, as pandas defines them: sample std and var, linear "
        "quantile) into a new list handle under field names you choose: one "
        "record for the whole list, or one per group with `group_by`. Unlike "
        "`describe`, the result is a handle, so it can be returned as an answer"
    ),
    bounded_by_input=True,
    creates_handle=True,
)
def aggregate(registry: DataRegistry, params: AggregateParams) -> OperationOutput:
    """Compute statistics of fields into a new list handle. Each metric is
    {as, field, stat}: the output field name, the input field, and one of
    count/null_rate/min/max/mean/sum/std/var/median/quantile (quantile also
    takes q, 0 to 1). Matches pandas: std and var are sample statistics.
    Missing values and NaN are skipped (count counts non-missing values). Without group_by the result is one record;
    with group_by it is one record per group, holding the key fields and the
    metrics. Use this instead of describe when the statistic is the answer."""
    meta = registry.meta(params.handle)
    if meta.type != "list":
        raise TypeMismatchError(
            f"aggregate requires a list handle, got {meta.type!r}; to aggregate "
            "per group, pass the list and set group_by instead",
            details={"handle": params.handle, "type": meta.type},
        )

    group_fields = params.group_by or []
    out_names = [*group_fields, *(m.as_ for m in params.metrics)]
    duplicates = sorted({n for n in out_names if out_names.count(n) > 1})
    if duplicates:
        raise InvalidParamsError(
            f"aggregate output field names must be unique; repeated: {duplicates}",
            details={"duplicates": duplicates},
        )

    source = registry.get(params.handle)
    if not all(isinstance(r, dict) for r in source):
        raise TypeMismatchError(
            f"aggregate requires a list of records (dicts); handle {params.handle!r} "
            "holds other values",
            details={"handle": params.handle},
        )
    if source:
        for m in params.metrics:
            if not any(m.field in r for r in source):
                raise FieldNotFoundError(
                    f"field {m.field!r} is not present on any record in handle "
                    f"{params.handle!r}",
                    details={"field": m.field, "handle": params.handle},
                )

    if group_fields:
        # dict preserves insertion order, so groups come out in order of first
        # appearance: deterministic, and the same order the input showed.
        groups: dict[Any, list[dict]] = {}
        for record in source:
            key = _group_key(record, group_fields, params.handle)
            groups.setdefault(key, []).append(record)
        result = []
        for key, members in groups.items():
            # From the normalized key, not members[0]: a NaN key is None here.
            values = (key,) if len(group_fields) == 1 else key
            row = dict(zip(group_fields, values))
            for m in params.metrics:
                row[m.as_] = _compute(members, m, params.handle)
            result.append(row)
    else:
        result = [{m.as_: _compute(source, m, params.handle) for m in params.metrics}]

    new_meta = registry.create(
        "list",
        result,
        name=params.name,
        description=params.description,
        created_by="aggregate",
        source_handles=[params.handle],
    )
    return OperationOutput(status="ok", handle=new_meta)
