"""join_lookup: the one operation in this increment with genuine fan-out risk,
and therefore the one that needs a real cost estimator. Row
count is estimated *exactly* from the already-built index's bucket sizes,
before the join runs; byte count is a deliberate over-estimate."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from dale.catalog import ConfirmableParams, OperationOutput, operation
from dale.cost import CostEstimate, make_estimate
from dale.errors import InvalidParamsError, TypeMismatchError
from dale.keys import make_key
from dale.registry import DataRegistry


class JoinLookupParams(ConfirmableParams):
    base_handle: str
    index_handle: str
    on: list[str] = Field(..., min_length=1)
    fields: list[str] | None = None
    how: Literal["left", "inner", "semi", "anti"] = "left"
    name: str
    description: str


# Modes that answer an *existence* question. They emit base records unchanged
# and merge nothing, so they cannot fan out and `fields` is meaningless.
_EXISTENCE_MODES = ("semi", "anti")

# Distinguishes "key absent" from "key present, value is None". dict.get()'s
# None sentinel cannot: reduce_by(value_field=...) stores the column verbatim,
# so a null column yields index[key] = None, and a plain `is None` test reports
# a matched key as unmatched. That is the silent-wrong-answer class this whole
# change exists to remove, so it must not be reintroduced by the membership test.
_MISSING = object()


def _keeps_record(how: str, hit: bool) -> bool:
    """For an existence mode, whether this base record belongs in the output.

    `semi` keeps hits, `anti` keeps misses -- exact complements, so together
    they partition the base list. Note this is *not* the complement of
    `inner`: inner carries the matched fields across and fans out over a
    group_by bucket, so it can emit several rows per base record.
    """
    return hit == (how == "semi")


def _bucket_size(index_meta_value_shape: str | None, matched: object) -> int:
    if index_meta_value_shape == "many":
        return len(matched)  # type: ignore[arg-type]
    return 1


def _validate_join_handles(registry: DataRegistry, params: JoinLookupParams) -> None:
    """Shared by the cost estimator and the operation itself — the estimator
    runs first (dispatch.py), so validation cannot live only in the latter."""
    base_meta = registry.meta(params.base_handle)
    index_meta = registry.meta(params.index_handle)
    if base_meta.type != "list":
        raise TypeMismatchError(
            f"join_lookup base_handle must be a list, got {base_meta.type!r}",
            details={"handle": params.base_handle, "type": base_meta.type},
        )
    if index_meta.type != "dict":
        raise TypeMismatchError(
            f"join_lookup index_handle must be a dict (built via index_by/group_by), "
            f"got {index_meta.type!r}",
            details={"handle": params.index_handle, "type": index_meta.type},
        )
    if params.how in _EXISTENCE_MODES:
        # semi/anti merge nothing, so there is no name to bind and no value to
        # bind it to. Rejecting rather than ignoring: a caller who passed
        # `fields` expected data to come across, and silently dropping it is
        # how the collision bug in issue #32 stayed invisible.
        if params.fields is not None:
            raise InvalidParamsError(
                f"join_lookup how={params.how!r} answers whether a match exists and "
                f"copies no fields, so `fields` must be omitted (got {params.fields!r}). "
                "Use how='left' or how='inner' to merge values across.",
                details={"handle": params.index_handle, "how": params.how,
                         "fields": params.fields},
            )
        # The value-index check below deliberately does not apply: semi/anti
        # read only whether a key is present, never the value behind it, so a
        # reduce_by(value_field=...) index is a perfectly good input with no
        # `fields` at all. Without this early return the new modes would be
        # rejected on exactly the index shape that motivated them.
        return

    overlap = sorted(set(params.fields or ()) & set(params.on))
    if overlap:
        # Binding a looked-up value onto a join key cannot carry information:
        # on a match it rewrites the key with the value already matched on, and
        # on a miss it leaves it untouched. Null-filling it instead (as the
        # branch below does for other fields) would find the unmatched records
        # but erase the identifier naming them. No useful behaviour exists, so
        # this is rejected rather than repaired -- see issue #32.
        raise InvalidParamsError(
            f"join_lookup: `fields` may not name a join key (got {overlap!r}, which is "
            f"also in `on`). Merging onto the field being matched on either rewrites it "
            f"with the value already matched on or overwrites it with the index's value, "
            f"and never records whether a match occurred. To test for a match use "
            f"how='anti' (records with no match) or how='semi' (records with one); to "
            f"merge a value across, bind it to a name not in `on`.",
            details={"on": params.on, "fields": params.fields, "overlap": overlap},
        )

    # A scalar-valued index (reduce_by with a value_field) has no fields to read off its
    # values, so the caller must say what to call the value it's merging in.
    # Checked here rather than mid-loop so the model learns before any work
    # happens, and so the cost estimator rejects it on the same terms.
    if index_meta.element_type == "value" and (
        params.fields is None or len(params.fields) != 1
    ):
        raise TypeMismatchError(
            f"join_lookup index_handle {params.index_handle!r} holds single values, "
            "not records — pass exactly one name in `fields` to bind that value to "
            f"(got {params.fields!r}). An index_by/group_by index can merge several "
            "fields; a value_field index carries only one value per key.",
            details={
                "handle": params.index_handle,
                "element_type": index_meta.element_type,
                "fields": params.fields,
            },
        )


def _estimate_join_rows(registry: DataRegistry, params: JoinLookupParams) -> int:
    _validate_join_handles(registry, params)
    index_meta = registry.meta(params.index_handle)
    base = registry.get(params.base_handle)
    index = registry.get(params.index_handle)

    total = 0
    for record in base:
        key = make_key(record, params.on, handle=params.base_handle)
        matched = index.get(key, _MISSING)
        hit = matched is not _MISSING
        if params.how in _EXISTENCE_MODES:
            # At most one row per base record, never a bucket: these modes are
            # the only ones whose output is bounded by the input.
            total += 1 if _keeps_record(params.how, hit) else 0
        elif hit:
            total += _bucket_size(index_meta.value_shape, matched)
        elif params.how == "left":
            total += 1
        # inner + no match -> contributes 0
    return total


def join_cost_estimator(registry: DataRegistry, params: JoinLookupParams) -> CostEstimate:
    estimated_rows = _estimate_join_rows(registry, params)

    base_meta = registry.meta(params.base_handle)
    index_meta = registry.meta(params.index_handle)
    avg_bytes = None
    if params.how in _EXISTENCE_MODES:
        # Output records are the base records verbatim; adding the index record
        # would over-estimate a merge these modes never perform.
        avg_bytes = base_meta.avg_record_bytes
    elif base_meta.avg_record_bytes is not None and index_meta.avg_record_bytes is not None:
        # Deliberate over-estimate: the true merged record is a subset of
        # base + matched fields, never their full sum.
        avg_bytes = base_meta.avg_record_bytes + index_meta.avg_record_bytes

    return make_estimate(estimated_rows, avg_bytes, registry.limits.max_result_rows)


@operation(
    "join_lookup",
    JoinLookupParams,
    io_signature="list + dict → list",
    summary=(
        'Merge a `list` against an `index_by`/`group_by`-built `dict`, or ask '
        'which base records do (`semi`) or do not (`anti`) have a match; real '
        'fan-out risk on the merging modes, and a real cost estimator'
    ),
    cost_estimator=join_cost_estimator,
    creates_handle=True,
)
def join_lookup(registry: DataRegistry, params: JoinLookupParams) -> OperationOutput:
    """Merge a list handle against a dict handle, matching on one or more fields.

      how="left"   every base record. Names given in `fields` are sourced from
                   the index, so they read null wherever nothing was merged.
                   With `fields` omitted, matched records gain the index
                   record's fields and unmatched ones pass through unchanged.
      how="inner"  only base records that matched.
      how="semi"   base records that HAVE a match, unchanged.
      how="anti"   base records that have NO match, unchanged.

    semi/anti answer an existence question and copy nothing across, so `fields`
    must be omitted; each base record yields at most one row, making them the
    only modes that cannot fan out. Use how="anti" for "which records are
    missing from the index" rather than merging a field and testing it for null.

    May require confirm=True if the estimated output size exceeds the registry's
    threshold (see join_cost_estimator)."""
    _validate_join_handles(registry, params)
    index_meta = registry.meta(params.index_handle)

    base = registry.get(params.base_handle)
    index = registry.get(params.index_handle)

    result = []
    for record in base:
        key = make_key(record, params.on, handle=params.base_handle)
        matched = index.get(key, _MISSING)
        hit = matched is not _MISSING

        if params.how in _EXISTENCE_MODES:
            if _keeps_record(params.how, hit):
                result.append(dict(record))
            continue

        if not hit:
            if params.how == "left":
                unmatched = dict(record)
                # Explicitly null the fields the caller asked for. Without this,
                # a `fields` name the base record already carries keeps its old
                # value on a miss, so `is_null` on it is silently never true --
                # the second half of issue #32. Assignment, not setdefault: the
                # stale value is exactly what has to be displaced.
                for f in params.fields or ():
                    unmatched[f] = None
                result.append(unmatched)
            continue

        bucket = matched if index_meta.value_shape == "many" else [matched]
        for matched_record in bucket:
            merged = dict(record)
            if isinstance(matched_record, dict):
                fields = (
                    params.fields
                    if params.fields is not None
                    else [k for k in matched_record if k not in params.on]
                )
                for f in fields:
                    # .get, not `if f in`: a name the caller listed in `fields`
                    # is sourced from the index, so it reads null when the
                    # matched record lacks it -- the same as when nothing
                    # matched at all. Without this, "matched but field absent"
                    # keeps the stale base value and is_null under-reports.
                    merged[f] = matched_record.get(f)
            else:
                # Scalar-valued index: bind the value itself under the single
                # name the caller supplied. _validate_join_handles has already
                # guaranteed exactly one field when element_type is "value";
                # this isinstance check is what makes the guarantee unnecessary
                # to trust -- a mixed-value dict (element_type None) lands here
                # too, and still cannot raise a bare TypeError.
                if not params.fields or len(params.fields) != 1:
                    raise TypeMismatchError(
                        f"join_lookup: index {params.index_handle!r} produced a "
                        f"non-record value for key {key!r}; pass exactly one name in "
                        "`fields` to bind it to.",
                        details={"handle": params.index_handle, "fields": params.fields},
                    )
                merged[params.fields[0]] = matched_record
            result.append(merged)

    new_meta = registry.create(
        "list",
        result,
        name=params.name,
        description=params.description,
        created_by="join_lookup",
        source_handles=[params.base_handle, params.index_handle],
    )
    return OperationOutput(status="ok", handle=new_meta)
