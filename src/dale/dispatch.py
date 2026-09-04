"""call_operation: the single choke point every operation call goes through —
now, direct test/dev calls; later, an agent loop. Handles the tool-call limit,
schema validation, the cost-estimation confirm-gate, and sanitizing any
unexpected exception before it can leak.
"""

from __future__ import annotations

import logging

import pydantic

from dale.catalog import OperationOutput, get_operation
from dale.cost import make_estimate
from dale.errors import (
    DaleError,
    InternalError,
    InvalidParamsError,
    SessionBudgetExceededError,
)
from dale.registry import DataRegistry

logger = logging.getLogger("dale.dispatch")


def _input_bound(registry: DataRegistry, spec, parsed) -> int | None:
    """An upper bound on an operation's output, before it runs, for operations
    with no `cost_estimator`.

    Only sound for `bounded_by_input` operations — the catalog's own term for
    "output is provably <= input size" (filter_where, compute_field, sort_by).
    For those, the largest handle named in the params is a valid ceiling on
    what the call can produce.

    Every handle-valued parameter is considered rather than one named field,
    because the field's name varies across the catalog (`handle`,
    `base_handle`, `index_handle`) and a bound that silently returned None for
    an operation whose parameter happened to be spelled differently would be a
    hole of exactly the kind this function exists to close. Taking the maximum
    over all of them is an over-estimate where several are named, which is the
    safe direction for a ceiling.

    Returns None when no bound can be established. The caller must then fall
    back to the post-execution backstop — there is no third option, and
    treating "unknown" as "fine" is what let flatten_json past the ceiling."""
    if not getattr(spec, "bounded_by_input", False):
        return None
    sizes = []
    for value in parsed.model_dump().values():
        if not isinstance(value, str):
            continue
        try:
            registry.meta(value)
        except DaleError:
            continue  # a string parameter that is not a handle name
        sizes.append(registry.rows_retained(value))
    return max(sizes) if sizes else None


def _result_rows(registry: DataRegistry, output: OperationOutput) -> int:
    """Rows an operation actually produced, for session-budget accounting.

    Reads the handle's own recorded size rather than measuring the value: the
    registry already computed it at create() time, and re-deriving it here
    would be a second opinion that could disagree with the one every other
    part of the system uses.

    Operations that create no handle (peek, describe, release_handle) count
    zero. That is not a loophole — they return capped summaries, so their cost
    is bounded by the caps rather than by the data — but it is the reason
    `max_tool_calls` remains the limit that bounds *those*, and why the two
    accounting paths are complementary rather than redundant."""
    handle = output.handle
    if handle is None:
        return 0
    # `rows_retained`, not `size`. For a group_by dict, `size` is the key count
    # — a group_by of 100,000 records on one key has size 1 — so charging
    # `size` let repeated group_by calls do work proportional to input x calls
    # while the budget counter barely moved.
    return registry.rows_retained(handle.name)


def call_operation(registry: DataRegistry, name: str, params: dict) -> OperationOutput:
    registry.record_call()
    spec = get_operation(name)

    try:
        parsed = spec.param_schema.model_validate(params)
    except pydantic.ValidationError as exc:
        if registry.privacy_mode:
            # Strip pydantic's per-error `input`/`ctx` (echoes the caller's
            # own supplied value back verbatim) — keep only field path and
            # error type, consistent with privacy_mode's "no real content in
            # error messages" guarantee.
            redacted = [
                {"loc": err["loc"], "type": err["type"]} for err in exc.errors()
            ]
            detail = f"invalid parameters for operation {name!r}: {redacted}"
        else:
            detail = f"invalid parameters for operation {name!r}: {exc}"
        raise InvalidParamsError(detail, details={"operation": name}) from exc

    # Cost estimation and execution are sanitized together — an estimator
    # that raises unexpectedly must not leak any more than the operation
    # itself would.
    hard_limit = registry.limits.hard_max_result_rows
    try:
        # --- before execution -------------------------------------------
        #
        # Two sources of a pre-execution bound, in decreasing precision: an
        # exact cost estimate where the operation has one, and the input size
        # where the catalog declares the operation bounded by it. Where neither
        # applies the bound is unknown, and "unknown" must fall through to the
        # post-execution backstop rather than be treated as "fine" — reading it
        # as fine is what let flatten_json, which multiplies rows and has no
        # estimator, past a ceiling documented as absolute.
        estimate = spec.cost_estimator(registry, parsed) if spec.cost_estimator else None
        bound = estimate.estimated_rows if estimate else _input_bound(registry, spec, parsed)

        if bound is not None:
            # The host-owned end of the ladder first. `confirm` is a field on
            # the params schema, so it is set by the *model*; it may open the
            # soft gate and nothing above it. Checking the ceiling before
            # consulting confirm at all makes that true by structure rather
            # than by the order of an `and`.
            if bound > hard_limit:
                return OperationOutput(
                    status="cost_limit_exceeded",
                    estimate=estimate or make_estimate(bound, None, hard_limit),
                )
            # Charged before the operation runs: a budget discovered to be
            # blown once the rows are already materialized is a report, not a
            # limit. Raises; see SessionBudgetExceededError.
            registry.record_work(bound, projected=True)

        if estimate is not None and estimate.exceeds_threshold:
            if not getattr(parsed, "confirm", False):
                return OperationOutput(status="cost_gate_exceeded", estimate=estimate)

        result = spec.fn(registry, parsed)

        # --- after execution --------------------------------------------
        #
        # The backstop for every operation the pre-execution bound could not
        # cover. The rows exist by now, so this cannot prevent the work — but
        # it does keep the stated invariant true, that no handle above the hard
        # ceiling survives a call, and it is what charges the session budget
        # the real figure rather than an estimate.
        rows = _result_rows(registry, result)
        created = result.handle.name if result.handle is not None else None

        if created is not None and rows > hard_limit:
            registry.release(created)
            return OperationOutput(
                status="cost_limit_exceeded",
                estimate=make_estimate(rows, None, hard_limit),
            )
        try:
            registry.record_work(rows)
        except SessionBudgetExceededError:
            # Refused means refused: leaving the handle alive would let a model
            # read the result of a call the host declined to pay for, simply by
            # peeking at it afterwards.
            if created is not None:
                registry.release(created)
            raise
        return result
    except DaleError:
        raise
    except Exception as exc:  # intentional catch-all — sanitized before it leaves this function
        logger.exception("operation %r raised an unexpected exception", name)
        raise InternalError("operation execution failed") from exc
