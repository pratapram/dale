"""DataRegistry: host-side storage for native list/dict/set collections,
referenced by opaque handles. One instance per invocation —
not a global singleton, not shared across sessions, no concurrency to guard
against (tool calls are strictly sequential).
"""

from __future__ import annotations

import json
import keyword
from itertools import islice
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from dale.errors import (
    DuplicateHandleError,
    HandleNotFoundError,
    InvalidParamsError,
    RegistryLimitError,
    SessionBudgetExceededError,
    ToolCallLimitError,
)
from dale.files import FileRegistry

HandleType = Literal["list", "dict", "set"]
ValueShape = Literal["one", "many"]
ElementType = Literal["record", "value"]

_SAMPLE_SIZE = 50


class RegistryLimits(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_handles: int = 10_000
    #: Soft cost threshold. An operation estimated above this is refused with
    #: `cost_gate_exceeded`, which the caller *may* override with confirm=True.
    max_result_rows: int = 1_000_000
    #: Hard ceiling. Nothing overrides this — see record_work and dispatch's
    #: ladder. Set at 10x the soft threshold so no existing workload changes
    #: behaviour; the point is that a ceiling exists, not where it sits.
    hard_max_result_rows: int = 10_000_000
    #: Cumulative rows across the whole session. The per-operation limits above
    #: say nothing about a thousand individually-modest calls, which is the
    #: "Availability within budget" gap in notes/paper/threat_model.md. Ships
    #: **on**: a safety property that has to be switched on is not a property
    #: of the system, it is a property of one deployment. `None` disables it,
    #: for an invoker that has its own accounting.
    max_session_rows: int | None = 50_000_000
    max_result_bytes: int = 500_000_000
    max_tool_calls: int | None = None


class DataHandle(BaseModel):
    """Metadata surfaced to the LLM — never the underlying data itself. Also what cost estimation (cost.py) reads from.

    `name` is the single identifier — there is no separate internal id.
    It's supplied by the caller at create() time (an LLM tool call or an
    invoker's own registry.create()), must read like a Python variable name,
    and is rejected outright on collision with an already-alive handle,
    never auto-suffixed. `description` is mandatory for the same reason:
    an honest "unknown, uninspected data" is a complete, useful answer when
    true — see DESIGN.md Section 2's Pointer-Based State Management."""

    model_config = ConfigDict(frozen=True)

    name: str
    type: HandleType
    size: int
    description: str
    value_shape: ValueShape | None = None
    element_type: ElementType | None = None
    """For a dict handle, whether its values are whole records or bare
    single values — `"record"` for index_by/group_by, `"value"` for
    reduce_by. Deliberately separate from `value_shape`, which states
    *arity* (one value per key vs a list of them) and nothing about type:
    index_by and reduce_by both declare value_shape="one" while
    holding completely different things, and join_lookup once read that
    field as if it implied "record", crashing on a reduce_by index
    (an `INTERNAL_ERROR` always means a missing precondition).

    Inferred by create() from the same sample it already takes for
    avg_record_bytes, rather than passed in by each producing operation —
    an author who forgets to pass it is exactly the failure mode this field
    exists to prevent. `None` when unknowable (an empty handle, or a
    non-dict type)."""
    key_arity: int | None = None
    avg_record_bytes: int | None = None
    created_by: str
    source_handles: tuple[str, ...] = ()


def _infer_element_type(type: HandleType, sample: list[Any]) -> ElementType | None:
    """Classify a dict handle's values as whole records or bare single values, from
    the same sample create() already collects. Only meaningful for dicts —
    a list handle's elements and a set's members aren't "values keyed by
    something", so this returns None for them.

    Inferred rather than declared on purpose: making each producing
    operation pass its own element_type would put the burden on exactly the
    author most likely to forget, which is how join_lookup came to assume
    every index held records. Mixed samples (some records, some not) fall
    back to None — "unknown", which consumers must handle defensively —
    rather than guessing from the majority."""
    if type != "dict" or not sample:
        return None
    head = sample[:_SAMPLE_SIZE]
    if all(isinstance(v, dict) for v in head):
        return "record"
    if not any(isinstance(v, dict) for v in head):
        return "value"
    return None


def _estimate_avg_bytes(sample: list[Any]) -> int | None:
    if not sample:
        return None
    total = 0
    n = 0
    for item in islice(sample, _SAMPLE_SIZE):
        try:
            total += len(json.dumps(item, default=str).encode("utf-8"))
        except (TypeError, ValueError):
            total += len(str(item).encode("utf-8"))
        n += 1
    return round(total / n) if n else None


class DataRegistry:
    def __init__(
        self,
        limits: RegistryLimits | None = None,
        files: FileRegistry | None = None,
        *,
        privacy_mode: bool = False,
    ) -> None:
        self._limits = limits or RegistryLimits()
        self._files = files
        self._privacy_mode = privacy_mode
        self._storage: dict[str, Any] = {}
        self._meta: dict[str, DataHandle] = {}
        self._call_count = 0
        self._session_rows = 0
        self._budget_exhausted = False
        self._rows_retained: dict[str, int] = {}

    @property
    def limits(self) -> RegistryLimits:
        return self._limits

    @property
    def files(self) -> FileRegistry | None:
        return self._files

    @property
    def privacy_mode(self) -> bool:
        """Opt-in strict-privacy flag (default off,
        DESIGN.md's Optional Strict-Privacy Mode). When True, `peek`/
        `describe` redact real values (see src/dale/operations/inspect.py)
        and `dispatch.call_operation` sanitizes validation-error messages —
        the session-wide switch every privacy-sensitive read path checks."""
        return self._privacy_mode

    def create(
        self,
        type: HandleType,
        value: Any,
        *,
        name: str,
        description: str,
        created_by: str,
        source_handles: tuple[str, ...] | list[str] = (),
        value_shape: ValueShape | None = None,
        key_arity: int | None = None,
    ) -> DataHandle:
        """Register a new native collection under caller-supplied `name`,
        which becomes the handle itself — no separate internal id. Transform
        operations always create a *new* handle rather than mutating a
        source in place — this is what makes release_handle meaningful."""
        if not name.isidentifier() or keyword.iskeyword(name):
            raise InvalidParamsError(
                f"handle name {name!r} must be a valid Python identifier and not a "
                "reserved keyword",
                details={"name": name},
            )
        if name in self._storage:
            raise DuplicateHandleError(
                f"handle {name!r} already exists", details={"name": name}
            )
        if len(self._storage) >= self._limits.max_handles:
            raise RegistryLimitError(
                f"registry handle limit exceeded ({self._limits.max_handles})",
                details={"limit": self._limits.max_handles},
            )

        size = len(value)

        # `size` is the handle's *addressable* length — rows for a list, keys
        # for a dict — and that is what every LLM-facing surface should report,
        # because it is what the model indexes into. It is the wrong number for
        # resource accounting: a group_by over 100,000 records keyed on one
        # field has size 1 and retains all 100,000. Charging `size` to the
        # session budget let repeated group_by calls do work proportional to
        # input x calls while the counter barely moved. `rows_retained` is that
        # second, physical number, computed here where the value is in hand
        # rather than re-derived by a caller who would have to guess the shape.
        rows_retained = size
        if type == "dict" and value_shape == "many":
            rows_retained = sum(
                len(bucket) if isinstance(bucket, (list, tuple, set)) else 1
                for bucket in value.values()
            )

        if type == "list":
            sample: list[Any] = value
        elif type == "dict":
            values = list(islice(value.values(), _SAMPLE_SIZE))
            if value_shape == "many":
                # group_by-style: each value is itself a list of records —
                # sample flattened records, not the buckets themselves.
                sample = []
                for bucket in values:
                    sample.extend(bucket if isinstance(bucket, list) else [bucket])
            else:
                sample = values
        else:  # set
            sample = list(islice(value, _SAMPLE_SIZE))

        meta = DataHandle(
            name=name,
            type=type,
            size=size,
            description=description,
            value_shape=value_shape,
            element_type=_infer_element_type(type, sample),
            key_arity=key_arity,
            avg_record_bytes=_estimate_avg_bytes(sample),
            created_by=created_by,
            source_handles=tuple(source_handles),
        )
        self._storage[name] = value
        self._meta[name] = meta
        # Kept beside the metadata rather than on it. `DataHandle` is the
        # object surfaced to the model, and this number is for the host's
        # accounting only — putting it on the handle would send a field the
        # model has no use for on every request, and would change the frozen
        # trace baseline that scripts/capture_trace_baseline.py exists to
        # protect. Both of which it did, before this was moved.
        self._rows_retained[name] = rows_retained
        return meta

    def get(self, handle: str) -> Any:
        if handle not in self._storage:
            raise HandleNotFoundError(f"no such handle: {handle!r}", details={"handle": handle})
        return self._storage[handle]

    def meta(self, handle: str) -> DataHandle:
        if handle not in self._meta:
            raise HandleNotFoundError(f"no such handle: {handle!r}", details={"handle": handle})
        return self._meta[handle]

    def rows_retained(self, handle: str) -> int:
        """Records physically held by `handle`, as against `meta().size`'s
        addressable length.

        Equal for lists and sets. They differ for a `value_shape="many"` dict
        (group_by), where `size` is the key count: a group_by of 100,000
        records on a single-valued key has size 1 and retains all 100,000.
        Resource accounting must use this one — charging `size` let repeated
        group_by calls do work proportional to input x calls while the session
        counter barely moved."""
        return self._rows_retained.get(handle, self._meta[handle].size if handle in self._meta else 0)

    def release(self, handle: str) -> None:
        if handle not in self._storage:
            raise HandleNotFoundError(f"no such handle: {handle!r}", details={"handle": handle})
        del self._storage[handle]
        del self._meta[handle]
        self._rows_retained.pop(handle, None)

    def handle_count(self) -> int:
        return len(self._storage)

    def list_handles(self) -> list[DataHandle]:
        """All current handles' metadata — never the underlying data. Used to
        summarize registry state (e.g. for an initial system-prompt context),
        not exposed as an LLM-facing operation in this increment."""
        return list(self._meta.values())

    def record_call(self) -> None:
        """Cheap in-process partial mitigation for the resource-governance
        'runaway loop' concern. The full OS-level
        backstop (ulimit/cgroup + agent-loop max_turns) is deferred."""
        self._call_count += 1
        limit = self._limits.max_tool_calls
        if limit is not None and self._call_count > limit:
            raise ToolCallLimitError(
                f"tool call limit exceeded ({limit})",
                details={"limit": limit},
            )

    @property
    def session_rows(self) -> int:
        """Rows this session has spent so far, against `max_session_rows`.

        Read-only by construction: there is no setter, and nothing on the
        LLM-facing operation surface reaches it. An operation that could reset
        its own budget would be the same defect as a confirm flag that opens
        its own gate."""
        return self._session_rows

    def record_work(self, rows: int, *, projected: bool = False) -> None:
        """Charge `rows` against the session budget, or raise if it is spent.

        Called twice per operation, and both are load-bearing:

        - `projected=True` **before** execution, with the cost estimate. Without
          this the budget is only ever discovered to be blown after the memory
          has already been allocated, which is a report, not a limit. The
          projection is not retained — the estimate is an approximation
          (see cost.py) and only the real figure should accumulate.
        - `projected=False` **after** execution, with the rows actually
          produced. This is the path operations with no `cost_estimator` take,
          and it is what closes the many-cheap-calls gap: every operation pays,
          estimator or not.

        Raises rather than returning a status. See SessionBudgetExceededError
        for why that asymmetry with the per-operation refusals is deliberate."""
        prospective = self._session_rows + max(rows, 0)
        # Accounting and enforcement are separate on purpose. `max_session_rows
        # = None` turns off the *limit*, not the *counter*: it exists for an
        # invoker doing its own accounting, and a counter that stopped counting
        # would leave that invoker nothing to account with.
        limit = self._limits.max_session_rows

        # Exhaustion is terminal, and has to be, because the first version of
        # this method raised *before* recording anything. The counter therefore
        # never advanced past a refusal, the budget sat permanently below the
        # limit, and the identical refusal could be produced forever — each
        # attempt doing its full work first. A budget that refuses without ever
        # counting the refusal is a report, not a limit.
        if self._budget_exhausted:
            raise SessionBudgetExceededError(
                f"session row budget exhausted ({limit:,} rows)"
                if limit is not None
                else "session row budget exhausted",
                details={"limit": limit, "spent": self._session_rows},
            )
        if limit is not None and prospective > limit:
            self._budget_exhausted = True
            # Saturate rather than leave the counter short: the work this call
            # represents was either done or refused, and in both cases the
            # session is finished. Reporting it as still having headroom would
            # be the same lie the flag exists to stop.
            self._session_rows = limit
            raise SessionBudgetExceededError(
                f"session row budget exhausted ({limit:,} rows)",
                details={"limit": limit, "spent": prospective},
            )
        if not projected:
            self._session_rows = prospective

    def materialize(self, handle: str) -> Any:
        """Test/dev-only full-value accessor. NOT part of the LLM-facing
        operation surface — bypasses peek/describe output caps. Used only to
        assert ground truth in tests."""
        return self.get(handle)
