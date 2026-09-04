"""Validates the "exact for row count" claim empirically, not just in prose — a deliberately adversarial fan-out fixture plus a companion
common-case fixture asserting no false-positive trigger.
"""

from __future__ import annotations

import json

import pydantic
import pytest

from dale.dispatch import call_operation
from dale.errors import SessionBudgetExceededError
from dale.registry import DataRegistry, RegistryLimits


def _live_tool_schemas() -> str:
    """The model's real tool surface, serialized — read off `build_tools`
    rather than reasoned about, so "the limits are not exposed to the model"
    stays checked against what is actually sent."""
    pytest.importorskip("pydantic_ai")
    from dale.agent import ActionLog, build_tools

    return json.dumps(
        [t.function_schema.json_schema for t in build_tools(ActionLog())], default=str
    )


def _make_registry(max_result_rows: int, **limits) -> DataRegistry:
    return DataRegistry(limits=RegistryLimits(max_result_rows=max_result_rows, **limits))


def _fanout_registry(max_result_rows: int, *, base_rows: int = 10, **limits) -> DataRegistry:
    """The 10x10 (or base_rows x 10) fan-out shape the tests above use: a base
    whose every row shares one key with a grouped index, so the join's exact
    row estimate is base_rows * 10."""
    reg = _make_registry(max_result_rows, **limits)
    reg.create(
        "list", [{"k": "shared"}] * base_rows, name="base", description="d", created_by="fixture"
    )
    reg.create(
        "list",
        [{"k": "shared", "v": i} for i in range(10)],
        name="events",
        description="d",
        created_by="fixture",
    )
    call_operation(
        reg,
        "group_by",
        {"handle": "events", "key_fields": ["k"], "name": "grouped", "description": "d"},
    )
    return reg


def _join(reg: DataRegistry, *, name: str = "joined", **extra) -> object:
    params = {
        "base_handle": "base",
        "index_handle": "grouped",
        "on": ["k"],
        "how": "inner",
        "name": name,
        "description": "d",
    }
    params.update(extra)
    return call_operation(reg, "join_lookup", params)


def test_join_fanout_triggers_cost_gate_exceeded_with_exact_estimate():
    reg = _make_registry(max_result_rows=50)

    base = reg.create(
        "list", [{"k": "shared"}] * 10, name="base", description="d", created_by="fixture"
    )
    events = reg.create(
        "list",
        [{"k": "shared", "v": i} for i in range(10)],
        name="events",
        description="d",
        created_by="fixture",
    )
    grouped = call_operation(
        reg,
        "group_by",
        {"handle": events.name, "key_fields": ["k"], "name": "grouped", "description": "d"},
    )

    handles_before = reg.handle_count()
    out = call_operation(
        reg,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": grouped.handle.name,
            "on": ["k"],
            "how": "inner",
            "name": "joined",
            "description": "d",
        },
    )

    assert out.status == "cost_gate_exceeded"
    assert out.estimate.estimated_rows == 100  # 10 base records x 10-record bucket each
    assert out.estimate.exceeds_threshold is True
    assert reg.handle_count() == handles_before  # no handle was created


def test_join_fanout_confirm_produces_actual_size_matching_estimate():
    reg = _make_registry(max_result_rows=50)

    base = reg.create(
        "list", [{"k": "shared"}] * 10, name="base", description="d", created_by="fixture"
    )
    events = reg.create(
        "list",
        [{"k": "shared", "v": i} for i in range(10)],
        name="events",
        description="d",
        created_by="fixture",
    )
    grouped = call_operation(
        reg,
        "group_by",
        {"handle": events.name, "key_fields": ["k"], "name": "grouped", "description": "d"},
    )

    out = call_operation(
        reg,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": grouped.handle.name,
            "on": ["k"],
            "how": "inner",
            "confirm": True,
            "name": "joined",
            "description": "d",
        },
    )

    assert out.status == "ok"
    assert out.handle.size == 100  # matches the earlier exact estimate


def test_unique_keyed_join_does_not_false_positive():
    reg = _make_registry(max_result_rows=50)

    base = reg.create(
        "list",
        [{"k": f"key{i}"} for i in range(20)],
        name="base",
        description="d",
        created_by="fixture",
    )
    catalog = reg.create(
        "list",
        [{"k": f"key{i}", "name": f"n{i}"} for i in range(20)],
        name="catalog",
        description="d",
        created_by="fixture",
    )
    indexed = call_operation(
        reg,
        "index_by",
        {"handle": catalog.name, "key_fields": ["k"], "name": "indexed", "description": "d"},
    )

    out = call_operation(
        reg,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": indexed.handle.name,
            "on": ["k"],
            "how": "left",
            "name": "joined",
            "description": "d",
        },
    )

    assert out.status == "ok"
    assert out.handle.size == 20


# --- E0: the gate is host-owned, not model-owned ---------------------------
#
# What these pin down is a single claim in notes/paper/threat_model.md: that an
# oversized request "is refused". Before E0 the code refused it *unless the
# caller set confirm=True*, and the caller is the untrusted model — so the
# control was advisory against exactly the adversary the threat model posits.
# Reviewer §2 asked "who may confirm, and can the untrusted model simply do
# so?" These are the tests that make the answer no.


def test_confirm_cannot_cross_the_hard_ceiling():
    """The regression that matters. `confirm=True` opens the soft gate and
    nothing above it."""
    reg = _fanout_registry(max_result_rows=50, hard_max_result_rows=80)

    out = _join(reg, confirm=True)

    assert out.status == "cost_limit_exceeded"
    assert out.estimate.estimated_rows == 100
    # Refused means refused: no handle was created, so the rows do not exist.
    assert not any(m.name == "joined" for m in reg.list_handles())


def test_confirm_still_works_inside_the_soft_band():
    """The other half, and the reason this is a band rather than a single
    ceiling: a fix that refused everything would be safe and useless."""
    reg = _fanout_registry(max_result_rows=50, hard_max_result_rows=1_000)

    assert _join(reg, name="refused").status == "cost_gate_exceeded"
    out = _join(reg, name="joined", confirm=True)
    assert out.status == "ok"
    assert out.handle.size == 100


def test_the_hard_ceiling_is_checked_before_confirm_is_consulted():
    """Order matters structurally, not just behaviourally: if `confirm` were
    consulted first the ceiling would be one refactor away from being
    overridable again. Asserted by showing an unconfirmed call over the hard
    limit reports the *hard* status, never the soft one."""
    reg = _fanout_registry(max_result_rows=50, hard_max_result_rows=80)
    assert _join(reg).status == "cost_limit_exceeded"


def test_session_budget_accumulates_across_individually_legal_calls():
    """threat_model.md's "Availability within budget" case: every call is
    modest and passes its own gate, but they add up. This is the gap the
    per-operation limits structurally cannot see."""
    reg = _fanout_registry(max_result_rows=1_000, base_rows=1, max_session_rows=45)

    # Each join is 10 rows — far under the per-op threshold — so the only
    # thing that can ever stop this loop is the session budget.
    assert _join(reg, name="j1").status == "ok"
    assert _join(reg, name="j2").status == "ok"
    assert reg.session_rows > 0

    with pytest.raises(SessionBudgetExceededError):
        for i in range(50):
            _join(reg, name=f"overrun{i}")


def test_exhausting_the_budget_is_terminal_not_repeatable():
    """Found by security review, 2026-09-03.

    The first version raised *before* recording, so a refused call never
    advanced the counter: the session sat permanently below the limit and the
    same refusal could be produced forever, each attempt doing its full work
    first. A budget that refuses without counting the refusal is a report, not
    a limit."""
    reg = _fanout_registry(max_result_rows=1_000, base_rows=1, max_session_rows=45)
    for i in range(20):
        try:
            _join(reg, name=f"v{i}")
        except SessionBudgetExceededError:
            break
    else:
        pytest.fail("the budget never refused anything")

    spent_at_refusal = reg.session_rows
    # Every subsequent call refuses too, and the counter does not drift.
    for i in range(5):
        with pytest.raises(SessionBudgetExceededError):
            _join(reg, name=f"after{i}")
    assert reg.session_rows == spent_at_refusal


def test_a_refused_call_leaves_no_readable_handle():
    """Refused means refused. Leaving the handle alive would let a model read
    the result of a call the host declined to pay for, just by peeking at it
    afterwards — which the first version did, because the charge happened
    after registry.create() had already committed the value."""
    reg = _fanout_registry(max_result_rows=1_000, base_rows=1, max_session_rows=45)
    created = []
    for i in range(20):
        try:
            _join(reg, name=f"v{i}")
            created.append(f"v{i}")
        except SessionBudgetExceededError:
            refused = f"v{i}"
            break
    else:
        pytest.fail("the budget never refused anything")

    alive = {m.name for m in reg.list_handles()}
    assert refused not in alive
    assert set(created) <= alive  # the calls that were paid for survive


def test_the_hard_ceiling_binds_operations_that_have_no_cost_estimator():
    """Found by security review, 2026-09-03.

    The ceiling check sat inside `if spec.cost_estimator is not None`, and only
    two of seventeen operations have an estimator. flatten_json multiplies rows
    and has none, so it produced 5,000 rows against a ceiling of 100 — fifty
    times a limit documented as absolute."""
    reg = DataRegistry(
        limits=RegistryLimits(
            max_result_rows=50, hard_max_result_rows=100, max_session_rows=None
        )
    )
    reg.create(
        "list",
        [{"id": i, "items": [{"x": j} for j in range(50)]} for i in range(100)],
        name="src",
        description="nested",
        created_by="fixture",
    )
    out = call_operation(
        reg,
        "flatten_json",
        {
            "handle": "src",
            "path": ["items"],
            "carry_fields": ["id"],
            "name": "blown",
            "description": "d",
        },
    )
    assert out.status == "cost_limit_exceeded"
    assert not any(m.name == "blown" for m in reg.list_handles())


def test_group_by_is_charged_its_retained_rows_not_its_key_count():
    """Found by security review, 2026-09-03.

    A dict handle's `size` is its key count. group_by of 100,000 records on a
    single-valued key has size 1 and retains all 100,000, so charging `size`
    let repeated group_by calls do work proportional to input x calls while the
    counter barely moved."""
    reg = DataRegistry(limits=RegistryLimits(max_session_rows=None))
    reg.create(
        "list",
        [{"k": "same", "v": i} for i in range(500)],
        name="src",
        description="d",
        created_by="fixture",
    )
    before = reg.session_rows
    out = call_operation(
        reg,
        "group_by",
        {"handle": "src", "key_fields": ["k"], "name": "grouped", "description": "d"},
    )
    assert out.handle.size == 1  # one key, as the model sees it
    assert reg.rows_retained("grouped") == 500  # what it actually holds
    assert reg.session_rows == before + 500


def test_operations_without_an_estimator_still_pay_into_the_budget():
    """Otherwise the budget would be trivially evadable by preferring the
    operations that have no cost estimator — which are most of them."""
    reg = _make_registry(max_result_rows=1_000, max_session_rows=None)
    reg.create(
        "list", [{"n": i} for i in range(10)], name="src", description="d", created_by="fixture"
    )
    before = reg.session_rows
    out = call_operation(
        reg,
        "sort_by",
        {"handle": "src", "keys": [{"field": "n"}], "name": "sorted", "description": "d"},
    )
    assert out.status == "ok"
    # sort_by is `bounded_by_input` and has no estimator, so the pre-execution
    # charge never runs for it; the post-execution one is what records it.
    assert reg.session_rows == before + 10


def test_the_session_budget_is_on_by_default():
    """A safety property that ships switched off is a property of one
    deployment, not of the system — and could not be claimed in the paper."""
    assert RegistryLimits().max_session_rows is not None
    assert RegistryLimits().hard_max_result_rows > RegistryLimits().max_result_rows


def test_default_limits_do_not_disturb_ordinary_work():
    """The ceiling exists to bound an adversary, not to interfere with real
    use. Nothing in the eval suite approaches these numbers."""
    reg = _fanout_registry(max_result_rows=50)  # defaults for the two new limits
    assert _join(reg, confirm=True).status == "ok"


def test_the_model_cannot_reach_the_limits_that_bind_it():
    """The whole design rests on RegistryLimits being host-owned. If it were
    mutable, or appeared in a tool schema, the model could raise its own
    ceiling and every test above would be theatre."""
    reg = _make_registry(max_result_rows=50)
    with pytest.raises(pydantic.ValidationError):
        reg.limits.hard_max_result_rows = 10**9  # frozen model

    schemas = _live_tool_schemas()
    for field in ("hard_max_result_rows", "max_session_rows", "max_result_rows"):
        assert field not in schemas


def test_bounded_by_input_operations_have_no_estimator():
    """filter_where/compute_field/sort_by are provably output<=input — they
    must be marked bounded_by_input rather than silently missing coverage."""
    from dale.catalog import get_operation

    for name in ("filter_where", "compute_field", "sort_by", "index_by", "group_by", "window_flag"):
        spec = get_operation(name)
        assert spec.bounded_by_input is True
        assert spec.cost_estimator is None

    for name in ("join_lookup", "graph_walk_resolve"):
        spec = get_operation(name)
        assert spec.cost_estimator is not None
        assert spec.bounded_by_input is False
