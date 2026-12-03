from __future__ import annotations

import itertools
import json

import pytest
from pydantic import BaseModel

import dale
from dale.catalog import register_operation
from dale.dispatch import call_operation
from dale.errors import (
    DaleError,
    DuplicateKeyError,
    ExportError,
    FieldNotFoundError,
    FileNotRegisteredError,
    HandleNotFoundError,
    InternalError,
    InvalidParamsError,
    LoadError,
    OperationNotFoundError,
    TypeMismatchError,
)
from dale.operations.inspect import _DESCRIBE_MAX_BYTES, _PEEK_MAX_BYTES
from dale.registry import DataRegistry, RegistryLimits

_fixture_counter = itertools.count(1)


def _fixture_name() -> str:
    return f"fixture_{next(_fixture_counter)}"


def _load_records(registry, records, created_by="fixture", description="test fixture data"):
    return registry.create(
        "list", records, name=_fixture_name(), description=description, created_by=created_by
    )


# --- load_csv --------------------------------------------------------------


def test_load_csv_infers_types(registry, write_csv):
    file = write_csv(
        "data.csv",
        [
            {"id": "1", "name": "a", "price": "9.99", "note": ""},
            {"id": "2", "name": "b", "price": "5", "note": "x"},
        ],
    )
    out = call_operation(
        registry, "load_csv", {"file": file, "name": "rows", "description": "loaded csv"}
    )
    assert out.status == "ok"
    rows = registry.materialize(out.handle.name)
    assert rows[0] == {"id": 1, "name": "a", "price": 9.99, "note": None}
    assert rows[1] == {"id": 2, "name": "b", "price": 5, "note": "x"}


def test_load_csv_unregistered_name_raises(registry):
    with pytest.raises(FileNotRegisteredError):
        call_operation(
            registry, "load_csv", {"file": "nope", "name": "rows", "description": "d"}
        )


def test_load_csv_no_file_registry_configured_raises():
    bare_registry = DataRegistry()  # no files=FileRegistry() at all
    with pytest.raises(FileNotRegisteredError):
        call_operation(
            bare_registry, "load_csv", {"file": "anything", "name": "rows", "description": "d"}
        )


def test_load_csv_registered_file_later_missing_raises_load_error(registry, write_csv, tmp_path):
    file = write_csv("gone.csv", [{"id": "1"}])
    (tmp_path / "gone.csv").unlink()  # registered, but the real file is gone by load time
    with pytest.raises(LoadError):
        call_operation(
            registry, "load_csv", {"file": file, "name": "rows", "description": "d"}
        )


# --- load_json ---------------------------------------------------------


def test_load_json_top_level_array_becomes_list_handle(registry, write_json):
    file = write_json("orders.json", [{"id": 1, "total": 9.99}, {"id": 2, "total": 5}])
    out = call_operation(
        registry, "load_json", {"file": file, "name": "orders", "description": "orders"}
    )
    assert out.status == "ok"
    assert out.handle.type == "list"
    rows = registry.materialize(out.handle.name)
    assert rows == [{"id": 1, "total": 9.99}, {"id": 2, "total": 5}]


def test_load_json_top_level_object_becomes_dict_handle(registry, write_json):
    file = write_json("config.json", {"a": 1, "b": {"nested": True}})
    out = call_operation(
        registry, "load_json", {"file": file, "name": "config", "description": "config"}
    )
    assert out.status == "ok"
    assert out.handle.type == "dict"
    data = registry.materialize(out.handle.name)
    assert data == {"a": 1, "b": {"nested": True}}


def test_load_json_preserves_nested_structure(registry, write_json):
    file = write_json(
        "orders.json",
        [{"id": 1, "customer": {"email": "a@example.com"}, "items": [{"sku": "x"}]}],
    )
    out = call_operation(
        registry, "load_json", {"file": file, "name": "orders", "description": "orders"}
    )
    rows = registry.materialize(out.handle.name)
    assert rows[0]["customer"] == {"email": "a@example.com"}
    assert rows[0]["items"] == [{"sku": "x"}]


def test_load_json_scalar_top_level_raises_load_error(registry, write_json):
    file = write_json("scalar.json", 42)
    with pytest.raises(LoadError):
        call_operation(
            registry, "load_json", {"file": file, "name": "scalar", "description": "d"}
        )


def test_load_json_malformed_raises_load_error(registry, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not valid json", encoding="utf-8")
    registry.files.register("bad.json", path)
    with pytest.raises(LoadError):
        call_operation(
            registry, "load_json", {"file": "bad.json", "name": "bad", "description": "d"}
        )


def test_load_json_unregistered_name_raises(registry):
    with pytest.raises(FileNotRegisteredError):
        call_operation(
            registry, "load_json", {"file": "nope", "name": "n", "description": "d"}
        )


def test_load_json_no_file_registry_configured_raises():
    bare_registry = DataRegistry()  # no files=FileRegistry() at all
    with pytest.raises(FileNotRegisteredError):
        call_operation(
            bare_registry, "load_json", {"file": "anything", "name": "n", "description": "d"}
        )


def test_load_json_registered_file_later_missing_raises_load_error(registry, write_json, tmp_path):
    file = write_json("gone.json", [{"id": 1}])
    (tmp_path / "gone.json").unlink()
    with pytest.raises(LoadError):
        call_operation(
            registry, "load_json", {"file": file, "name": "n", "description": "d"}
        )


def test_load_json_remove_envelope_unwraps_single_list_key(registry, write_json):
    file = write_json(
        "sf.json",
        {"totalSize": 2, "done": True, "records": [{"Id": "1"}, {"Id": "2"}]},
    )
    out = call_operation(
        registry,
        "load_json",
        {"file": file, "remove_envelope": True, "name": "records", "description": "d"},
    )
    assert out.status == "ok"
    assert out.handle.type == "list"
    rows = registry.materialize(out.handle.name)
    assert rows == [{"Id": "1"}, {"Id": "2"}]


def test_load_json_remove_envelope_false_keeps_dict_handle(registry, write_json):
    file = write_json("sf.json", {"totalSize": 1, "records": [{"Id": "1"}]})
    out = call_operation(
        registry, "load_json", {"file": file, "name": "sf", "description": "d"}
    )
    assert out.handle.type == "dict"


def test_load_json_remove_envelope_on_bare_array_is_a_no_op(registry, write_json):
    file = write_json("orders.json", [{"id": 1}])
    out = call_operation(
        registry,
        "load_json",
        {"file": file, "remove_envelope": True, "name": "orders", "description": "d"},
    )
    assert out.handle.type == "list"
    assert registry.materialize(out.handle.name) == [{"id": 1}]


def test_load_json_remove_envelope_multiple_list_keys_raises(registry, write_json):
    file = write_json("bad.json", {"gold": ["a", "b"], "silver": ["c"]})
    with pytest.raises(LoadError):
        call_operation(
            registry,
            "load_json",
            {"file": file, "remove_envelope": True, "name": "bad", "description": "d"},
        )


def test_load_json_remove_envelope_no_list_key_raises(registry, write_json):
    file = write_json("bad.json", {"id": "1", "name": "a"})
    with pytest.raises(LoadError):
        call_operation(
            registry,
            "load_json",
            {"file": file, "remove_envelope": True, "name": "bad", "description": "d"},
        )


def test_load_json_remove_envelope_nested_dict_sibling_raises(registry, write_json):
    file = write_json("ticket.json", {"id": "T-1", "comments": ["hi"], "reporter": {"name": "a"}})
    with pytest.raises(LoadError):
        call_operation(
            registry,
            "load_json",
            {"file": file, "remove_envelope": True, "name": "ticket", "description": "d"},
        )


# --- export_handle -----------------------------------------------------


def test_export_handle_writes_csv_for_list(registry, tmp_path):
    handle = _load_records(registry, [{"name": "Alice", "age": 34}, {"name": "Bob", "age": 29}])
    dest = tmp_path / "out.csv"
    registry.files.register_output("out.csv", dest)

    out = call_operation(
        registry, "export_handle", {"handle": handle.name, "destination": "out.csv"}
    )
    assert out.status == "ok"
    assert out.result == {
        "handle": handle.name,
        "destination": "out.csv",
        "format": "csv",
        "rows": 2,
    }
    assert dest.read_text() == "name,age\nAlice,34\nBob,29\n"


def test_export_handle_infers_json_from_destination_extension_for_list(registry, tmp_path):
    handle = _load_records(registry, [{"name": "Alice"}])
    dest = tmp_path / "out.json"
    registry.files.register_output("out.json", dest)

    out = call_operation(
        registry, "export_handle", {"handle": handle.name, "destination": "out.json"}
    )
    assert out.result["format"] == "json"
    assert '"name": "Alice"' in dest.read_text()


def test_export_handle_defaults_to_json_for_dict_handle(registry, tmp_path):
    handle = registry.create(
        "dict",
        {"a": 1, "b": 2},
        name=_fixture_name(),
        description="d",
        created_by="fixture",
        value_shape="one",
        key_arity=1,
    )
    dest = tmp_path / "out.data"  # no recognized extension -> falls back to type default
    registry.files.register_output("out.data", dest)

    out = call_operation(
        registry, "export_handle", {"handle": handle.name, "destination": "out.data"}
    )
    assert out.result["format"] == "json"
    assert dest.read_text() == '{\n  "a": 1,\n  "b": 2\n}'


def test_export_handle_csv_requested_for_dict_raises(registry, tmp_path):
    handle = registry.create(
        "dict",
        {"a": 1},
        name=_fixture_name(),
        description="d",
        created_by="fixture",
        value_shape="one",
        key_arity=1,
    )
    registry.files.register_output("out.csv", tmp_path / "out.csv")
    with pytest.raises(TypeMismatchError):
        call_operation(
            registry,
            "export_handle",
            {"handle": handle.name, "destination": "out.csv", "format": "csv"},
        )


def test_export_handle_unregistered_destination_raises(registry):
    handle = _load_records(registry, [{"name": "Alice"}])
    with pytest.raises(FileNotRegisteredError):
        call_operation(
            registry, "export_handle", {"handle": handle.name, "destination": "nope.csv"}
        )


def test_export_handle_no_file_registry_configured_raises():
    bare_registry = DataRegistry()
    handle = _load_records(bare_registry, [{"name": "Alice"}])
    with pytest.raises(FileNotRegisteredError):
        call_operation(
            bare_registry, "export_handle", {"handle": handle.name, "destination": "out.csv"}
        )


def test_export_handle_write_failure_raises_export_error(registry, tmp_path):
    handle = _load_records(registry, [{"name": "Alice"}])
    # Register a destination whose parent exists now but is removed before export runs,
    # so the write itself fails (distinct from the destination never being registered).
    subdir = tmp_path / "gone"
    subdir.mkdir()
    dest = subdir / "out.csv"
    registry.files.register_output("out.csv", dest)
    subdir.rmdir()

    with pytest.raises(ExportError):
        call_operation(registry, "export_handle", {"handle": handle.name, "destination": "out.csv"})


# --- filter_where ------------------------------------------------------


def test_filter_where(registry):
    meta = _load_records(registry, [{"qty": 5}, {"qty": 0}, {"qty": 10}])
    out = call_operation(
        registry,
        "filter_where",
        {
            "handle": meta.name,
            "predicate": {"field": "qty", "op": ">", "value": 0},
            "name": "positive_qty",
            "description": "d",
        },
    )
    assert out.status == "ok"
    assert registry.materialize(out.handle.name) == [{"qty": 5}, {"qty": 10}]


def test_filter_where_is_null(registry):
    meta = _load_records(registry, [{"qty": 5}, {"qty": None}, {}])
    out = call_operation(
        registry,
        "filter_where",
        {
            "handle": meta.name,
            "predicate": {"field": "qty", "op": "is_null"},
            "name": "missing_qty",
            "description": "d",
        },
    )
    assert out.status == "ok"
    assert registry.materialize(out.handle.name) == [{"qty": None}, {}]


def test_filter_where_on_dict_handle_raises(registry):
    meta = registry.create(
        "dict", {"a": 1}, name=_fixture_name(), description="d", created_by="fixture"
    )
    with pytest.raises(TypeMismatchError):
        call_operation(
            registry,
            "filter_where",
            {
                "handle": meta.name,
                "predicate": {"field": "x", "op": "==", "value": 1},
                "name": "n",
                "description": "d",
            },
        )


# --- compute_field -------------------------------------------------------


def test_compute_field(registry):
    meta = _load_records(registry, [{"price": 10, "cost": 4}])
    out = call_operation(
        registry,
        "compute_field",
        {
            "handle": meta.name,
            "as": "margin",
            "op": "subtract",
            "left": {"field": "price"},
            "right": {"field": "cost"},
            "name": "with_margin",
            "description": "d",
        },
    )
    assert registry.materialize(out.handle.name) == [
        {"price": 10, "cost": 4, "margin": 6}
    ]


# --- sort_by -------------------------------------------------------------


def test_sort_by_single_key_desc(registry):
    meta = _load_records(registry, [{"x": 1}, {"x": 3}, {"x": 2}])
    out = call_operation(
        registry,
        "sort_by",
        {
            "handle": meta.name,
            "keys": [{"field": "x", "order": "desc"}],
            "name": "sorted",
            "description": "d",
        },
    )
    assert [r["x"] for r in registry.materialize(out.handle.name)] == [3, 2, 1]


def test_sort_by_nulls_last_regardless_of_direction(registry):
    meta = _load_records(registry, [{"x": 2}, {"x": None}, {"x": 1}])
    out = call_operation(
        registry,
        "sort_by",
        {
            "handle": meta.name,
            "keys": [{"field": "x", "order": "asc"}],
            "name": "sorted",
            "description": "d",
        },
    )
    assert [r["x"] for r in registry.materialize(out.handle.name)] == [1, 2, None]


def test_sort_by_multi_key_stable():
    reg = DataRegistry()
    meta = _load_records(
        reg, [{"a": 1, "b": 2}, {"a": 1, "b": 1}, {"a": 0, "b": 5}]
    )
    out = call_operation(
        reg,
        "sort_by",
        {
            "handle": meta.name,
            "keys": [{"field": "a", "order": "asc"}, {"field": "b", "order": "asc"}],
            "name": "sorted",
            "description": "d",
        },
    )
    result = [(r["a"], r["b"]) for r in reg.materialize(out.handle.name)]
    assert result == [(0, 5), (1, 1), (1, 2)]


# --- index_by / group_by (composite keys) -----------------------------


def test_index_by_single_key(registry):
    meta = _load_records(registry, [{"sku": "A", "qty": 1}, {"sku": "B", "qty": 2}])
    out = call_operation(
        registry,
        "index_by",
        {"handle": meta.name, "key_fields": ["sku"], "name": "by_sku", "description": "d"},
    )
    assert out.handle.value_shape == "one"
    assert out.handle.key_arity == 1
    indexed = registry.materialize(out.handle.name)
    assert indexed["A"] == {"sku": "A", "qty": 1}


def test_index_by_composite_key(registry):
    meta = _load_records(
        registry,
        [
            {"supplier": "acme", "sku": "A", "price": 10},
            {"supplier": "acme", "sku": "B", "price": 20},
        ],
    )
    out = call_operation(
        registry,
        "index_by",
        {
            "handle": meta.name,
            "key_fields": ["supplier", "sku"],
            "name": "by_supplier_sku",
            "description": "d",
        },
    )
    assert out.handle.key_arity == 2
    indexed = registry.materialize(out.handle.name)
    assert indexed[("acme", "A")]["price"] == 10


def test_index_by_duplicate_key_raises(registry):
    meta = _load_records(registry, [{"sku": "A"}, {"sku": "A"}])
    with pytest.raises(DuplicateKeyError):
        call_operation(
            registry,
            "index_by",
            {"handle": meta.name, "key_fields": ["sku"], "name": "by_sku", "description": "d"},
        )


def test_index_by_missing_field_raises(registry):
    meta = _load_records(registry, [{"sku": "A"}, {"other": "B"}])
    with pytest.raises(FieldNotFoundError):
        call_operation(
            registry,
            "index_by",
            {"handle": meta.name, "key_fields": ["sku"], "name": "by_sku", "description": "d"},
        )


def test_group_by_composite_key(registry):
    meta = _load_records(
        registry,
        [
            {"region": "west", "sku": "A", "qty": 1},
            {"region": "west", "sku": "A", "qty": 2},
            {"region": "east", "sku": "A", "qty": 5},
        ],
    )
    out = call_operation(
        registry,
        "group_by",
        {
            "handle": meta.name,
            "key_fields": ["region", "sku"],
            "name": "by_region_sku",
            "description": "d",
        },
    )
    assert out.handle.value_shape == "many"
    grouped = registry.materialize(out.handle.name)
    assert len(grouped[("west", "A")]) == 2
    assert len(grouped[("east", "A")]) == 1


# --- join_lookup -----------------------------------------------------


def test_join_lookup_left_keeps_unmatched(registry):
    base = _load_records(registry, [{"sku": "A", "qty": 5}, {"sku": "B", "qty": 3}])
    catalog = _load_records(registry, [{"sku": "A", "name": "Widget"}])
    idx = call_operation(
        registry,
        "index_by",
        {"handle": catalog.name, "key_fields": ["sku"], "name": "catalog_idx", "description": "d"},
    )
    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": idx.handle.name,
            "on": ["sku"],
            "how": "left",
            "name": "joined",
            "description": "d",
        },
    )
    result = registry.materialize(out.handle.name)
    assert result[0] == {"sku": "A", "qty": 5, "name": "Widget"}
    assert result[1] == {"sku": "B", "qty": 3}


def test_join_lookup_inner_drops_unmatched(registry):
    base = _load_records(registry, [{"sku": "A"}, {"sku": "B"}])
    catalog = _load_records(registry, [{"sku": "A", "name": "Widget"}])
    idx = call_operation(
        registry,
        "index_by",
        {"handle": catalog.name, "key_fields": ["sku"], "name": "catalog_idx", "description": "d"},
    )
    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": idx.handle.name,
            "on": ["sku"],
            "how": "inner",
            "name": "joined",
            "description": "d",
        },
    )
    result = registry.materialize(out.handle.name)
    assert len(result) == 1
    assert result[0]["sku"] == "A"


def test_join_lookup_with_group_by_fanout(registry):
    base = _load_records(registry, [{"sku": "A"}])
    events = _load_records(
        registry, [{"sku": "A", "event": "click"}, {"sku": "A", "event": "view"}]
    )
    grouped = call_operation(
        registry,
        "group_by",
        {"handle": events.name, "key_fields": ["sku"], "name": "events_by_sku", "description": "d"},
    )
    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": grouped.handle.name,
            "on": ["sku"],
            "how": "inner",
            "fields": ["event"],
            "name": "joined",
            "description": "d",
        },
    )
    result = registry.materialize(out.handle.name)
    assert len(result) == 2
    assert {r["event"] for r in result} == {"click", "view"}


def test_join_lookup_wrong_index_type_raises(registry):
    base = _load_records(registry, [{"sku": "A"}])
    not_a_dict = _load_records(registry, [{"sku": "A"}])
    with pytest.raises(TypeMismatchError):
        call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": not_a_dict.name,
                "on": ["sku"],
                "name": "joined",
                "description": "d",
            },
        )


# --- join_lookup against a scalar-valued index ---------------------------
#
# Regression set for the bug where join_lookup assumed every index value was
# a record. A value_field reduce_by index holds bare values, so `if f in matched`
# raised TypeError, which dispatch sanitized into an unactionable
# INTERNAL_ERROR -- an INTERNAL_ERROR always means a missing precondition.


def _usage_marker_index(registry, present_keys, name_suffix="idx"):
    """The exact shape reduce_by with a value_field produces: one bare value per key."""
    events = _load_records(registry, [{"account_id": k, "mark": 1} for k in present_keys])
    out = call_operation(
        registry,
        "reduce_by",
        {
            "handle": events.name,
            "key_fields": ["account_id"],
            "value_field": "mark",
            "order_by": [{"field": "mark", "ranking": [1]}],
            "name": f"usage_{name_suffix}",
            "description": "one marker per account",
        },
    )
    return out.handle


def test_registry_infers_element_type_record_vs_value(registry):
    records = _load_records(registry, [{"account_id": "A", "mark": 1}])
    by_key = call_operation(
        registry,
        "index_by",
        {"handle": records.name, "key_fields": ["account_id"], "name": "i", "description": "d"},
    )
    assert by_key.handle.element_type == "record"

    scalar_index = _usage_marker_index(registry, ["A"], name_suffix="vt")
    assert scalar_index.element_type == "value"
    # value_shape says arity and is identical for both -- which is precisely
    # why element_type has to exist separately.
    assert by_key.handle.value_shape == scalar_index.value_shape == "one"


def test_every_dict_producer_declares_the_split_shape_vocabulary(registry):
    """All three dict-producing operations, side by side, against both fields.

    Before the rename both fields could read `"scalar"` and it meant two
    unrelated things — arity on `value_shape`, value-not-record on
    `element_type`. Reading one as if it were the other is what made
    join_lookup crash on a value-valued index. The vocabularies are now
    disjoint, and the only way to keep them disjoint is to assert the full
    3x2 grid in one place: a producer that regressed to the other field's
    literal fails here rather than several layers downstream inside a
    consumer.

    index_by and reduce_by(value_field=...) are the pair that matters — identical
    `value_shape`, different `element_type`. group_by is the only `"many"`.
    """
    records = _load_records(
        registry, [{"account_id": "A", "mark": 1}, {"account_id": "B", "mark": 1}]
    )

    indexed = call_operation(
        registry,
        "index_by",
        {"handle": records.name, "key_fields": ["account_id"], "name": "ix", "description": "d"},
    ).handle
    grouped = call_operation(
        registry,
        "group_by",
        {"handle": records.name, "key_fields": ["account_id"], "name": "gp", "description": "d"},
    ).handle
    reduced = call_operation(
        registry,
        "reduce_by",
        {
            "handle": records.name,
            "key_fields": ["account_id"],
            "value_field": "mark",
            "order_by": [{"field": "mark", "ranking": [1]}],
            "name": "pr",
            "description": "d",
        },
    ).handle

    assert (indexed.value_shape, indexed.element_type) == ("one", "record")
    assert (grouped.value_shape, grouped.element_type) == ("many", "record")
    assert (reduced.value_shape, reduced.element_type) == ("one", "value")

    # Disjointness, stated rather than left to be read off the tuples above:
    # no arity literal may ever appear as an element type, or vice versa.
    shapes = {h.value_shape for h in (indexed, grouped, reduced)}
    elements = {h.element_type for h in (indexed, grouped, reduced)}
    assert shapes == {"one", "many"}
    assert elements == {"record", "value"}
    assert not shapes & elements


def test_join_lookup_reads_each_shape_field_for_its_own_purpose(registry):
    """The consumer side of the same split, all three index shapes through one
    call each.

    join_lookup reads `value_shape` to decide whether a matched entry is one
    thing or a bucket to fan out over, and `element_type` to decide whether
    that thing has fields to read or is a bare value to bind. Those are two
    independent decisions, and index_by vs reduce_by differ only in the
    second — so a join that consulted the wrong field would still produce
    plausible output for index_by and group_by and fail only on
    reduce_by, which is precisely how the original bug hid. One base
    record, three joins, three distinguishable results."""
    base = _load_records(registry, [{"account_id": "A"}])
    dupes = _load_records(
        registry,
        [
            {"account_id": "A", "mark": 1, "tier": "gold"},
            {"account_id": "A", "mark": 1, "tier": "silver"},
        ],
    )
    unique = _load_records(registry, [{"account_id": "A", "tier": "gold"}])

    def _join(index_handle, **extra):
        out = call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": index_handle,
                "on": ["account_id"],
                "how": "left",
                "name": _fixture_name(),
                "description": "d",
                **extra,
            },
        )
        return registry.materialize(out.handle.name)

    # value_shape="one", element_type="record": one merged row, fields read off
    # the matched record.
    indexed = call_operation(
        registry,
        "index_by",
        {"handle": unique.name, "key_fields": ["account_id"], "name": "ix2", "description": "d"},
    ).handle
    assert _join(indexed.name, fields=["tier"]) == [{"account_id": "A", "tier": "gold"}]

    # value_shape="many": the *same* element_type, but the match fans out —
    # two source records under one key become two output rows.
    grouped = call_operation(
        registry,
        "group_by",
        {"handle": dupes.name, "key_fields": ["account_id"], "name": "gp2", "description": "d"},
    ).handle
    assert _join(grouped.name, fields=["tier"]) == [
        {"account_id": "A", "tier": "gold"},
        {"account_id": "A", "tier": "silver"},
    ]

    # value_shape="one" again — identical arity to the index_by case — but
    # element_type="value", so the bare value is bound under the caller's
    # single `fields` name instead of having fields read off it.
    reduced = call_operation(
        registry,
        "reduce_by",
        {
            "handle": dupes.name,
            "key_fields": ["account_id"],
            "value_field": "tier",
            "order_by": [{"field": "mark", "ranking": ["gold", "silver"]}],
            "name": "pr2",
            "description": "d",
        },
    ).handle
    assert reduced.value_shape == indexed.value_shape  # the field that matches
    assert reduced.element_type != indexed.element_type  # the field that decides
    assert _join(reduced.name, fields=["best_tier"]) == [
        {"account_id": "A", "best_tier": "gold"}
    ]


def test_join_lookup_binds_scalar_index_value_to_named_field(registry):
    base = _load_records(registry, [{"account_id": "A"}, {"account_id": "B"}])
    index = _usage_marker_index(registry, ["A"])

    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": index.name,
            "on": ["account_id"],
            "fields": ["has_usage"],
            "how": "left",
            "name": "joined",
            "description": "d",
        },
    )
    rows = registry.materialize(out.handle.name)
    # The unmatched record is null-filled for every name in `fields`, rather
    # than passing through untouched. Changed deliberately (issue #32): when
    # `fields` names a column the base record already carries, leaving the miss
    # alone keeps the stale value, so `is_null` on it is silently never true
    # and a left-join anti-join returns an empty set with status ok.
    # Assignment, not setdefault -- displacing the stale value is the point.
    assert rows == [
        {"account_id": "A", "has_usage": 1},
        {"account_id": "B", "has_usage": None},
    ]


def test_left_join_miss_nulls_a_field_the_base_record_already_had(registry):
    """The case the null-fill exists for: `fields` names an existing column.

    Before issue #32, the miss kept its original `plan`, so filtering the
    result on `plan is_null` matched nothing and the anti-join silently
    returned empty. The absent-field case worked by accident because
    filter_where's is_null already matches a missing key; this one could not.
    """
    base = _load_records(
        registry, [{"account_id": "A", "plan": "stale"}, {"account_id": "B", "plan": "stale"}]
    )
    index = _usage_marker_index(registry, ["A"])

    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": index.name,
            "on": ["account_id"],
            "fields": ["plan"],
            "how": "left",
            "name": "joined",
            "description": "d",
        },
    )
    rows = registry.materialize(out.handle.name)
    assert rows == [
        {"account_id": "A", "plan": 1},
        {"account_id": "B", "plan": None},
    ]


@pytest.mark.parametrize("fields", [None, ["a", "b"]])
def test_join_lookup_scalar_index_needs_exactly_one_field(registry, fields):
    base = _load_records(registry, [{"account_id": "A"}])
    index = _usage_marker_index(registry, ["A"])
    params = {
        "base_handle": base.name,
        "index_handle": index.name,
        "on": ["account_id"],
        "how": "left",
        "name": "joined",
        "description": "d",
    }
    if fields is not None:
        params["fields"] = fields

    with pytest.raises(TypeMismatchError):
        call_operation(registry, "join_lookup", params)


# --- join_lookup semi / anti (the existence modes) ------------------------
#
# semi/anti answer "does a match exist?" rather than merging anything: they
# emit base records unchanged, copy no fields, and are the only two modes whose
# output is bounded by the input. They exist because the question "which
# accounts have no usage events?" previously had to be spelled as a left join
# onto a sentinel field followed by an is_null filter -- a pipeline that
# returned an empty list with status ok whenever the sentinel name collided
# with a field the base record already carried (issue #32).

_INDEX_SHAPES = ("index_by", "group_by", "reduce_by")


def _existence_index(registry, shape, present_keys, name_suffix="ix"):
    """The same key set built as each of the three dict shapes in turn.

    semi/anti read only whether a key is present, never the value behind it,
    so all three shapes must behave identically -- including the value-shaped
    reduce_by index, which carries no fields to read at all and which the
    `fields`-is-required check for value indexes would wrongly reject if it
    ran before the existence-mode branch. group_by gets two source records per
    key so its buckets are a genuine fan-out opportunity.
    """
    if shape == "reduce_by":
        return _usage_marker_index(registry, present_keys, name_suffix=name_suffix)
    per_key = 2 if shape == "group_by" else 1
    events = _load_records(
        registry,
        [{"account_id": k, "seq": i} for k in present_keys for i in range(per_key)],
    )
    out = call_operation(
        registry,
        shape,
        {
            "handle": events.name,
            "key_fields": ["account_id"],
            "name": f"usage_{shape}_{name_suffix}",
            "description": "accounts with usage",
        },
    )
    return out.handle


def _existence_join(registry, base_handle, index_handle, how, **extra):
    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base_handle,
            "index_handle": index_handle,
            "on": ["account_id"],
            "how": how,
            "name": _fixture_name(),
            "description": "d",
            **extra,
        },
    )
    assert out.status == "ok"
    return registry.materialize(out.handle.name)


def test_join_lookup_semi_keeps_matched_records(registry):
    base = _load_records(
        registry,
        [{"account_id": "A", "plan": "pro"}, {"account_id": "B", "plan": "free"}],
    )
    index = _existence_index(registry, "index_by", ["A"])
    assert _existence_join(registry, base.name, index.name, "semi") == [
        {"account_id": "A", "plan": "pro"}
    ]


def test_join_lookup_anti_keeps_unmatched_records(registry):
    base = _load_records(
        registry,
        [{"account_id": "A", "plan": "pro"}, {"account_id": "B", "plan": "free"}],
    )
    index = _existence_index(registry, "index_by", ["A"])
    assert _existence_join(registry, base.name, index.name, "anti") == [
        {"account_id": "B", "plan": "free"}
    ]


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_existence_modes_emit_base_records_byte_identical(registry, how):
    """Nothing added, nothing removed, nothing reordered.

    Serialized rather than compared as dicts: `==` on dicts ignores key order,
    so a mode that rebuilt records field-by-field could pass an equality
    assertion while emitting a different document. Nested values are included
    because a merging mode would have somewhere to write, and these must not.
    """
    records = [
        {"account_id": "A", "plan": "pro", "meta": {"seats": 3, "tags": ["x", "y"]}},
        {"account_id": "B", "plan": None, "meta": {"seats": 1, "tags": []}},
    ]
    base = _load_records(registry, records)
    index = _existence_index(registry, "index_by", ["A"])

    rows = _existence_join(registry, base.name, index.name, how)
    expected = [records[0]] if how == "semi" else [records[1]]
    assert json.dumps(rows) == json.dumps(expected)


@pytest.mark.parametrize("shape", _INDEX_SHAPES)
def test_existence_modes_accept_every_index_shape(registry, shape):
    """The point of the feature, stated once per shape.

    reduce_by(value_field=...) is the shape that motivated it: it holds bare
    values, so join_lookup's merging modes demand exactly one name in `fields`
    to bind the value to. semi/anti bind nothing, and must return the early
    branch before that demand is made -- otherwise the modes are unusable on
    the very index a "has any usage?" marker naturally produces.
    """
    base = _load_records(
        registry, [{"account_id": k} for k in ("A", "B", "C")]
    )
    index = _existence_index(registry, shape, ["A", "C"])

    assert _existence_join(registry, base.name, index.name, "semi") == [
        {"account_id": "A"},
        {"account_id": "C"},
    ]
    assert _existence_join(registry, base.name, index.name, "anti") == [
        {"account_id": "B"}
    ]


@pytest.mark.parametrize("shape", _INDEX_SHAPES)
def test_semi_and_anti_partition_the_base_list(registry, shape):
    """Exact complements: every base record lands in exactly one of the two.

    Asserted as a set-algebra property rather than by listing expected rows,
    because the guarantee is what makes anti trustworthy as "the rest" -- a
    record that fell out of both (or into both) would be a silently wrong
    answer to "which accounts have no usage?" no matter which side you asked.
    """
    keys = ["A", "B", "C", "D", "E"]
    base = _load_records(registry, [{"account_id": k, "n": i} for i, k in enumerate(keys)])
    index = _existence_index(registry, shape, ["B", "D"])

    kept = _existence_join(registry, base.name, index.name, "semi")
    dropped = _existence_join(registry, base.name, index.name, "anti")

    assert kept and dropped  # the fixture exercises both sides
    assert {r["n"] for r in kept} & {r["n"] for r in dropped} == set()  # no overlap
    assert sorted(r["n"] for r in kept + dropped) == list(range(len(keys)))  # nothing lost
    assert [r["n"] for r in kept] == sorted(r["n"] for r in kept)  # base order preserved
    assert [r["n"] for r in dropped] == sorted(r["n"] for r in dropped)


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_existence_modes_never_fan_out_over_a_group_by_bucket(registry, how):
    """One key holding five records still yields at most one row per base record.

    inner/left fan out over a group_by bucket by design; semi/anti must not,
    which is what lets them be declared bounded by the input. A `for matched
    in bucket` loop reached by either mode would show up here as five rows.
    """
    base = _load_records(registry, [{"account_id": "A"}, {"account_id": "Z"}])
    events = _load_records(
        registry, [{"account_id": "A", "seq": i} for i in range(5)]
    )
    grouped = call_operation(
        registry,
        "group_by",
        {
            "handle": events.name,
            "key_fields": ["account_id"],
            "name": "events_by_account",
            "description": "d",
        },
    ).handle
    assert len(registry.materialize(grouped.name)["A"]) == 5

    rows = _existence_join(registry, base.name, grouped.name, how)
    assert rows == ([{"account_id": "A"}] if how == "semi" else [{"account_id": "Z"}])


@pytest.mark.parametrize("how, expected_rows", [("semi", 6), ("anti", 4)])
def test_existence_mode_cost_estimate_is_the_exact_row_count(how, expected_rows):
    """Same claim the fan-out estimator makes, on the bounded modes.

    The estimator runs before execution (dispatch.py), so its count is read off
    the gate rather than the result -- then the same call is re-run with
    confirm=True and the realized handle size must equal what was promised.
    """
    reg = DataRegistry(limits=RegistryLimits(max_result_rows=3))
    base = _load_records(reg, [{"account_id": f"acct{i}"} for i in range(10)])
    events = _load_records(
        reg,
        [{"account_id": f"acct{i}", "seq": s} for i in range(6) for s in range(4)],
    )
    grouped = call_operation(
        reg,
        "group_by",
        {"handle": events.name, "key_fields": ["account_id"], "name": "g", "description": "d"},
    ).handle

    params = {
        "base_handle": base.name,
        "index_handle": grouped.name,
        "on": ["account_id"],
        "how": how,
        "name": "answered",
        "description": "d",
    }
    handles_before = reg.handle_count()
    gated = call_operation(reg, "join_lookup", params)

    assert gated.status == "cost_gate_exceeded"
    assert gated.estimate.estimated_rows == expected_rows  # exact, not an upper bound
    assert gated.estimate.exceeds_threshold is True
    assert reg.handle_count() == handles_before  # nothing created while gated

    confirmed = call_operation(reg, "join_lookup", {**params, "confirm": True})
    assert confirmed.status == "ok"
    assert confirmed.handle.size == expected_rows


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_existence_modes_clear_a_gate_that_inner_fan_out_trips(how):
    """The practical consequence of being bounded by the input: the same base
    and the same index, where inner would multiply 10 records into 40 and need
    a confirm, run through untouched under semi/anti."""
    reg = DataRegistry(limits=RegistryLimits(max_result_rows=10))
    base = _load_records(reg, [{"account_id": f"acct{i}"} for i in range(10)])
    events = _load_records(
        reg,
        [{"account_id": f"acct{i}", "seq": s} for i in range(10) for s in range(4)],
    )
    grouped = call_operation(
        reg,
        "group_by",
        {"handle": events.name, "key_fields": ["account_id"], "name": "g", "description": "d"},
    ).handle
    common = {
        "base_handle": base.name,
        "index_handle": grouped.name,
        "on": ["account_id"],
        "description": "d",
    }

    fanned = call_operation(reg, "join_lookup", {**common, "how": "inner", "name": "i"})
    assert fanned.status == "cost_gate_exceeded"
    assert fanned.estimate.estimated_rows == 40

    bounded = call_operation(reg, "join_lookup", {**common, "how": how, "name": "b"})
    assert bounded.status == "ok"
    assert bounded.handle.size == (10 if how == "semi" else 0)


@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("shape", _INDEX_SHAPES)
def test_existence_modes_reject_fields(registry, shape, how):
    """Rejected rather than ignored: a caller who passed `fields` expected data
    to come across, and silently dropping it is how the collision bug in issue
    #32 stayed invisible."""
    base = _load_records(registry, [{"account_id": "A"}])
    index = _existence_index(registry, shape, ["A"])

    with pytest.raises(InvalidParamsError) as exc:
        call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": index.name,
                "on": ["account_id"],
                "how": how,
                "fields": ["has_usage"],
                "name": "joined",
                "description": "d",
            },
        )
    assert "fields" in str(exc.value)


@pytest.mark.parametrize("how", ["left", "inner"])
def test_fields_may_not_name_a_join_key(registry, how):
    """Binding a looked-up value onto the field being matched on carries no
    information -- on a hit it rewrites the key with the value already matched,
    on a miss it null-fills the identifier naming the record. The error names
    the overlap and points at semi/anti, which is what the caller wanted."""
    base = _load_records(registry, [{"account_id": "A", "region": "west"}])
    index = _existence_index(registry, "index_by", ["A"])

    with pytest.raises(InvalidParamsError) as exc:
        call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": index.name,
                "on": ["account_id"],
                "how": how,
                "fields": ["account_id"],
                "name": "joined",
                "description": "d",
            },
        )
    assert "account_id" in str(exc.value)


def test_fields_overlapping_on_is_rejected_even_alongside_valid_names(registry):
    """A partial overlap is still an overlap: `seq` would merge fine, but the
    call is rejected as a whole rather than half-honoured."""
    base = _load_records(registry, [{"account_id": "A"}])
    index = _existence_index(registry, "index_by", ["A"])

    with pytest.raises(InvalidParamsError) as exc:
        call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": index.name,
                "on": ["account_id"],
                "how": "left",
                "fields": ["seq", "account_id"],
                "name": "joined",
                "description": "d",
            },
        )
    assert "account_id" in str(exc.value)


def test_left_join_miss_null_fills_every_requested_field(registry):
    """Every name in `fields`, not just the ones the record was missing.

    `tier` is already on the base record and `label` is not; after a miss both
    must read as null, so a single `is_null` filter finds the unmatched record
    whichever name the caller happens to test.
    """
    base = _load_records(
        registry,
        [
            {"account_id": "A", "tier": "stale"},
            {"account_id": "B", "tier": "stale"},
        ],
    )
    catalog = _load_records(
        registry, [{"account_id": "A", "tier": "gold", "label": "Acme"}]
    )
    index = call_operation(
        registry,
        "index_by",
        {
            "handle": catalog.name,
            "key_fields": ["account_id"],
            "name": "catalog_ix",
            "description": "d",
        },
    ).handle

    rows = _existence_join(
        registry, base.name, index.name, "left", fields=["tier", "label"]
    )
    assert rows == [
        {"account_id": "A", "tier": "gold", "label": "Acme"},
        {"account_id": "B", "tier": None, "label": None},
    ]


def test_existence_modes_match_on_composite_keys(registry):
    base = _load_records(
        registry,
        [
            {"region": "west", "sku": "A"},
            {"region": "west", "sku": "B"},
            {"region": "east", "sku": "A"},
        ],
    )
    stocked = _load_records(
        registry,
        [{"region": "west", "sku": "A", "qty": 3}, {"region": "east", "sku": "B", "qty": 1}],
    )
    index = call_operation(
        registry,
        "index_by",
        {
            "handle": stocked.name,
            "key_fields": ["region", "sku"],
            "name": "stock_ix",
            "description": "d",
        },
    ).handle
    assert index.key_arity == 2

    common = {
        "base_handle": base.name,
        "index_handle": index.name,
        "on": ["region", "sku"],
        "description": "d",
    }
    semi = call_operation(registry, "join_lookup", {**common, "how": "semi", "name": "s"})
    anti = call_operation(registry, "join_lookup", {**common, "how": "anti", "name": "a"})

    # ("east", "A") is a miss even though both of its components appear in the
    # index under other pairings -- the whole tuple is the key.
    assert registry.materialize(semi.handle.name) == [{"region": "west", "sku": "A"}]
    assert registry.materialize(anti.handle.name) == [
        {"region": "west", "sku": "B"},
        {"region": "east", "sku": "A"},
    ]


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_existence_modes_on_an_empty_base_list(registry, how):
    base = _load_records(registry, [])
    index = _existence_index(registry, "index_by", ["A"])
    assert _existence_join(registry, base.name, index.name, how) == []


@pytest.mark.parametrize("how, expected", [("semi", []), ("anti", [{"account_id": "A"}])])
def test_existence_modes_against_an_empty_index(registry, how, expected):
    """An index built from zero events has no element_type to inspect at all,
    which is exactly the state "no account has any usage yet" produces."""
    base = _load_records(registry, [{"account_id": "A"}])
    index = _existence_index(registry, "index_by", [])
    assert index.size == 0
    assert _existence_join(registry, base.name, index.name, how) == expected


@pytest.mark.parametrize("shape", _INDEX_SHAPES)
def test_existence_modes_when_nothing_matches_and_when_everything_does(registry, shape):
    records = [{"account_id": "A"}, {"account_id": "B"}]
    base = _load_records(registry, records)
    all_present = _existence_index(registry, shape, ["A", "B"], name_suffix="all")
    none_present = _existence_index(registry, shape, ["X", "Y"], name_suffix="none")

    assert _existence_join(registry, base.name, all_present.name, "semi") == records
    assert _existence_join(registry, base.name, all_present.name, "anti") == []
    assert _existence_join(registry, base.name, none_present.name, "semi") == []
    assert _existence_join(registry, base.name, none_present.name, "anti") == records


def test_anti_join_finds_active_accounts_with_zero_usage_events(registry):
    """The end-to-end question the modes were added for, run as a real pipeline:
    filter to active accounts, index the events, ask which accounts are not in
    that index."""
    accounts = _load_records(
        registry,
        [
            {"account_id": "A", "status": "active"},
            {"account_id": "B", "status": "active"},
            {"account_id": "C", "status": "churned"},
            {"account_id": "D", "status": "active"},
        ],
    )
    events = _load_records(
        registry,
        [
            {"account_id": "A", "event": "login"},
            {"account_id": "A", "event": "export"},
            {"account_id": "C", "event": "login"},
        ],
    )
    active = call_operation(
        registry,
        "filter_where",
        {
            "handle": accounts.name,
            "predicate": {"field": "status", "op": "==", "value": "active"},
            "name": "active_accounts",
            "description": "d",
        },
    ).handle
    by_account = call_operation(
        registry,
        "group_by",
        {
            "handle": events.name,
            "key_fields": ["account_id"],
            "name": "events_by_acct",
            "description": "d",
        },
    ).handle

    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": active.name,
            "index_handle": by_account.name,
            "on": ["account_id"],
            "how": "anti",
            "name": "silent_accounts",
            "description": "active accounts with no usage events",
        },
    )
    # B and D are active with no events; A is active but busy, C has an event
    # but is churned and was filtered out upstream.
    assert registry.materialize(out.handle.name) == [
        {"account_id": "B", "status": "active"},
        {"account_id": "D", "status": "active"},
    ]


def test_sentinel_left_join_anti_pattern_is_rejected_and_anti_answers_it(registry):
    """Regression for issue #32, both halves.

    The old spelling was reduce_by(value_field='account_id') ->
    join_lookup(on=['account_id'], fields=['account_id'], how='left') ->
    filter_where(account_id is_null). Every step reported ok and the answer was
    an empty list: the merged name *was* the join key, so the miss kept its
    original account_id and is_null matched nothing. It is now rejected before
    it runs, and the question has a mode of its own that answers it correctly.
    """
    accounts = _load_records(
        registry, [{"account_id": k} for k in ("A", "B", "C")]
    )
    marker = _usage_marker_index(registry, ["A"], name_suffix="sentinel")

    broken = {
        "base_handle": accounts.name,
        "index_handle": marker.name,
        "on": ["account_id"],
        "fields": ["account_id"],
        "how": "left",
        "name": "marked",
        "description": "d",
    }
    handles_before = registry.handle_count()
    with pytest.raises(InvalidParamsError) as exc:
        call_operation(registry, "join_lookup", broken)
    # The message has to name the way out, not just the refusal.
    assert "anti" in str(exc.value)
    assert registry.handle_count() == handles_before

    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": accounts.name,
            "index_handle": marker.name,
            "on": ["account_id"],
            "how": "anti",
            "name": "no_usage",
            "description": "d",
        },
    )
    assert out.status == "ok"
    assert registry.materialize(out.handle.name) == [
        {"account_id": "B"},
        {"account_id": "C"},
    ]


# --- join_lookup: "absent" vs "present and null", and the other three -----
#     defects the semi/anti review turned up
#
# Every test below fails if its fix is reverted. They share one theme: each
# defect produced a *plausible* answer rather than an error, so none of them
# would have been noticed by a caller reading the output.


def _null_valued_index(registry, rows, name_suffix="last_seen"):
    """A reduce_by(value_field=...) index over a column that is NULL for some keys.

    This is the only index shape that can hold `None` as a value -- index_by and
    group_by store records and lists of records -- and it is entirely ordinary:
    "the most recent event timestamp per account" is null for an account whose
    event carries no timestamp. The key is *present*; the value behind it is
    null. `dict.get(key)` cannot tell that apart from an absent key, which is
    the bug this whole group of tests exists to pin.
    """
    events = _load_records(
        registry, [{"account_id": k, "last_seen": v} for k, v in rows]
    )
    out = call_operation(
        registry,
        "reduce_by",
        {
            "handle": events.name,
            "key_fields": ["account_id"],
            "value_field": "last_seen",
            "order_by": [{"field": "last_seen", "order": "desc"}],
            "name": f"last_seen_{name_suffix}",
            "description": "most recent event timestamp per account",
        },
    )
    # The fixture is worthless unless the null key really is *in* the index --
    # assert the shape rather than trusting reduce_by to have kept B.
    assert registry.materialize(out.handle.name) == {"A": "2026-01-01", "B": None}
    return out.handle


@pytest.mark.parametrize(
    "how, expected",
    [
        ("semi", [{"account_id": "A"}, {"account_id": "B"}]),
        ("anti", [{"account_id": "C"}]),
    ],
)
def test_existence_modes_treat_a_null_index_value_as_a_match(registry, how, expected):
    """Regression: "key absent" and "key present, value is None" are not the
    same answer to "does a match exist?".

    The membership test was `index.get(key)` followed by `is None`, which reads
    a null *value* as an absent *key*. B has an event -- its `last_seen` is
    simply unknown -- and was reported as having none: anti returned [B, C] and
    semi dropped B. Both answers looked entirely reasonable, which is why this
    needs a test rather than a reader. The fix is a module-level `_MISSING`
    sentinel passed to `.get`; reverting it to `.get(key)`/`is None` fails here.
    """
    base = _load_records(registry, [{"account_id": k} for k in ("A", "B", "C")])
    index = _null_valued_index(registry, [("A", "2026-01-01"), ("B", None)])

    assert _existence_join(registry, base.name, index.name, how) == expected


def test_inner_join_keeps_a_base_record_whose_index_value_is_null(registry):
    """The same absent-vs-null defect on a merging mode: `inner` means "base
    records that matched", and B matched.

    Under the old `is None` membership test B fell into the not-matched branch
    and `inner` dropped it silently -- a row missing from a result set nobody
    can see is the least detectable wrong answer in the operation set. The
    merged column reads null either way; membership is what changed.
    """
    base = _load_records(registry, [{"account_id": k} for k in ("A", "B", "C")])
    index = _null_valued_index(registry, [("A", "2026-01-01"), ("B", None)])

    rows = _existence_join(
        registry, base.name, index.name, "inner", fields=["last_seen"]
    )
    assert rows == [
        {"account_id": "A", "last_seen": "2026-01-01"},
        {"account_id": "B", "last_seen": None},
    ]


def test_left_join_treats_a_null_index_value_as_a_match_not_a_miss(registry):
    """`left` carried the same defect; proving it needs an index whose values
    are not uniformly null.

    A left join's *merged output* cannot show the difference: binding a null
    value and null-filling a miss both write `None` into the same column, so
    row counts and contents agree either way. Where the two branches visibly
    diverge is an index holding some records and some nulls -- element_type
    infers "unknown", so `fields` may be omitted. On a genuine match the null
    value has no name to bind to and join_lookup says so, naming the key; under
    the old membership test B was mistaken for a miss and passed through as
    though the index simply had nothing for it. Loud and typed beats plausible
    and wrong.
    """
    base = _load_records(registry, [{"account_id": k} for k in ("A", "B", "C")])
    events = _load_records(
        registry,
        [
            {"account_id": "A", "payload": {"tier": "gold"}},
            {"account_id": "B", "payload": None},
        ],
    )
    mixed = call_operation(
        registry,
        "reduce_by",
        {
            "handle": events.name,
            "key_fields": ["account_id"],
            "value_field": "payload",
            "order_by": [{"field": "account_id"}],
            "name": "payload_ix",
            "description": "d",
        },
    ).handle
    assert registry.materialize(mixed.name) == {"A": {"tier": "gold"}, "B": None}
    assert mixed.element_type is None  # mixed sample -> "unknown", so `fields` is optional

    with pytest.raises(TypeMismatchError) as exc:
        call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": mixed.name,
                "on": ["account_id"],
                "how": "left",
                "name": "joined",
                "description": "d",
            },
        )
    assert "B" in str(exc.value)  # the key that matched, not one that didn't


@pytest.mark.parametrize(
    "how, extra, expected_rows",
    [
        ("semi", {}, 2),
        ("anti", {}, 1),
        ("left", {"fields": ["last_seen"]}, 3),
        ("inner", {"fields": ["last_seen"]}, 2),
    ],
)
def test_null_index_value_estimate_agrees_with_the_realized_row_count(
    how, extra, expected_rows
):
    """The estimator walks the base list in its own loop, separate from the one
    that builds the output, so it holds its own copy of the membership test.

    Fixing only the body would leave the gate promising a different row count
    than the operation delivers -- and the gate is what the caller is asked to
    confirm. Asserted against the realized handle size rather than a constant,
    so the two loops are pinned to each other and not merely to this fixture.
    """
    reg = DataRegistry(limits=RegistryLimits(max_result_rows=0))
    base = _load_records(reg, [{"account_id": k} for k in ("A", "B", "C")])
    index = _null_valued_index(reg, [("A", "2026-01-01"), ("B", None)])
    params = {
        "base_handle": base.name,
        "index_handle": index.name,
        "on": ["account_id"],
        "how": how,
        "name": "answered",
        "description": "d",
        **extra,
    }

    gated = call_operation(reg, "join_lookup", params)
    assert gated.status == "cost_gate_exceeded"
    assert gated.estimate.estimated_rows == expected_rows

    confirmed = call_operation(reg, "join_lookup", {**params, "confirm": True})
    assert confirmed.status == "ok"
    assert confirmed.handle.size == gated.estimate.estimated_rows


@pytest.mark.parametrize("how", ["left", "inner"])
def test_match_null_fills_a_requested_field_the_matched_record_lacks(registry, how):
    """Null-fill symmetry: a name in `fields` is sourced from the index, so it
    reads null whenever the index has no value for it -- on a miss *and* on a
    match whose record simply lacks the field.

    The match path used `if f in matched_record`, so an absent field left the
    base record's own stale `region` in place while a miss nulled it. The result
    was a column where `is_null` under-reports: the caller asks "which records
    have no region from the catalog?" and the stale value answers for them.
    `inner` is the sharp case -- only matched records survive it, so the row
    below is unambiguously the matched one.
    """
    base = _load_records(
        registry,
        [{"account_id": "A", "region": "eu"}, {"account_id": "B", "region": "us"}],
    )
    catalog = _load_records(registry, [{"account_id": "A", "tier": "gold"}])
    index = call_operation(
        registry,
        "index_by",
        {
            "handle": catalog.name,
            "key_fields": ["account_id"],
            "name": "catalog_no_region",
            "description": "catalog records that carry no region at all",
        },
    ).handle

    out = call_operation(
        registry,
        "join_lookup",
        {
            "base_handle": base.name,
            "index_handle": index.name,
            "on": ["account_id"],
            "fields": ["region"],
            "how": how,
            "name": "joined",
            "description": "d",
        },
    )
    expected = [{"account_id": "A", "region": None}]
    if how == "left":
        expected.append({"account_id": "B", "region": None})
    assert registry.materialize(out.handle.name) == expected

    # The consequence the null-fill exists for: the downstream is_null filter
    # finds the matched record too, instead of it hiding behind "eu".
    filtered = call_operation(
        registry,
        "filter_where",
        {
            "handle": out.handle.name,
            "predicate": {"field": "region", "op": "is_null"},
            "name": "no_region",
            "description": "d",
        },
    )
    assert registry.materialize(filtered.handle.name) == expected


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_existence_mode_byte_estimate_excludes_the_index_record(how):
    """semi/anti emit the base record verbatim, so the index record's bytes are
    not part of the output and must not be part of the estimate.

    The estimator added base + index bytes for every mode. On a fat index that
    over-states an existence join's output by an order of magnitude, and bytes
    are half of what the cost gate is asked about. Compared against `inner` on
    the identical pair of handles, which *does* merge the index record across
    and so legitimately pays for both sides.
    """
    reg = DataRegistry(limits=RegistryLimits(max_result_rows=1))
    base = _load_records(reg, [{"account_id": k} for k in ("A", "B", "C", "D")])
    catalog = _load_records(
        reg, [{"account_id": k, "blob": "x" * 500} for k in ("A", "B")]
    )
    index = call_operation(
        reg,
        "index_by",
        {
            "handle": catalog.name,
            "key_fields": ["account_id"],
            "name": "fat_ix",
            "description": "d",
        },
    ).handle
    base_bytes = reg.meta(base.name).avg_record_bytes
    index_bytes = index.avg_record_bytes
    assert index_bytes > 10 * base_bytes  # the fixture can actually show inflation

    common = {
        "base_handle": base.name,
        "index_handle": index.name,
        "on": ["account_id"],
        "description": "d",
    }
    existence = call_operation(reg, "join_lookup", {**common, "how": how, "name": "e"})
    merging = call_operation(reg, "join_lookup", {**common, "how": "inner", "name": "i"})

    assert existence.status == merging.status == "cost_gate_exceeded"
    assert existence.estimate.estimated_rows == merging.estimate.estimated_rows == 2
    assert existence.estimate.estimated_bytes == 2 * base_bytes
    assert merging.estimate.estimated_bytes == 2 * (base_bytes + index_bytes)


@pytest.mark.parametrize("how", ["left", "inner", "semi", "anti"])
def test_join_lookup_rejects_an_empty_on_list(registry, how):
    """`on=[]` is rejected rather than run, in every mode.

    make_key over no fields returns the same empty tuple for every record, which
    matches nothing in any index -- so `how="anti"` confidently returned the
    entire base list, the single most convincing wrong answer this operation can
    produce ("none of your accounts have any usage"). semi returned nothing,
    inner returned nothing, and left returned every record null-filled. A
    `min_length=1` on the field turns all four into a schema error before
    anything executes.
    """
    base = _load_records(registry, [{"account_id": k} for k in ("A", "B")])
    index = _existence_index(registry, "index_by", ["A"])
    handles_before = registry.handle_count()

    with pytest.raises(InvalidParamsError) as exc:
        call_operation(
            registry,
            "join_lookup",
            {
                "base_handle": base.name,
                "index_handle": index.name,
                "on": [],
                "how": how,
                "name": "joined",
                "description": "d",
            },
        )
    assert "on" in str(exc.value)
    assert registry.handle_count() == handles_before


# --- producer x consumer conformance -------------------------------------
#
# The real guard against this class of bug: every operation that emits a dict
# handle, fed to every operation that consumes one. A pair may succeed or
# raise a typed DaleError -- it may never surface InternalError, which by
# definition means a missing precondition check rather than a bad call.


def _dict_producers(registry):
    records = _load_records(
        registry, [{"k": "A", "v": 1}, {"k": "A", "v": 2}, {"k": "B", "v": 3}]
    )
    common = {"handle": records.name, "key_fields": ["k"], "description": "d"}
    yield "group_by", call_operation(
        registry, "group_by", {**common, "name": "p_group"}
    ).handle
    yield "reduce_by", call_operation(
        registry,
        "reduce_by",
        {
            **common,
            "value_field": "v",
            "order_by": [{"field": "v", "ranking": [1, 2, 3]}],
            "name": "p_reduce",
        },
    ).handle
    unique = _load_records(registry, [{"k": "A", "v": 1}, {"k": "B", "v": 3}])
    yield "index_by", call_operation(
        registry,
        "index_by",
        {"handle": unique.name, "key_fields": ["k"], "name": "p_index", "description": "d"},
    ).handle


def _dict_consumer_params(consumer, base_handle, index_handle, name):
    if consumer == "join_lookup":
        return {
            "base_handle": base_handle,
            "index_handle": index_handle,
            "on": ["k"],
            "fields": ["v"],
            "how": "left",
            "name": name,
            "description": "d",
        }
    if consumer == "graph_walk_resolve":
        return {
            "handle": base_handle,
            "index_handle": index_handle,
            "start_field": "k",
            "next_field": "v",
            "name": name,
            "description": "d",
        }
    return {  # dict_diff
        "previous_handle": index_handle,
        "current_handle": index_handle,
        "name": name,
        "description": "d",
    }


@pytest.mark.parametrize("consumer", ["join_lookup", "graph_walk_resolve", "dict_diff"])
def test_dict_consumers_never_raise_internal_error(registry, consumer):
    """A wrong-but-plausible pairing must always be a typed, actionable
    DaleError. InternalError here means an operation dereferenced something it
    never checked -- the model cannot act on that, so it is a DALE defect."""
    base = _load_records(registry, [{"k": "A"}, {"k": "B"}])
    for i, (producer, index_meta) in enumerate(_dict_producers(registry)):
        params = _dict_consumer_params(
            consumer, base.name, index_meta.name, f"out_{consumer}_{i}"
        )
        try:
            call_operation(registry, consumer, params)
        except InternalError as exc:  # pragma: no cover - the failure we're guarding
            pytest.fail(
                f"{consumer} raised InternalError on a {producer} index "
                f"(element_type={index_meta.element_type!r}): {exc}"
            )
        except DaleError:
            pass  # typed and actionable -- the acceptable outcome


# --- peek / describe ----------------------------------------------------


def test_peek_caps_n_at_hard_maximum(registry):
    meta = _load_records(registry, [{"x": i} for i in range(100)])
    out = call_operation(registry, "peek", {"handle": meta.name, "n": 1000})
    assert len(out.result["sample"]) == 50


def _grouped_dict(registry, *, rows=10_000, buckets=3, name="by_region_dict"):
    """A group_by dict whose buckets are far larger than any sample should be
    — the shape that made peek return the whole handle."""
    records = [
        {"id": i, "region": f"r{i % buckets}", "note": "x" * 40} for i in range(rows)
    ]
    source = _load_records(registry, records)
    call_operation(
        registry,
        "group_by",
        {
            "handle": source.name,
            "key_fields": ["region"],
            "name": name,
            "description": "rows grouped by region",
        },
    )
    return name


def _sample_bytes(result) -> int:
    return len(json.dumps(result["sample"]).encode("utf-8"))


def _nested_dict(registry, *, name, keys=6, per_key=200):
    """A dict handle whose *values* are single nested records rather than
    buckets — the shape a record cap has nothing to say about, and the one
    `load_json` produces from an ordinary top-level JSON object."""
    records = [
        {"id": i, "doc": {"rows": [{"n": j, "text": "z" * 80} for j in range(per_key)]}}
        for i in range(keys)
    ]
    source = _load_records(registry, records)
    call_operation(
        registry,
        "index_by",
        {"handle": source.name, "key_fields": ["id"], "name": name, "description": "d"},
    )
    return name


def test_peek_on_a_dict_handle_is_bounded_by_bytes_not_keys(registry):
    """The regression that started this: `peek(n=3)` on a group_by dict capped
    keys and nothing else, so each of the 3 keys handed back its entire bucket
    — 852,329 bytes (~213k tokens) measured on this exact shape, against 309
    for the same peek on the underlying list."""
    handle = _grouped_dict(registry)
    out = call_operation(registry, "peek", {"handle": handle, "n": 3})

    assert set(out.result["sample"]) == {"'r0'", "'r1'", "'r2'"}
    assert _sample_bytes(out.result) <= _PEEK_MAX_BYTES


def test_peek_is_bounded_when_the_value_is_nested_rather_than_a_bucket(registry):
    """The hole a record cap left open, and the reason the ceiling is now
    measured in bytes: an index_by/load_json dict whose values are single
    nested records was passed through untouched, because "one item" was read
    as a bound on size when it is only a bound on count. Measured at 179,509
    bytes before, with nothing in the payload admitting it."""
    handle = _nested_dict(registry, name="docs_dict")
    out = call_operation(registry, "peek", {"handle": handle, "n": 3})

    assert _sample_bytes(out.result) <= _PEEK_MAX_BYTES
    assert out.result["truncated"] is True


def test_peek_is_bounded_when_a_single_leaf_is_enormous(registry):
    """Same argument one level further down: a lone 200KB string field is one
    item too. A leaf that doesn't fit is trimmed and says by how much."""
    meta = _load_records(registry, [{"id": 1, "blob": "q" * 200_000}])
    out = call_operation(registry, "peek", {"handle": meta.name, "n": 1})

    assert _sample_bytes(out.result) <= _PEEK_MAX_BYTES
    assert out.result["truncated"] is True
    assert out.result["sample"][0]["blob"].endswith("more chars)")
    assert out.result["sample"][0]["id"] == 1  # the rest of the record survives


def test_peek_stays_bounded_at_max_n_over_many_large_buckets(registry):
    """The budget holds at the top of the range too — 50 keys asked for, each
    a 200-record bucket, still fits the same ceiling."""
    handle = _grouped_dict(registry, rows=10_000, buckets=50)
    out = call_operation(registry, "peek", {"handle": handle, "n": 1000})

    assert _sample_bytes(out.result) <= _PEEK_MAX_BYTES
    assert len(out.result["sample"]) > 1  # not one key hogging the whole budget


def test_peek_preserves_bucket_shape_while_truncating(registry):
    """A truncated bucket is still a *list* of records, because the shape
    (key -> list, vs key -> record, vs key -> scalar) is what peek exists to
    teach. A cap that collapsed the bucket to a single record would leave the
    model unable to tell a group_by from an index_by. The first two assertions
    pin that truncation really happened — without them this test passes just
    as happily against the unbounded version it exists to guard."""
    handle = _grouped_dict(registry)
    out = call_operation(registry, "peek", {"handle": handle, "n": 3})

    bucket = out.result["sample"]["'r0'"]
    assert out.result["truncated"] is True
    assert bucket[-1].startswith("+")  # the in-place marker, not a record
    assert isinstance(bucket, list)
    assert all(isinstance(r, dict) and "region" in r for r in bucket[:-1])


def test_peek_marks_every_truncation_in_place_with_its_real_size(registry):
    """A shortened collection that looks complete is worse than the original
    bug: the model would conclude "r0 has 3 rows" from a sample it had no way
    to know was partial. Every cut says how much it cut, next to where it cut,
    so the answer is unambiguous at any depth."""
    small = _grouped_dict(registry, rows=9, buckets=3)  # 3 rows per bucket
    untruncated = call_operation(registry, "peek", {"handle": small, "n": 3})
    assert "truncated" not in untruncated.result  # nothing was cut, nothing claimed

    handle = _grouped_dict(registry, rows=9_000, buckets=3, name="big_dict")
    out = call_operation(registry, "peek", {"handle": handle, "n": 3})

    bucket = out.result["sample"]["'r0'"]
    assert bucket[-1] == f"+{3_000 - 3} more items"  # 3 shown of a 3,000-row bucket
    assert out.result["truncated"] is True


def test_peek_says_how_many_keys_it_did_not_show(registry):
    """Key truncation used to be the silent one: 3 of 1,000 keys, with nothing
    saying so. For buckets a missing count costs a size estimate; for keys it
    costs the answer, since "there are 3 regions" is exactly the conclusion a
    3-key sample invites."""
    source = _load_records(registry, [{"id": i, "v": i} for i in range(1_000)])
    call_operation(
        registry,
        "index_by",
        {"handle": source.name, "key_fields": ["id"], "name": "wide_dict", "description": "d"},
    )
    out = call_operation(registry, "peek", {"handle": "wide_dict", "n": 3})

    assert out.result["sample"]["..."] == "+997 more keys"
    assert out.result["truncated"] is True


def test_peek_on_an_index_by_dict_keeps_one_record_per_key(registry):
    """index_by values are single records, not buckets — each key still maps to
    one whole record, with no per-record truncation and no list wrapper."""
    source = _load_records(registry, [{"id": i, "v": i} for i in range(3)])
    call_operation(
        registry,
        "index_by",
        {"handle": source.name, "key_fields": ["id"], "name": "by_id", "description": "d"},
    )
    out = call_operation(registry, "peek", {"handle": "by_id", "n": 3})

    assert out.result["sample"] == {
        "0": {"id": 0, "v": 0},
        "1": {"id": 1, "v": 1},
        "2": {"id": 2, "v": 2},
    }
    assert "truncated" not in out.result


def test_peek_on_a_value_valued_dict_is_unchanged(registry):
    """reduce_by values are bare scalars — they must stay bare scalars,
    not be wrapped in a list or a truncation envelope."""
    source = _load_records(
        registry,
        [{"k": "a", "s": "gold"}, {"k": "a", "s": "silver"}, {"k": "b", "s": "silver"}],
    )
    call_operation(
        registry,
        "reduce_by",
        {
            "handle": source.name,
            "key_fields": ["k"],
            "value_field": "s",
            "order_by": [{"field": "mark", "ranking": ["gold", "silver"]}],
            "name": "best_dict",
            "description": "d",
        },
    )
    out = call_operation(registry, "peek", {"handle": "best_dict", "n": 5})

    assert out.result["sample"] == {"'a'": "gold", "'b'": "silver"}
    assert "truncated" not in out.result


def test_peek_on_list_and_set_handles_is_unchanged(registry):
    """These two were always honest — n records, no markers. `n` is a request,
    not a cut: the handle's full size is in its own metadata, so a list peek
    claims nothing about what it didn't show."""
    records = _load_records(registry, [{"x": i} for i in range(100)])
    list_out = call_operation(registry, "peek", {"handle": records.name, "n": 4})
    assert list_out.result["sample"] == [{"x": 0}, {"x": 1}, {"x": 2}, {"x": 3}]
    assert "truncated" not in list_out.result

    registry.create(
        "set", {"a", "b", "c"}, name="tags_set", description="d", created_by="fixture"
    )
    set_out = call_operation(registry, "peek", {"handle": "tags_set", "n": 2})
    assert len(set_out.result["sample"]) == 2
    assert "truncated" not in set_out.result


def test_peek_leaks_no_counts_and_no_keys_under_privacy_mode():
    """peek must not hand back what describe withholds. Under privacy_mode
    describe keeps distinct_count and drops top_k entirely — the value -> count
    pairs are precisely what it suppresses — so a peek reporting "'cancer': 100
    rows, 'diabetes': 200" would reconstruct it verbatim from a different tool.
    Keys go too, and that closes a leak older than the byte budget: redaction
    recursed into values but never into keys, so an index_by on a patient id
    printed every real identifier as the key beside its redacted record."""
    registry = DataRegistry(privacy_mode=True)
    records = [
        {"patient": f"NHS-{1000 + i}", "dx": "cancer" if i < 100 else "diabetes"}
        for i in range(300)
    ]
    source = _load_records(registry, records)
    call_operation(
        registry,
        "group_by",
        {"handle": source.name, "key_fields": ["dx"], "name": "by_dx", "description": "d"},
    )
    call_operation(
        registry,
        "index_by",
        {
            "handle": source.name,
            "key_fields": ["patient"],
            "name": "by_patient",
            "description": "d",
        },
    )

    grouped = call_operation(registry, "peek", {"handle": "by_dx", "n": 3}).result
    indexed = call_operation(registry, "peek", {"handle": "by_patient", "n": 2}).result
    serialized = json.dumps(grouped) + json.dumps(indexed)

    assert set(grouped["sample"]) == {"<key 1>", "<key 2>"}  # not 'cancer'/'diabetes'
    assert list(indexed["sample"])[0] == "<key 1>"  # not 'NHS-1000'
    assert "NHS-" not in serialized and "cancer" not in serialized
    # No bucket size, by any route: not as a count, not as a "+N more".
    assert "100" not in serialized and "200" not in serialized
    assert grouped["sample"]["<key 1>"][-1] == "<truncated>"  # still visibly partial
    assert grouped["sample"]["<key 1>"][0] == {"patient": "<str>", "dx": "<str>"}
    assert "privacy_mode is enabled" in grouped["note"]


def _adversarial_handles(registry):
    """One handle per shape that has broken, or could break, a peek cap —
    kept in one place so the ceiling is asserted against the *class* of
    payload rather than against the two examples that happened to be
    reported. Every entry here is reachable through documented operations."""
    deep = {"level": 0}
    node = deep
    for i in range(1, 40):
        node["child"] = {"level": i}
        node = node["child"]
    node["leaf"] = "d" * 50_000

    registry.create(
        "list",
        [{"id": i, "orders": [{"o": j, "pad": "y" * 60} for j in range(200)]} for i in range(40)],
        name="nested_list", description="records carrying arrays", created_by="fixture",
    )
    registry.create(
        "dict",
        {f"k{i}": [{"a": "x" * 100, "b": j} for j in range(300)] for i in range(40)},
        name="bucket_dict", description="group_by-shaped", created_by="fixture",
        value_shape="many",
    )
    registry.create(
        "dict",
        {f"k{i}": {"doc": {"rows": [{"n": j} for j in range(300)]}} for i in range(40)},
        name="nested_value_dict", description="index_by/load_json-shaped", created_by="fixture",
    )
    registry.create(
        "dict", {f"k{i}": "v" * 20_000 for i in range(40)},
        name="scalar_dict", description="reduce_by-shaped, huge scalars",
        created_by="fixture",
    )
    registry.create(
        "dict", {f"k{i}": i for i in range(100_000)},
        name="wide_dict", description="very many keys", created_by="fixture",
    )
    registry.create(
        "dict", {"x" * 5_000: {"v": 1}},
        name="long_key_dict", description="one enormous key", created_by="fixture",
    )
    registry.create(
        "list", [{"id": 1, "blob": "q" * 500_000}],
        name="huge_leaf_list", description="one enormous scalar", created_by="fixture",
    )
    registry.create(
        "list", [deep], name="deep_list", description="deeply nested", created_by="fixture",
    )
    registry.create(
        "set", {"t" * 2_000 + str(i) for i in range(500)},
        name="big_set", description="long set members", created_by="fixture",
    )
    return [
        "nested_list", "bucket_dict", "nested_value_dict", "scalar_dict", "wide_dict",
        "long_key_dict", "huge_leaf_list", "deep_list", "big_set",
    ]


@pytest.mark.parametrize("n", [0, 1, 3, 50, 1000])
@pytest.mark.parametrize("privacy_mode", [False, True])
def test_peek_stays_within_its_ceiling_for_every_shape(n, privacy_mode):
    """The guard that makes the cap a property rather than a patch. Both
    previous versions of this cap were correct for the shape that had been
    reported and unbounded for the next one — keys, then records — so the
    ceiling is asserted here against every shape at once, at both ends of the
    n range and under both privacy settings. A new shape that escapes it fails
    this test rather than a production run."""
    registry = DataRegistry(privacy_mode=privacy_mode)
    for handle in _adversarial_handles(registry):
        out = call_operation(registry, "peek", {"handle": handle, "n": n})
        assert _sample_bytes(out.result) <= _PEEK_MAX_BYTES, handle


def test_describe_top_k_values_are_bounded_by_bytes(registry):
    """_DESCRIBE_TOP_K caps how many values come back and says nothing about
    how large they are — 20 records holding 100KB strings returned a
    1,000,370-byte describe. Same budget, same in-place marker as peek."""
    meta = _load_records(registry, [{"blob": "q" * 100_000}] * 20)
    out = call_operation(registry, "describe", {"handle": meta.name, "field": "blob"})

    assert len(json.dumps(out.result).encode("utf-8")) <= _DESCRIBE_MAX_BYTES + 512
    assert out.result["truncated"] is True
    assert out.result["top_k"][0]["value"].endswith("more chars)")
    assert out.result["top_k"][0]["count"] == 20  # the count itself is untouched


def test_describe_numeric_field(registry):
    meta = _load_records(registry, [{"x": 1}, {"x": 2}, {"x": 3}, {"x": None}])
    out = call_operation(registry, "describe", {"handle": meta.name, "field": "x"})
    assert out.result["min"] == 1
    assert out.result["max"] == 3
    assert out.result["count"] == 3
    assert out.result["null_rate"] == pytest.approx(0.25)


def test_describe_categorical_field_top_k(registry):
    meta = _load_records(registry, [{"cat": "a"}] * 5 + [{"cat": "b"}] * 2)
    out = call_operation(registry, "describe", {"handle": meta.name, "field": "cat"})
    assert out.result["distinct_count"] == 2
    assert out.result["top_k"][0] == {"value": "a", "count": 5}


def test_describe_schema_summary_when_no_field_given(registry):
    meta = _load_records(registry, [{"a": 1, "b": "x"}])
    out = call_operation(registry, "describe", {"handle": meta.name})
    assert out.result["fields"] == {"a": "int", "b": "str"}


# --- privacy_mode ---------------------------------------------------------


def test_peek_redacts_values_under_privacy_mode():
    registry = DataRegistry(privacy_mode=True)
    meta = _load_records(registry, [{"sku": "A1", "price": 9.99, "in_stock": True}])
    out = call_operation(registry, "peek", {"handle": meta.name, "n": 1})
    assert out.result["sample"] == [{"sku": "<str>", "price": "<float>", "in_stock": "<bool>"}]
    assert "note" in out.result


def test_peek_unredacted_when_privacy_mode_off(registry):
    meta = _load_records(registry, [{"sku": "A1"}])
    out = call_operation(registry, "peek", {"handle": meta.name, "n": 1})
    assert out.result["sample"] == [{"sku": "A1"}]
    assert "note" not in out.result


def test_describe_numeric_stats_still_real_under_privacy_mode():
    registry = DataRegistry(privacy_mode=True)
    meta = _load_records(registry, [{"x": 1}, {"x": 2}, {"x": 3}])
    out = call_operation(registry, "describe", {"handle": meta.name, "field": "x"})
    # Numeric aggregate stats are never individual-record content -- stay real.
    assert out.result["min"] == 1
    assert out.result["max"] == 3


def test_describe_categorical_top_k_redacted_under_privacy_mode():
    registry = DataRegistry(privacy_mode=True)
    meta = _load_records(registry, [{"cat": "a"}] * 5 + [{"cat": "b"}] * 2)
    out = call_operation(registry, "describe", {"handle": meta.name, "field": "cat"})
    assert out.result["distinct_count"] == 2  # a count, not a value -- stays
    assert "top_k" not in out.result
    assert "note" in out.result


def test_invalid_params_error_sanitized_under_privacy_mode():
    registry = DataRegistry(privacy_mode=True)
    meta = _load_records(registry, [{"x": 1}])
    with pytest.raises(InvalidParamsError) as exc_info:
        call_operation(
            registry,
            "filter_where",
            {"handle": meta.name, "predicate": {"field": "x", "op": "=="}},
        )
    assert "input_value" not in str(exc_info.value)


# --- release_handle -----------------------------------------------------


def test_release_handle(registry):
    meta = _load_records(registry, [1, 2, 3])
    out = call_operation(registry, "release_handle", {"handle": meta.name})
    assert out.result["handles_remaining"] == 0
    with pytest.raises(HandleNotFoundError):
        registry.get(meta.name)


# --- the public API surface after the primitive -> operation rename -------

_BUILTIN_OPERATIONS = frozenset(
    {
        "aggregate",
        "compute_field",
        "describe",
        "dict_diff",
        "export_handle",
        "filter_where",
        "flatten_json",
        "graph_walk_resolve",
        "group_by",
        "index_by",
        "join_lookup",
        "load_csv",
        "load_json",
        "peek",
        "reduce_by",
        "release_handle",
        "select_fields",
        "sort_by",
        "window_flag",
    }
)


def test_list_operations_publishes_exactly_the_builtin_catalog():
    """The catalog is what `dale.operations`' import side effect built, and
    what the agent layer turns into `run_plan`'s step union — so a built-in
    that silently failed to register shrinks the model's action space with no
    error anywhere. Spelled out as a literal set rather than a count, because
    a count still passes when one operation is lost and another gains a typo'd
    duplicate name.

    Underscore-prefixed names are excluded: `register_operation` mutates a
    module-level catalog with no teardown, and
    test_unexpected_exception_sanitized_to_internal_error below registers
    `_test_broken_operation` into it permanently. That is a test-only entry,
    not a published operation, and this assertion must not depend on which
    tests happened to run first."""
    published = {name for name in dale.list_operations() if not name.startswith("_")}
    assert published == _BUILTIN_OPERATIONS
    assert len(_BUILTIN_OPERATIONS) == 19
    assert dale.list_operations() == sorted(dale.list_operations())


@pytest.mark.parametrize(
    "gone",
    [
        "PrimitiveOutput",
        "PrimitiveSpec",
        "PrimitiveFn",
        "PrimitiveNotFoundError",
        "register_primitive",
        "primitive",
        "get_primitive",
        "list_primitives",
        "call_primitive",
        "HandleMeta",
        "HandleKind",
        "ValueType",
    ],
)
def test_the_pre_rename_names_are_gone_from_the_public_api(gone):
    """A clean break, declared as such: no aliases, no deprecation shims.

    Asserted as *absence* because that is the half a rename cannot verify by
    itself — a suite that only exercises the new names passes identically
    whether or not the old ones were left behind, and a lingering alias is
    exactly what lets third-party code keep compiling against a vocabulary the
    documentation no longer contains. If back-compat is ever wanted, this test
    is where that decision gets made deliberately."""
    assert not hasattr(dale, gone)
    assert gone not in dale.__all__


def test_the_primitives_module_no_longer_exists():
    """`dale.primitives` became `dale.operations`. Pinned separately from the
    names above because a stale module can survive a rename as a leftover
    directory (or a stale `.pyc`) and still import successfully, re-registering
    every built-in under the same names and raising "operation already
    registered" from an unrelated place."""
    import importlib

    with pytest.raises(ImportError):
        importlib.import_module("dale.primitives")

    operations = importlib.import_module("dale.operations")
    assert operations.__name__ == "dale.operations"


def test_errors_expose_the_renamed_operation_not_found_code():
    """The error *code* is part of the wire contract the model reads, not just
    the Python class name — a rename that moved the class but left
    `PRIMITIVE_NOT_FOUND` on it would leave the model being told about a
    concept the prompt never mentions."""
    assert dale.OperationNotFoundError.code == "OPERATION_NOT_FOUND"
    with pytest.raises(OperationNotFoundError) as exc_info:
        dale.get_operation("does_not_exist")
    assert exc_info.value.code == "OPERATION_NOT_FOUND"


# --- dispatch-level cross-cutting behavior -------------------------------


def test_unknown_operation_raises(registry):
    with pytest.raises(OperationNotFoundError):
        call_operation(registry, "does_not_exist", {})


def test_invalid_params_raises(registry):
    meta = _load_records(registry, [{"x": 1}])
    with pytest.raises(InvalidParamsError):
        call_operation(registry, "filter_where", {"handle": meta.name})  # missing predicate


def test_unexpected_exception_sanitized_to_internal_error(registry):
    """An operation that raises a raw, unexpected exception (not a DaleError)
    must never leak its original message back to the caller."""

    class _BrokenParams(BaseModel):
        pass

    def _broken(reg, params):
        raise RuntimeError("leaked internal detail: /etc/shadow contents")

    register_operation("_test_broken_operation", _broken, _BrokenParams)

    with pytest.raises(InternalError) as exc_info:
        call_operation(registry, "_test_broken_operation", {})

    assert "leaked internal detail" not in str(exc_info.value)
    assert "/etc/shadow" not in str(exc_info.value)
