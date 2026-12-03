"""Unit coverage for select_fields: keep and rename fields (issue #35)."""

from __future__ import annotations

import itertools

import pytest

from dale.dispatch import call_operation
from dale.errors import FieldNotFoundError, InvalidParamsError, TypeMismatchError
from dale.registry import DataRegistry

_counter = itertools.count(1)

ROWS = [
    {"Country": "Switzerland", "Region": "Western Europe", "Score": 7.587},
    {"Country": "Iceland", "Region": "Western Europe", "Score": 7.561},
]


def _name() -> str:
    return f"h{next(_counter)}"


def _load(registry: DataRegistry, records):
    return registry.create("list", records, name=_name(), description="d", created_by="fixture")


def _select(registry, handle, fields):
    return call_operation(
        registry,
        "select_fields",
        {"handle": handle, "fields": fields, "name": _name(), "description": "d"},
    )


def test_task_114_rename_labels_the_answer(registry):
    """The case that motivated the operation: the right value under the wrong name."""
    h = _load(registry, ROWS[:1])
    out = _select(registry, h.name, [{"field": "Country", "as": "country_with_highest_score"}])
    assert out.status == "ok"
    assert registry.get(out.handle.name) == [{"country_with_highest_score": "Switzerland"}]


def test_keeps_only_the_listed_fields_in_the_listed_order(registry):
    h = _load(registry, ROWS)
    out = _select(registry, h.name, [{"field": "Score"}, {"field": "Country"}])
    rows = registry.get(out.handle.name)
    assert rows == [
        {"Score": 7.587, "Country": "Switzerland"},
        {"Score": 7.561, "Country": "Iceland"},
    ]
    assert list(rows[0]) == ["Score", "Country"]


def test_the_same_field_can_be_selected_twice_under_two_names(registry):
    h = _load(registry, ROWS[:1])
    out = _select(registry, h.name, [{"field": "Score"}, {"field": "Score", "as": "s2"}])
    assert registry.get(out.handle.name) == [{"Score": 7.587, "s2": 7.587}]


def test_a_field_missing_from_any_record_is_an_error(registry):
    h = _load(registry, [{"a": 1}, {"b": 2}])
    with pytest.raises(FieldNotFoundError):
        _select(registry, h.name, [{"field": "a"}])


def test_repeated_output_names_are_refused(registry):
    h = _load(registry, ROWS)
    with pytest.raises(InvalidParamsError):
        _select(registry, h.name, [{"field": "Country", "as": "x"}, {"field": "Region", "as": "x"}])


def test_a_rename_onto_another_selected_name_is_refused(registry):
    h = _load(registry, ROWS)
    with pytest.raises(InvalidParamsError):
        _select(registry, h.name, [{"field": "Country", "as": "Region"}, {"field": "Region"}])


def test_no_fields_is_refused(registry):
    h = _load(registry, ROWS)
    with pytest.raises(InvalidParamsError):
        _select(registry, h.name, [])


def test_a_dict_handle_is_refused(registry):
    h = _load(registry, ROWS)
    indexed = call_operation(
        registry,
        "index_by",
        {"handle": h.name, "key_fields": ["Country"], "name": _name(), "description": "d"},
    )
    with pytest.raises(TypeMismatchError):
        _select(registry, indexed.handle.name, [{"field": "Score"}])


def test_empty_list_gives_empty_list(registry):
    h = _load(registry, [])
    out = _select(registry, h.name, [{"field": "a"}])
    assert registry.get(out.handle.name) == []


def test_input_is_not_modified(registry):
    h = _load(registry, ROWS)
    before = [dict(r) for r in registry.get(h.name)]
    _select(registry, h.name, [{"field": "Country", "as": "c"}])
    assert registry.get(h.name) == before


# --- found by review ----------------------------------------------------------


def test_a_misspelled_rename_key_is_refused_not_dropped(registry):
    """The task-114 failure again, but silent: without extra="forbid" this
    validated, dropped the rename, and returned the field as `Country`."""
    h = _load(registry, ROWS[:1])
    with pytest.raises(InvalidParamsError):
        _select(registry, h.name, [{"field": "Country", "rename": "country_with_highest_score"}])


def test_empty_new_name_is_refused(registry):
    h = _load(registry, ROWS)
    with pytest.raises(InvalidParamsError):
        _select(registry, h.name, [{"field": "Country", "as": ""}])


def test_a_list_of_non_records_is_a_type_error(registry):
    h = _load(registry, ["abc", "x"])
    with pytest.raises(TypeMismatchError):
        _select(registry, h.name, [{"field": "a"}])
