"""Unit coverage for aggregate: statistics computed into a handle (issue #35)."""

from __future__ import annotations

import itertools
import math

import pytest

from dale.dispatch import call_operation
from dale.errors import FieldNotFoundError, InvalidParamsError, TypeMismatchError
from dale.registry import DataRegistry

_counter = itertools.count(1)

PASSENGERS = [
    {"Pclass": 1, "Fare": 80.0, "Age": 30},
    {"Pclass": 1, "Fare": 60.0, "Age": None},
    {"Pclass": 3, "Fare": 8.0, "Age": 20},
    {"Pclass": 3, "Fare": 7.0, "Age": 40},
    {"Pclass": 2, "Fare": 20.0, "Age": 25},
]


def _name() -> str:
    return f"h{next(_counter)}"


def _load(registry: DataRegistry, records):
    return registry.create("list", records, name=_name(), description="d", created_by="fixture")


def _aggregate(registry, handle, metrics, **extra):
    return call_operation(
        registry,
        "aggregate",
        {"handle": handle, "metrics": metrics, "name": _name(), "description": "d", **extra},
    )


def test_whole_list_gives_one_record_with_the_chosen_name(registry):
    h = _load(registry, PASSENGERS)
    out = _aggregate(registry, h.name, [{"as": "mean_fare", "field": "Fare", "stat": "mean"}])
    assert out.status == "ok"
    assert registry.get(out.handle.name) == [{"mean_fare": 35.0}]


def test_all_five_stats_match_describe_on_the_same_field(registry):
    h = _load(registry, PASSENGERS)
    metrics = [
        {"as": s, "field": "Age", "stat": s} for s in ("count", "min", "max", "mean", "null_rate")
    ]
    row = registry.get(_aggregate(registry, h.name, metrics).handle.name)[0]
    described = call_operation(registry, "describe", {"handle": h.name, "field": "Age"}).result
    for stat in ("count", "min", "max", "mean", "null_rate"):
        assert row[stat] == described[stat], stat


def test_group_by_gives_one_record_per_group_in_first_seen_order(registry):
    h = _load(registry, PASSENGERS)
    out = _aggregate(
        registry,
        h.name,
        [{"as": "mean_fare", "field": "Fare", "stat": "mean"}],
        group_by=["Pclass"],
    )
    assert registry.get(out.handle.name) == [
        {"Pclass": 1, "mean_fare": 70.0},
        {"Pclass": 3, "mean_fare": 7.5},
        {"Pclass": 2, "mean_fare": 20.0},
    ]


def test_the_result_is_a_list_whose_row_count_is_the_group_count(registry):
    """The strict DABench grader reads list records and row counts, so the
    handle type is part of the contract, not an implementation detail."""
    h = _load(registry, PASSENGERS)
    out = _aggregate(
        registry, h.name, [{"as": "n", "field": "Fare", "stat": "count"}], group_by=["Pclass"]
    )
    assert out.handle.type == "list"
    assert out.handle.size == 3


def test_nan_is_treated_as_missing_like_pandas(registry):
    """describe lets a float NaN (a "nan" cell) turn the mean into NaN."""
    h = _load(registry, [{"x": 1.0}, {"x": float("nan")}, {"x": 3.0}])
    metrics = [
        {"as": "mean", "field": "x", "stat": "mean"},
        {"as": "count", "field": "x", "stat": "count"},
        {"as": "null_rate", "field": "x", "stat": "null_rate"},
    ]
    row = registry.get(_aggregate(registry, h.name, metrics).handle.name)[0]
    assert row["mean"] == 2.0
    assert row["count"] == 2
    assert math.isclose(row["null_rate"], 1 / 3)


def test_mean_of_no_values_is_null_not_an_error(registry):
    h = _load(registry, [{"x": None}, {"x": None}])
    row = registry.get(
        _aggregate(registry, h.name, [{"as": "m", "field": "x", "stat": "mean"}]).handle.name
    )[0]
    assert row == {"m": None}


def test_empty_list_gives_one_record_of_zero_count(registry):
    h = _load(registry, [])
    metrics = [
        {"as": "n", "field": "x", "stat": "count"},
        {"as": "m", "field": "x", "stat": "mean"},
    ]
    assert registry.get(_aggregate(registry, h.name, metrics).handle.name) == [{"n": 0, "m": None}]


def test_non_numeric_value_is_an_error_naming_the_type_not_the_value(registry):
    h = _load(registry, [{"x": 1}, {"x": "secret-value"}])
    with pytest.raises(TypeMismatchError) as exc:
        _aggregate(registry, h.name, [{"as": "m", "field": "x", "stat": "mean"}])
    assert "'x'" in str(exc.value)
    assert "secret-value" not in str(exc.value)


def test_booleans_are_not_numbers(registry):
    h = _load(registry, [{"x": True}, {"x": False}])
    with pytest.raises(TypeMismatchError):
        _aggregate(registry, h.name, [{"as": "m", "field": "x", "stat": "mean"}])


def test_count_and_null_rate_work_on_text(registry):
    h = _load(registry, [{"c": "a"}, {"c": None}, {"c": "b"}, {"c": "a"}])
    metrics = [
        {"as": "n", "field": "c", "stat": "count"},
        {"as": "nr", "field": "c", "stat": "null_rate"},
    ]
    assert registry.get(_aggregate(registry, h.name, metrics).handle.name) == [
        {"n": 3, "nr": 0.25}
    ]


def test_a_field_on_no_record_is_an_error_not_a_column_of_nulls(registry):
    h = _load(registry, PASSENGERS)
    with pytest.raises(FieldNotFoundError):
        _aggregate(registry, h.name, [{"as": "m", "field": "Fair", "stat": "mean"}])


def test_a_field_missing_from_some_records_counts_as_missing(registry):
    h = _load(registry, [{"x": 2}, {}, {"x": 4}])
    metrics = [
        {"as": "m", "field": "x", "stat": "mean"},
        {"as": "nr", "field": "x", "stat": "null_rate"},
    ]
    row = registry.get(_aggregate(registry, h.name, metrics).handle.name)[0]
    assert row["m"] == 3.0
    assert math.isclose(row["nr"], 1 / 3)


def test_group_field_missing_from_a_record_is_an_error(registry):
    h = _load(registry, [{"g": 1, "x": 1}, {"x": 2}])
    with pytest.raises(FieldNotFoundError):
        _aggregate(registry, h.name, [{"as": "m", "field": "x", "stat": "mean"}], group_by=["g"])


def test_a_dict_handle_is_refused_rather_than_flattened(registry):
    """describe on a group_by handle silently returns the global statistic."""
    h = _load(registry, PASSENGERS)
    grouped = call_operation(
        registry,
        "group_by",
        {"handle": h.name, "key_fields": ["Pclass"], "name": _name(), "description": "d"},
    )
    with pytest.raises(TypeMismatchError) as exc:
        _aggregate(registry, grouped.handle.name, [{"as": "m", "field": "Fare", "stat": "mean"}])
    assert "group_by" in str(exc.value)


@pytest.mark.parametrize(
    ("metrics", "group_by"),
    [
        (
            [
                {"as": "m", "field": "Fare", "stat": "mean"},
                {"as": "m", "field": "Age", "stat": "mean"},
            ],
            None,
        ),
        ([{"as": "Pclass", "field": "Fare", "stat": "mean"}], ["Pclass"]),
    ],
    ids=["two-metrics", "metric-shadows-key"],
)
def test_repeated_output_names_are_refused(registry, metrics, group_by):
    h = _load(registry, PASSENGERS)
    with pytest.raises(InvalidParamsError):
        _aggregate(registry, h.name, metrics, group_by=group_by)


def test_unknown_stat_is_refused(registry):
    h = _load(registry, PASSENGERS)
    with pytest.raises(InvalidParamsError):
        _aggregate(registry, h.name, [{"as": "s", "field": "Fare", "stat": "median"}])


def test_no_metrics_is_refused(registry):
    h = _load(registry, PASSENGERS)
    with pytest.raises(InvalidParamsError):
        _aggregate(registry, h.name, [])


def test_input_is_not_modified(registry):
    h = _load(registry, PASSENGERS)
    before = [dict(r) for r in registry.get(h.name)]
    _aggregate(registry, h.name, [{"as": "m", "field": "Fare", "stat": "mean"}], group_by=["Pclass"])
    assert registry.get(h.name) == before


# --- found by review ----------------------------------------------------------


def test_nan_group_keys_form_one_group_shown_as_none(registry):
    """load_csv makes a separate float object for every "nan" cell, and NaN
    never equals itself, so unnormalized each row would be its own group."""
    rows = [{"g": float("nan"), "x": 1}, {"g": float("nan"), "x": 2}, {"g": "a", "x": 3}]
    h = _load(registry, rows)
    out = _aggregate(
        registry, h.name, [{"as": "n", "field": "x", "stat": "count"}], group_by=["g"]
    )
    assert registry.get(out.handle.name) == [{"g": None, "n": 2}, {"g": "a", "n": 1}]


def test_missing_and_nan_keys_share_the_none_group(registry):
    h = _load(registry, [{"g": None, "x": 1}, {"g": float("nan"), "x": 2}])
    out = _aggregate(
        registry, h.name, [{"as": "n", "field": "x", "stat": "count"}], group_by=["g"]
    )
    assert registry.get(out.handle.name) == [{"g": None, "n": 2}]


def test_multi_field_group_keys(registry):
    rows = [{"a": 1, "b": "x", "v": 2}, {"a": 1, "b": "x", "v": 4}, {"a": 1, "b": "y", "v": 6}]
    h = _load(registry, rows)
    out = _aggregate(
        registry, h.name, [{"as": "m", "field": "v", "stat": "mean"}], group_by=["a", "b"]
    )
    assert registry.get(out.handle.name) == [
        {"a": 1, "b": "x", "m": 3.0},
        {"a": 1, "b": "y", "m": 6.0},
    ]


def test_an_unknown_key_in_a_metric_is_refused_not_dropped(registry):
    h = _load(registry, PASSENGERS)
    with pytest.raises(InvalidParamsError):
        _aggregate(
            registry, h.name, [{"as": "m", "field": "Fare", "stat": "mean", "round": 2}]
        )


def test_empty_output_name_is_refused(registry):
    h = _load(registry, PASSENGERS)
    with pytest.raises(InvalidParamsError):
        _aggregate(registry, h.name, [{"as": "", "field": "Fare", "stat": "mean"}])


def test_empty_group_by_is_refused_rather_than_read_as_no_grouping(registry):
    h = _load(registry, PASSENGERS)
    with pytest.raises(InvalidParamsError):
        _aggregate(registry, h.name, [{"as": "m", "field": "Fare", "stat": "mean"}], group_by=[])


def test_a_list_of_non_records_is_a_type_error_not_an_internal_error(registry):
    h = _load(registry, ["abc", "x"])
    with pytest.raises(TypeMismatchError):
        _aggregate(registry, h.name, [{"as": "n", "field": "a", "stat": "count"}])


def test_stats_match_describe_on_float_data(registry):
    rows = [{"x": v} for v in (0.1, 0.2, None, 0.7, 1e-9, 3.3)]
    h = _load(registry, rows)
    metrics = [
        {"as": s, "field": "x", "stat": s} for s in ("count", "min", "max", "mean", "null_rate")
    ]
    row = registry.get(_aggregate(registry, h.name, metrics).handle.name)[0]
    described = call_operation(registry, "describe", {"handle": h.name, "field": "x"}).result
    for stat in ("count", "min", "max", "mean", "null_rate"):
        assert row[stat] == described[stat], stat


def test_privacy_mode_error_does_not_echo_the_value():
    from dale.files import FileRegistry

    registry = DataRegistry(files=FileRegistry(), privacy_mode=True)
    h = _load(registry, [{"x": 1}, {"x": "secret-value"}])
    with pytest.raises(TypeMismatchError) as exc:
        _aggregate(registry, h.name, [{"as": "m", "field": "x", "stat": "mean"}])
    assert "secret-value" not in str(exc.value)
    assert "secret-value" not in str(getattr(exc.value, "details", ""))
