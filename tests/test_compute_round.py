"""compute_field's `round` operator (issue #35).

Added after the catalog v2 smoke test: the model computed DABench task 0's
mean with aggregate, then declined because nothing could round it to the two
decimal places the question asked for.
"""

from __future__ import annotations

import itertools
import math

import pytest

from dale.dispatch import call_operation
from dale.errors import InvalidParamsError, TypeMismatchError
from dale.registry import DataRegistry

_counter = itertools.count(1)


def _name() -> str:
    return f"h{next(_counter)}"


def _load(registry: DataRegistry, records):
    return registry.create("list", records, name=_name(), description="d", created_by="fixture")


def _round(registry, handle, places, *, field="x", as_="r"):
    out = call_operation(
        registry,
        "compute_field",
        {
            "handle": handle,
            "as": as_,
            "op": "round",
            "left": {"field": field},
            "right": {"const": places},
            "name": _name(),
            "description": "d",
        },
    )
    return registry.get(out.handle.name)


def test_rounds_to_the_given_places(registry):
    h = _load(registry, [{"x": 34.694207}])
    assert _round(registry, h.name, 2) == [{"x": 34.694207, "r": 34.69}]


def test_matches_python_and_pandas_on_ties_and_binary_values(registry):
    """Ties go to the even digit, and 2.675 is really 2.67499999... in binary.
    Both are what pandas' Series.round gives, which produced DABench's labels."""
    values = [0.5, 1.5, 2.5, 2.675, -2.5]
    h = _load(registry, [{"x": v} for v in values])
    rows = _round(registry, h.name, 0)
    assert [r["r"] for r in rows] == [round(v, 0) for v in values] == [0.0, 2.0, 2.0, 3.0, -2.0]
    h2 = _load(registry, [{"x": 2.675}])
    assert _round(registry, h2.name, 2)[0]["r"] == 2.67


def test_negative_places_round_to_tens(registry):
    h = _load(registry, [{"x": 1234}])
    assert _round(registry, h.name, -2)[0]["r"] == 1200


def test_an_int_stays_an_int(registry):
    h = _load(registry, [{"x": 7}])
    r = _round(registry, h.name, 2)[0]["r"]
    assert r == 7 and isinstance(r, int)


def test_nan_stays_nan(registry):
    h = _load(registry, [{"x": float("nan")}])
    assert math.isnan(_round(registry, h.name, 2)[0]["r"])


def test_as_an_existing_field_replaces_it(registry):
    """The form the model needs: round an aggregate's value in place, so the
    answer keeps the name the task asked for."""
    h = _load(registry, [{"Fare": 7.25}, {"Fare": 71.2833}, {"Fare": 8.05}])
    agg = call_operation(
        registry,
        "aggregate",
        {
            "handle": h.name,
            "metrics": [{"as": "mean_fare", "field": "Fare", "stat": "mean"}],
            "name": _name(),
            "description": "d",
        },
    )
    rows = _round(registry, agg.handle.name, 2, field="mean_fare", as_="mean_fare")
    assert rows == [{"mean_fare": 28.86}]


@pytest.mark.parametrize("value", ["34.6", True, None], ids=["text", "bool", "none"])
def test_a_non_number_is_refused(registry, value):
    h = _load(registry, [{"x": value}])
    with pytest.raises(TypeMismatchError):
        _round(registry, h.name, 2)


@pytest.mark.parametrize("places", [2.0, "2", True], ids=["float", "text", "bool"])
def test_places_must_be_an_integer(registry, places):
    h = _load(registry, [{"x": 1.234}])
    with pytest.raises(TypeMismatchError):
        _round(registry, h.name, places)


def _op(registry, handle, op, places, *, field="x", as_="r"):
    out = call_operation(
        registry,
        "compute_field",
        {
            "handle": handle,
            "as": as_,
            "op": op,
            "left": {"field": field},
            "right": {"const": places},
            "name": _name(),
            "description": "d",
        },
    )
    return [r[as_] for r in registry.get(out.handle.name)]


@pytest.mark.parametrize(
    ("value", "places", "floor", "ceil"),
    [
        (2.7, 0, 2, 3),
        (-2.5, 0, -3, -2),
        (3.0, 0, 3, 3),
        (7, 0, 7, 7),
        (2.3, 1, 2.3, 2.3),  # the float route gives floor 2.2: 2.3 * 10 = 22.999...
        (2.37, 1, 2.3, 2.4),
        (-2.37, 1, -2.4, -2.3),
        (1987, -1, 1980, 1990),  # a year to its decade
        (1980, -1, 1980, 1980),
        (1234.5, -2, 1200, 1300),
    ],
)
def test_floor_and_ceil(registry, value, places, floor, ceil):
    h = _load(registry, [{"x": value}])
    got_floor = _op(registry, h.name, "floor", places)[0]
    got_ceil = _op(registry, h.name, "ceil", places)[0]
    assert got_floor == floor and got_ceil == ceil
    # An int at 0 or fewer places, like math.floor; a float otherwise.
    expected_type = int if places <= 0 else float
    assert type(got_floor) is expected_type and type(got_ceil) is expected_type


def test_floor_and_ceil_pass_nan_and_infinity_through(registry):
    h = _load(registry, [{"x": float("nan")}, {"x": float("inf")}, {"x": float("-inf")}])
    floors = _op(registry, h.name, "floor", 0)
    assert math.isnan(floors[0]) and floors[1:] == [float("inf"), float("-inf")]


@pytest.mark.parametrize("op", ["floor", "ceil"])
def test_floor_and_ceil_refuse_what_round_refuses(registry, op):
    h = _load(registry, [{"x": "3.5"}])
    with pytest.raises(TypeMismatchError):
        _op(registry, h.name, op, 0)
    h2 = _load(registry, [{"x": 3.5}])
    with pytest.raises(TypeMismatchError):
        _op(registry, h2.name, op, 0.5)


def test_round_is_a_listed_operator_and_others_are_not(registry):
    h = _load(registry, [{"x": 1.5}])
    with pytest.raises(InvalidParamsError):
        call_operation(
            registry,
            "compute_field",
            {
                "handle": h.name,
                "as": "r",
                "op": "sqrt",
                "left": {"field": "x"},
                "right": {"const": 0},
                "name": _name(),
                "description": "d",
            },
        )
