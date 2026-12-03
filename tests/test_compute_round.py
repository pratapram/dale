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
