"""aggregate's sum/std/var/median/quantile, checked against pandas (issue #35).

DABench's labels were computed with pandas, and the statistics are defined to
match it, so pandas is the oracle here rather than hand-worked numbers.
"""

from __future__ import annotations

import itertools
import math

import pytest

from dale.dispatch import call_operation
from dale.errors import InvalidParamsError, TypeMismatchError
from dale.registry import DataRegistry

pd = pytest.importorskip("pandas")

_counter = itertools.count(1)

DATASETS = {
    "floats": [0.1, 0.2, 0.7, 1e-9, 3.3, 34.694207],
    "ints-odd": [5, 1, 4, 2, 3],
    "ints-even": [7, 1, 3, 10],
    "with-missing": [2.5, None, float("nan"), 7.25, -1.0, 4.0],
    "negatives": [-3.5, -1.25, -10.0, 0.0],
    "repeated": [2.0, 2.0, 2.0, 2.0],
    "large": [1e15, 1.0, -1e15, 3.0],
}

PANDAS = {
    "sum": lambda s: s.sum(),
    "std": lambda s: s.std(),
    "var": lambda s: s.var(),
    "median": lambda s: s.median(),
    "q0": lambda s: s.quantile(0.0),
    "q25": lambda s: s.quantile(0.25),
    "q90": lambda s: s.quantile(0.9),
    "q100": lambda s: s.quantile(1.0),
}

METRICS = [
    {"as": "sum", "field": "x", "stat": "sum"},
    {"as": "std", "field": "x", "stat": "std"},
    {"as": "var", "field": "x", "stat": "var"},
    {"as": "median", "field": "x", "stat": "median"},
    {"as": "q0", "field": "x", "stat": "quantile", "q": 0.0},
    {"as": "q25", "field": "x", "stat": "quantile", "q": 0.25},
    {"as": "q90", "field": "x", "stat": "quantile", "q": 0.9},
    {"as": "q100", "field": "x", "stat": "quantile", "q": 1.0},
]


def _name() -> str:
    return f"h{next(_counter)}"


def _load(registry: DataRegistry, values):
    return registry.create(
        "list", [{"x": v} for v in values], name=_name(), description="d", created_by="fixture"
    )


def _aggregate(registry, handle, metrics, **extra):
    out = call_operation(
        registry,
        "aggregate",
        {"handle": handle, "metrics": metrics, "name": _name(), "description": "d", **extra},
    )
    return registry.get(out.handle.name)


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_every_new_stat_matches_pandas(registry, dataset):
    values = DATASETS[dataset]
    row = _aggregate(registry, _load(registry, values).name, METRICS)[0]
    series = pd.Series(values, dtype="float64")
    for name, compute in PANDAS.items():
        expected = float(compute(series))
        assert math.isclose(row[name], expected, rel_tol=1e-12, abs_tol=1e-12), (
            name,
            row[name],
            expected,
        )


def test_per_group_matches_pandas_groupby(registry):
    rows = [
        {"g": "a", "x": 1.0},
        {"g": "b", "x": 10.0},
        {"g": "a", "x": 4.0},
        {"g": "b", "x": 30.0},
        {"g": "a", "x": 2.5},
    ]
    h = registry.create("list", rows, name=_name(), description="d", created_by="fixture")
    got = _aggregate(
        registry,
        h.name,
        [{"as": "std", "field": "x", "stat": "std"}, {"as": "med", "field": "x", "stat": "median"}],
        group_by=["g"],
    )
    frame = pd.DataFrame(rows)
    expected = frame.groupby("g", sort=False)["x"].agg(["std", "median"])
    for record in got:
        assert math.isclose(record["std"], expected.loc[record["g"], "std"], rel_tol=1e-12)
        assert record["med"] == expected.loc[record["g"], "median"]


def test_std_and_var_are_sample_statistics_not_population(registry):
    """The difference that matters: pandas divides by N-1, numpy by N."""
    row = _aggregate(
        registry, _load(registry, [2, 4, 4, 4, 5, 5, 7, 9]).name, METRICS[1:3]
    )[0]
    assert math.isclose(row["var"], 32 / 7)  # population variance would be 4
    assert math.isclose(row["std"], math.sqrt(32 / 7))


def test_one_value_gives_null_std_and_var_like_pandas_nan(registry):
    row = _aggregate(registry, _load(registry, [3.0]).name, METRICS)[0]
    assert row["std"] is None and row["var"] is None
    assert row["median"] == 3.0 and row["q25"] == 3.0 and row["sum"] == 3.0


def test_no_values_gives_zero_sum_and_null_for_the_rest(registry):
    row = _aggregate(registry, _load(registry, [None, None]).name, METRICS)[0]
    assert row["sum"] == 0
    assert all(row[k] is None for k in ("std", "var", "median", "q0", "q25", "q90", "q100"))


def test_integer_sum_stays_exact(registry):
    big = [2**53, 1, 1]
    row = _aggregate(registry, _load(registry, big).name, METRICS[:1])[0]
    assert row["sum"] == 2**53 + 2 and isinstance(row["sum"], int)


def test_median_of_even_count_averages_the_middle_two(registry):
    row = _aggregate(registry, _load(registry, [1, 9, 3, 7]).name, METRICS[3:4])[0]
    assert row["median"] == 5.0


@pytest.mark.parametrize(
    "metric",
    [
        {"as": "s", "field": "x", "stat": "quantile"},
        {"as": "s", "field": "x", "stat": "quantile", "q": 1.5},
        {"as": "s", "field": "x", "stat": "quantile", "q": -0.1},
        {"as": "s", "field": "x", "stat": "median", "q": 0.5},
    ],
    ids=["quantile-without-q", "q-above-1", "q-below-0", "q-on-another-stat"],
)
def test_q_is_required_for_quantile_and_only_quantile(registry, metric):
    with pytest.raises(InvalidParamsError):
        _aggregate(registry, _load(registry, [1.0, 2.0]).name, [metric])


@pytest.mark.parametrize("stat", ["sum", "std", "var", "median"])
def test_new_stats_refuse_text(registry, stat):
    h = registry.create(
        "list", [{"x": 1.0}, {"x": "a"}], name=_name(), description="d", created_by="fixture"
    )
    with pytest.raises(TypeMismatchError):
        _aggregate(registry, h.name, [{"as": "s", "field": "x", "stat": stat}])
