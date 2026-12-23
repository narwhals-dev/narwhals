from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

import hypothesis.strategies as st
import pytest
from hypothesis import HealthCheck, given, settings
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    DUCKDB_VERSION,
    POLARS_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
)

if TYPE_CHECKING:
    from narwhals.typing import IntoDType

pytest.importorskip("pandas")
import pandas as pd

data = {"a": [1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0]}

kwargs_and_expected = (
    {
        "name": "x1",
        "kwargs": {"window_size": 3},
        "expected": [None, None, 1 / 3, 1, 4 / 3, 7 / 3, 3],
    },
    {
        "name": "x2",
        "kwargs": {"window_size": 3, "min_samples": 1},
        "expected": [None, 0.5, 1 / 3, 1.0, 4 / 3, 7 / 3, 3],
    },
    {
        "name": "x3",
        "kwargs": {"window_size": 2, "min_samples": 1},
        "expected": [None, 0.5, 0.5, 2.0, 2.0, 4.5, 4.5],
    },
    {
        "name": "x4",
        "kwargs": {"window_size": 5, "min_samples": 1, "center": True},
        "expected": [1 / 3, 11 / 12, 4 / 5, 17 / 10, 2.0, 2.25, 3],
    },
    {
        "name": "x5",
        "kwargs": {"window_size": 4, "min_samples": 1, "center": True},
        "expected": [0.5, 1 / 3, 11 / 12, 11 / 12, 2.25, 2.25, 3],
    },
    {
        "name": "x6",
        "kwargs": {"window_size": 3, "ddof": 2},
        "expected": [None, None, 2 / 3, 2.0, 8 / 3, 14 / 3, 6.0],
    },
)


@pytest.mark.parametrize("kwargs_and_expected", kwargs_and_expected)
def test_rolling_var_expr(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    kwargs_and_expected: dict[str, Any],
) -> None:
    name = kwargs_and_expected["name"]
    kwargs = kwargs_and_expected["kwargs"]
    expected = kwargs_and_expected["expected"]

    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("1"):
        # TODO(FBruzzesi): Dask is raising the following error:
        # NotImplementedError: Partition size is less than overlapping window size.
        # Try using ``df.repartition`` to increase the partition size.
        request.applymarker(pytest.mark.xfail)

    df = nw.from_native(constructor_eager(data))
    result = df.select(nw.col("a").rolling_var(**kwargs).alias(name))

    assert_equal_data(result, {name: expected})


@pytest.mark.filterwarnings(
    "ignore:`Series.rolling_var` is being called from the stable API although considered an unstable feature."
)
@pytest.mark.parametrize("kwargs_and_expected", kwargs_and_expected)
def test_rolling_var_series(
    constructor_eager: ConstructorEager, kwargs_and_expected: dict[str, Any]
) -> None:
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("1"):
        pytest.skip(reason="`rolling_var` requires Polars 1.0")

    name = kwargs_and_expected["name"]
    kwargs = kwargs_and_expected["kwargs"]
    expected = kwargs_and_expected["expected"]

    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(df["a"].rolling_var(**kwargs).alias(name))

    assert_equal_data(result, {name: expected})


def test_rolling_var_series_with_nulls(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("1"):
        pytest.skip(reason="`rolling_var` requires Polars 1.0")
    data = {"a": [1.0, None, 2.0, None, 4.0]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df["a"].rolling_var(3, min_samples=1, center=True)
    # Windows with a single valid value have no variance for `ddof=1`.
    assert_equal_data({"a": result}, {"a": [None, 0.5, None, 2.0, None]})


@pytest.mark.parametrize("ddof", [2, 3])
def test_rolling_var_series_count_not_above_ddof(
    constructor_eager: ConstructorEager, ddof: int
) -> None:
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("1"):
        pytest.skip(reason="`rolling_var` requires Polars 1.0")
    df = nw.from_native(constructor_eager({"a": [1.0, 3.0]}), eager_only=True)
    result = df["a"].rolling_var(2, min_samples=2, ddof=ddof)
    assert_equal_data({"a": result}, {"a": [None, None]})
    assert result.is_null().all()


@given(center=st.booleans(), values=st.lists(st.floats(-10, 10), min_size=5, max_size=10))
@settings(suppress_health_check=[HealthCheck.too_slow])
@pytest.mark.slow
@pytest.mark.skipif(POLARS_VERSION < PkgVersion("1"), reason="different null behavior")
@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:.*:narwhals.exceptions.NarwhalsUnstableWarning")
def test_rolling_var_hypothesis(center: bool, values: list[float]) -> None:  # noqa: FBT001
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    s = pd.Series(values)
    window_size = random.randint(2, len(s))  # noqa: S311
    min_samples = random.randint(2, window_size)  # noqa: S311
    ddof = random.randint(0, min_samples - 1)  # noqa: S311
    mask = random.sample(range(len(s)), 2)

    s[mask] = None
    df = pd.DataFrame({"a": s})
    expected = (
        s.rolling(window=window_size, center=center, min_periods=min_samples)
        .var(ddof=ddof)
        .to_frame("a")
    )

    result = nw.from_native(pa.Table.from_pandas(df)).select(
        nw.col("a").rolling_var(
            window_size, center=center, min_samples=min_samples, ddof=ddof
        )
    )
    expected_dict = nw.from_native(expected, eager_only=True).to_dict(as_series=False)
    assert_equal_data(result, expected_dict)


@given(center=st.booleans(), values=st.lists(st.floats(-10, 10), min_size=5, max_size=10))
@settings(suppress_health_check=[HealthCheck.too_slow])
@pytest.mark.slow
@pytest.mark.skipif(POLARS_VERSION < PkgVersion("1"), reason="different null behavior")
@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:.*:narwhals.exceptions.NarwhalsUnstableWarning")
def test_rolling_var_hypothesis_polars(center: bool, values: list[float]) -> None:  # noqa: FBT001
    pytest.importorskip("polars")
    import polars as pl

    s = pd.Series(values)
    window_size = random.randint(2, len(s))  # noqa: S311
    min_samples = random.randint(2, window_size)  # noqa: S311
    ddof = random.randint(0, min_samples - 1)  # noqa: S311
    mask = random.sample(range(len(s)), 2)

    s[mask] = None
    df = pd.DataFrame({"a": s})
    expected = (
        s.rolling(window=window_size, center=center, min_periods=min_samples)
        .var(ddof=ddof)
        .to_frame("a")
    )

    result = nw.from_native(pl.from_pandas(df)).select(
        nw.col("a").rolling_var(
            window_size, center=center, min_samples=min_samples, ddof=ddof
        )
    )
    expected_dict = nw.from_native(expected, eager_only=True).to_dict(as_series=False)
    assert_equal_data(result, expected_dict)


@pytest.mark.parametrize(
    ("expected_a", "window_size", "min_samples", "center", "ddof"),
    [
        ([None, None, 0.25, None, None, 1, 6.25], 2, None, False, 0),
        ([None, None, 0.5, None, None, 2, 12.5], 2, 2, False, 1),
        ([None, None, 0.5, 0.5, 2, 2, 13], 3, 2, False, 1),
        ([0, None, 0.25, 0.25, 1, 1, 8.666666666666666], 3, 1, False, 0),
        ([0.5, None, 0.5, 2, 2, 13, 12.5], 3, 1, True, 1),
        ([0.5, None, 0.5, 2.333333333333333, 4, 13, 13], 4, 1, True, 1),
        (
            [
                0.25,
                0.25,
                1.5555555555555554,
                3.6874999999999996,
                11.1875,
                8.666666666666666,
                8.666666666666666,
            ],
            5,
            1,
            True,
            0,
        ),
    ],
)
def test_rolling_var_expr_lazy_ungrouped(
    constructor: Constructor,
    expected_a: list[float],
    window_size: int,
    min_samples: int,
    request: pytest.FixtureRequest,
    *,
    center: bool,
    ddof: int,
) -> None:
    if ("polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.9")) or (
        "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3")
    ):
        pytest.skip(reason="`over(order_by=...)` requires Polars 1.9 and DuckDB 1.3")
    if "polars" in str(constructor) and (
        POLARS_VERSION == PkgVersion("1.24") and window_size == 2
    ):
        # Windows following a null return NaN.
        reason = "https://github.com/pola-rs/polars/issues/21758"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if "modin" in str(constructor):
        # unreliable
        pytest.skip()
    if "dask" in str(constructor) and ddof != 1:
        # Only `ddof=1` is supported
        pytest.skip()
    data = {
        "a": [1, None, 2, None, 4, 6, 11],
        "b": [1, None, 2, 3, 4, 5, 6],
        "i": list(range(7)),
    }
    df = nw.from_native(constructor(data))
    result = (
        df.with_columns(
            nw.col("a")
            .rolling_var(window_size, min_samples=min_samples, center=center, ddof=ddof)
            .over(order_by="b")
        )
        .select("a", "i")
        .sort("i")
    )
    expected = {"a": expected_a, "i": list(range(7))}
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("expected_a", "window_size", "min_samples", "center", "ddof"),
    [
        ([None, None, 0.25, None, None, 1, 6.25], 2, None, False, 0),
        ([None, None, 0.5, None, None, 2, 12.5], 2, 2, False, 1),
        ([None, None, 0.5, 0.5, None, 2, 13], 3, 2, False, 1),
        ([0, None, 0.25, 0.25, 0, 1, 8.666666666666666], 3, 1, False, 0),
        ([0.5, None, 0.5, None, 2, 13, 12.5], 3, 1, True, 1),
        ([0.5, None, 0.5, 0.5, 2, 13, 13], 4, 1, True, 1),
        (
            [
                0.25,
                0.25,
                0.25,
                0.25,
                8.666666666666666,
                8.666666666666666,
                8.666666666666666,
            ],
            5,
            1,
            True,
            0,
        ),
    ],
)
def test_rolling_var_expr_lazy_grouped(
    constructor: Constructor,
    expected_a: list[float],
    window_size: int,
    min_samples: int,
    request: pytest.FixtureRequest,
    *,
    center: bool,
    ddof: int,
) -> None:
    if ("polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.9")) or (
        "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3")
    ):
        pytest.skip(reason="`over(order_by=...)` requires Polars 1.9 and DuckDB 1.3")
    if any(x in str(constructor) for x in ("dask", "pyarrow_table")):
        request.applymarker(pytest.mark.xfail)
    if "modin" in str(constructor):
        # unreliable
        pytest.skip()
    data = {
        "a": [1, None, 2, None, 4, 6, 11],
        "g": [1, 1, 1, 1, 2, 2, 2],
        "b": [1, None, 2, 3, 4, 5, 6],
        "i": list(range(7)),
    }
    df = nw.from_native(constructor(data))
    result = (
        df.with_columns(
            nw.col("a")
            .rolling_var(window_size, min_samples=min_samples, center=center, ddof=ddof)
            .over("g", order_by="b")
        )
        .sort("i")
        .select("a")
    )
    expected = {"a": expected_a}
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([1e8, 1e8 + 1, 1e8 + 2, 1e8 + 3, 1e8 + 4], nw.Float64),
        ([3_000_000_000 + i for i in range(5)], nw.Int64),
        ([1.0, 2.0, 3.0, 4.0, 1e12], nw.Float64),
        ([1.0, 2.0, 3.0, 4.0] + [1e4] * 5, nw.Float32),
        ([1.0, 2.0, 3.0, 4.0] + [1e8] * 5, nw.Float64),
    ],
    ids=["large-floats", "large-ints", "later-outlier", "later-jump-f32", "later-jump"],
)
def test_rolling_var_large_values(
    constructor_eager: ConstructorEager, values: list[float], dtype: IntoDType
) -> None:
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("1"):
        pytest.skip()
    df = nw.from_native(constructor_eager({"a": values}), eager_only=True)
    result = df.select(nw.col("a").cast(dtype).rolling_var(window_size=3)).head(4)
    assert_equal_data(result, {"a": [None, None, 1.0, 1.0]})


def test_rolling_var_pyarrow_only_own_window() -> None:
    pa = pytest.importorskip("pyarrow")

    def rolling_var(values: Any) -> Any:
        df = nw.from_native(pa.table({"a": values}), eager_only=True)
        return df.select(nw.col("a").rolling_var(window_size=3))["a"].to_list()

    assert rolling_var([float("nan"), 1.0, 2.0, 3.0])[3] == 1.0
    assert rolling_var([0.1, 0.1, 0.1, 0.7, 0.7, 0.7])[5] == 0.0
    assert rolling_var([1e12, 1e12 + 1, 1e12 + 1])[2] == pytest.approx(1 / 3, rel=1e-12)
    # Integers beyond 2**53 are fine as long as their differences are not.
    assert rolling_var([2**53 + 2, 2**53 + 3, 2**53 + 4])[2] == 1.0
    assert rolling_var([1, 2, 3, -(2**53)])[2] == 1.0
    assert rolling_var(pa.array([-128, 127, 127], pa.int8()))[2] == 21675.0
    assert rolling_var(pa.array([None, None, None], pa.int64())) == [None] * 3
    # Too spread out for float64 to be exact: raise rather than return a wrong value.
    for values in (
        pa.array([-9 * 10**18, 9 * 10**18, 9 * 10**18]),
        pa.array([2**63, 2**63 + 1, 2**63], pa.uint64()),
    ):
        with pytest.raises(pa.ArrowInvalid):
            rolling_var(values)
