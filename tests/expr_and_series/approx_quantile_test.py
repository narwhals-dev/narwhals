from __future__ import annotations

import re
from datetime import datetime
from importlib.util import find_spec

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    DUCKDB_VERSION,
    POLARS_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
)

# Backends differ in their algorithm, so compare with the exact value within a tolerance.
TOLERANCE = 2.0
N = 1000
data = {"a": list(range(N)), "z": [float(i) for i in range(N)]}
# The built-in Dask backend is frozen, so only `narwhals-dask` has `approx_quantile`.
BUILTIN_DASK = find_spec("narwhals_dask") is None


@pytest.mark.parametrize(("q", "expected"), [(0.1, 99.9), (0.5, 499.5), (0.9, 899.1)])
def test_approx_quantile_expr(
    constructor: Constructor, q: float, expected: float, request: pytest.FixtureRequest
) -> None:
    if "dask_lazy_p2" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="single partition only"))
    df = nw.from_native(constructor(data)).lazy()
    result = df.select(nw.col("a", "z").approx_quantile(q)).collect()
    assert result["a"].item() == pytest.approx(expected, abs=TOLERANCE)
    assert result["z"].item() == pytest.approx(expected, abs=TOLERANCE)


def test_approx_quantile_int(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask_lazy_p2" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="single partition only"))
    df = nw.from_native(constructor({"a": [1, 2]})).lazy()
    result = df.select(nw.col("a").approx_quantile(1.0)).collect()
    assert_equal_data(result, {"a": [2]})


def test_approx_quantile_ignores_nulls(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask_lazy_p2" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="single partition only"))
    df = nw.from_native(constructor({"a": [None, 1.0, 1.0, None]})).lazy()
    result = df.select(nw.col("a").approx_quantile(0.5)).collect()
    assert_equal_data(result, {"a": [1.0]})


def test_approx_quantile_all_null(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask_lazy_p2" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="single partition only"))
    df = nw.from_native(constructor({"a": [1.0, None]})).lazy()
    result = df.filter(nw.col("a").is_null()).select(nw.col("a").approx_quantile(0.5))
    assert_equal_data(result.collect(), {"a": [None]})


@pytest.mark.parametrize("q", [-0.1, 1.5])
def test_approx_quantile_out_of_bounds_raises(
    constructor_eager: ConstructorEager, q: float
) -> None:
    msg = "`quantile` must be between 0.0 and 1.0"
    with pytest.raises(ValueError, match=msg):
        nw.col("a").approx_quantile(q)
    series = nw.from_native(constructor_eager({"a": [1.0]}), eager_only=True)["a"]
    with pytest.raises(ValueError, match=msg):
        series.approx_quantile(q)


def test_approx_quantile_keeps_datetime(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if any(x in str(constructor) for x in ("pyarrow_table", "ibis", "modin_pyarrow")):
        reason = "no approximate quantile for datetimes"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.36"):
        request.applymarker(pytest.mark.xfail(reason="exact quantile returns null"))
    if "dask_lazy_p2" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="single partition only"))
    values = [datetime(2020, 1, 1), datetime(2021, 1, 1), datetime(2022, 1, 1)]
    df = nw.from_native(constructor({"a": values}))
    result = df.select(nw.col("a").approx_quantile(0.5))
    assert_equal_data(result, {"a": [values[1]]})


def test_approx_quantile_group_by(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="no group-by quantile in Dask"))
    df = nw.from_native(constructor({"g": [1, 1, 2], "a": [2.0, 2.0, 4.0]})).lazy()
    result = df.group_by("g").agg(nw.col("a").approx_quantile(0.5)).sort("g").collect()
    assert_equal_data(result, {"g": [1, 2], "a": [2.0, 4.0]})


def test_approx_quantile_group_by_two_quantiles_same_column(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="no group-by quantile in Dask"))
    df = nw.from_native(constructor({"g": [1, 1, 1], "a": [1.0, 2.0, 3.0]})).lazy()
    result = (
        df.group_by("g")
        .agg(
            nw.col("a").approx_quantile(0.0).alias("low"),
            nw.col("a").approx_quantile(1.0).alias("high"),
        )
        .collect()
    )
    assert_equal_data(result, {"g": [1], "low": [1.0], "high": [3.0]})


def test_approx_quantile_group_by_all_null_group(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="no group-by quantile in Dask"))
    df = nw.from_native(constructor({"g": [1, 2], "a": [None, 1.0]})).lazy()
    result = df.group_by("g").agg(nw.col("a").approx_quantile(0.5)).sort("g").collect()
    assert_equal_data(result, {"g": [1, 2], "a": [None, 1.0]})


def test_approx_quantile_group_by_key_named_like_native_output(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="no group-by quantile in Dask"))
    data_with_clash = {"a_tdigest": [1, 1, 2], "a": [2.0, 2.0, 4.0]}
    df = nw.from_native(constructor(data_with_clash)).lazy()
    result = (
        df.group_by("a_tdigest")
        .agg(nw.col("a").approx_quantile(0.5))
        .sort("a_tdigest")
        .collect()
    )
    assert_equal_data(result, {"a_tdigest": [1, 2], "a": [2.0, 4.0]})


def test_approx_quantile_over(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask" in str(constructor) and BUILTIN_DASK:
        request.applymarker(pytest.mark.xfail(reason="needs narwhals-dask"))
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip(reason="`over` requires DuckDB 1.3.0")
    if "cudf" in str(constructor):
        reason = (
            "cuDF `groupby.transform` takes no kwargs: "
            "https://github.com/NVIDIA/cudf/issues/18159"
        )
        request.applymarker(pytest.mark.xfail(reason=reason))
    data = {"i": [0, 1, 2, 3], "g": [1, 1, 1, 2], "a": [1.0, 2.0, 3.0, 4.0]}
    df = nw.from_native(constructor(data)).lazy()
    result = (
        df.with_columns(
            lo=nw.col("a").approx_quantile(0.0).over("g"),
            hi=nw.col("a").approx_quantile(1.0).over("g"),
        )
        .select("i", "lo", "hi")
        .sort("i")
        .collect()
    )
    expected = {"i": [0, 1, 2, 3], "lo": [1.0, 1.0, 1.0, 4.0], "hi": [3.0, 3.0, 3.0, 4.0]}
    assert_equal_data(result, expected)


def test_approx_quantile_dask_multiple_partitions_raises(
    constructor: Constructor,
) -> None:
    if "dask_lazy_p2" not in str(constructor):
        pytest.skip()
    df = nw.from_native(constructor(data)).lazy()
    msg = re.escape(
        "'approx_quantile' is not implemented"
        if BUILTIN_DASK
        else "`Expr.approx_quantile` is not supported for Dask backend with multiple partitions."
    )
    with pytest.raises(NotImplementedError, match=msg):
        df.select(nw.col("a").approx_quantile(0.5)).collect()


@pytest.mark.parametrize(("q", "expected"), [(0.1, 99.9), (0.5, 499.5), (0.9, 899.1)])
def test_approx_quantile_series(
    constructor_eager: ConstructorEager, q: float, expected: float
) -> None:
    series = nw.from_native(constructor_eager(data), eager_only=True)["a"]
    assert series.approx_quantile(q) == pytest.approx(expected, abs=TOLERANCE)


def test_approx_quantile_pyarrow_null_type() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    table = pa.table({"g": [1, 1], "a": pa.nulls(2)})
    df = nw.from_native(table)
    # `assert_equal_data` also accepts NaN, so compare with `to_list`.
    assert df.select(nw.col("a").approx_quantile(0.5))["a"].to_list() == [None]
    assert df["a"].approx_quantile(0.5) is None
    result = df.group_by("g").agg(nw.col("a").approx_quantile(0.5))
    assert result["a"].to_list() == [None]
