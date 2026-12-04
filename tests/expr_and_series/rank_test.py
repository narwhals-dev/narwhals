from __future__ import annotations

from contextlib import nullcontext as does_not_raise
from typing import Literal

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    DUCKDB_VERSION,
    PANDAS_VERSION,
    POLARS_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    is_windows,
    skip_if_no_categorical_ordering,
)

rank_methods = ["average", "min", "max", "dense", "ordinal"]

data_int = {"a": [3, 6, 1, 1, None, 6], "b": [1, 1, 2, 1, 2, 2], "i": [1, 2, 3, 4, 5, 6]}
data_float = {
    "a": [3.1, 6.1, 1.5, 1.5, None, 6.1],
    "b": [1, 1, 2, 1, 2, 2],
    "i": [1, 2, 3, 4, 5, 6],
}

expected = {
    "average": [3.0, 4.5, 1.5, 1.5, None, 4.5],
    "min": [3, 4, 1, 1, None, 4],
    "max": [3, 5, 2, 2, None, 5],
    "dense": [2, 3, 1, 1, None, 3],
    "ordinal": [3, 4, 1, 2, None, 5],
}

expected_desc = {
    "average": [3.0, 1.5, 4.5, 4.5, None, 1.5],
    "min": [3, 1, 4, 4, None, 1],
    "max": [3, 2, 5, 5, None, 2],
    "dense": [2, 1, 3, 3, None, 1],
    "ordinal": [3, 1, 4, 5, None, 2],
}

expected_over = {
    "average": [2.0, 3.0, 1.0, 1.0, None, 2.0],
    "min": [2, 3, 1, 1, None, 2],
    "max": [2, 3, 1, 1, None, 2],
    "dense": [2, 3, 1, 1, None, 2],
    "ordinal": [2, 3, 1, 1, None, 2],
}

expected_over_desc = {
    "average": [2.0, 1.0, 2.0, 3.0, None, 1.0],
    "min": [2, 1, 2, 3, None, 1],
    "max": [2, 1, 2, 3, None, 1],
    "dense": [2, 1, 2, 3, None, 1],
    "ordinal": [2, 1, 2, 3, None, 1],
}


@pytest.mark.parametrize("method", rank_methods)
@pytest.mark.parametrize("data", [data_int, data_float])
def test_rank_expr(
    constructor_eager: ConstructorEager,
    method: Literal["average", "min", "max", "dense", "ordinal"],
    data: dict[str, list[float]],
) -> None:
    if (
        any(x in str(constructor_eager) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if (
        "pandas_pyarrow" in str(constructor_eager)
        and PANDAS_VERSION < PkgVersion("2.1")
        and isinstance(data["a"][0], int)
    ):
        pytest.skip()

    df = nw.from_native(constructor_eager(data))

    result = df.select(nw.col("a").rank(method=method))
    expected_data = {"a": expected[method]}
    assert_equal_data(result, expected_data)


@pytest.mark.parametrize("method", rank_methods)
@pytest.mark.parametrize("data", [data_int, data_float])
def test_rank_series(
    constructor_eager: ConstructorEager,
    method: Literal["average", "min", "max", "dense", "ordinal"],
    data: dict[str, list[float]],
) -> None:
    if (
        any(x in str(constructor_eager) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if (
        "pandas_pyarrow" in str(constructor_eager)
        and PANDAS_VERSION < PkgVersion("2.1")
        and isinstance(data["a"][0], int)
    ):
        pytest.skip()

    df = nw.from_native(constructor_eager(data), eager_only=True)

    result = {"a": df["a"].rank(method=method)}
    expected_data = {"a": expected[method]}
    assert_equal_data(result, expected_data)


@pytest.mark.parametrize("method", rank_methods)
def test_rank_empty(
    constructor_eager: ConstructorEager,
    method: Literal["average", "min", "max", "dense", "ordinal"],
) -> None:
    if (
        any(x in str(constructor_eager) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    # Filtering out every row leaves pyarrow with a zero-chunk column
    df = nw.from_native(constructor_eager(data_float)).filter(nw.col("i") > 99)
    result = df.select(nw.col("a").rank(method=method))
    assert_equal_data(result, {"a": []})


@pytest.mark.parametrize("descending", [False, True])
def test_rank_average_pyarrow_chunks(*, descending: bool) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.compute as pc

    nan = float("nan")
    values = pa.chunked_array([[3.0, None, nan, 1.0], [1.0, nan, 2.0]])
    series = nw.from_native(values, series_only=True)
    result = series.rank(method="average", descending=descending).to_native()

    order: Literal["ascending", "descending"] = (
        "descending" if descending else "ascending"
    )
    # Older Arrow versions require a single array for rank.
    combined = values.combine_chunks()
    rank_min = pc.rank(combined, sort_keys=order, tiebreaker="min")
    rank_max = pc.rank(combined, sort_keys=order, tiebreaker="max")
    expected = pc.if_else(
        pc.is_null(combined), None, pc.divide(pc.add(rank_min, rank_max), 2.0)
    )
    assert result.equals(pa.chunked_array([expected]))


@pytest.mark.skipif(PANDAS_VERSION < PkgVersion("2.1"), reason="too old for nullable")
def test_rank_series_pandas_namesless() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    s = nw.from_native(pd.Series([1, 2, 3, None], dtype="Int64"), series_only=True)
    result = s.rank(method="min")
    assert result.name is None
    assert_equal_data({"a": result}, {"a": [1, 2, 3, None]})


@pytest.mark.parametrize("method", rank_methods)
def test_rank_expr_in_over_context(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    method: Literal["average", "min", "max", "dense", "ordinal"],
) -> None:
    if (
        any(x in str(constructor) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if any(x in str(constructor) for x in ("pyarrow_table", "dask", "cudf")):
        # Pyarrow raises:
        # > pyarrow.lib.ArrowKeyError: No function registered with name: hash_rank
        # We can handle that to provide a better error message.
        # cudf: https://github.com/rapidsai/cudf/issues/18159
        request.applymarker(pytest.mark.xfail)

    if "pandas_pyarrow" in str(constructor) and PANDAS_VERSION < PkgVersion("2.1"):
        pytest.skip(reason="bug in old version")
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip(reason="too old version")

    df = nw.from_native(constructor(data_float))

    result = (
        df.with_columns(a=nw.col("a").rank(method=method).over("b")).sort("i").select("a")
    )
    expected_data = {"a": expected_over[method]}
    assert_equal_data(result, expected_data)


def test_invalid_method_raise(constructor_eager: ConstructorEager) -> None:
    method = "invalid_method_name"
    df = nw.from_native(constructor_eager(data_float))

    msg = (
        "Ranking method must be one of {'average', 'min', 'max', 'dense', 'ordinal'}. "
        f"Found '{method}'"
    )

    with pytest.raises(ValueError, match=msg):
        df.select(nw.col("a").rank(method=method))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=msg):
        df.lazy().collect()["a"].rank(method=method)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", rank_methods)
@pytest.mark.parametrize("data", [data_int, data_float])
def test_lazy_rank_expr(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    method: Literal["average", "min", "max", "dense", "ordinal"],
    data: dict[str, list[float]],
) -> None:
    if (
        any(x in str(constructor) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if (
        "pandas_pyarrow" in str(constructor)
        and PANDAS_VERSION < PkgVersion("2.1")
        and isinstance(data["a"][0], int)
    ):
        pytest.skip()

    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip()

    if "dask" in str(constructor):
        # `rank` is not implemented in Dask
        request.applymarker(pytest.mark.xfail)

    df = nw.from_native(constructor(data))

    result = df.with_columns(a=nw.col("a").rank(method=method)).sort("i").select("a")
    expected_data = {"a": expected[method]}
    assert_equal_data(result, expected_data)


@pytest.mark.parametrize("method", rank_methods)
@pytest.mark.parametrize("data", [data_int, data_float])
def test_lazy_rank_expr_desc(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    method: Literal["average", "min", "max", "dense", "ordinal"],
    data: dict[str, list[float]],
) -> None:
    if (
        any(x in str(constructor) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if (
        "pandas_pyarrow" in str(constructor)
        and PANDAS_VERSION < PkgVersion("2.1")
        and isinstance(data["a"][0], int)
    ):
        pytest.skip()

    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip()

    if "dask" in str(constructor):
        # `rank` is not implemented in Dask
        request.applymarker(pytest.mark.xfail)

    df = nw.from_native(constructor(data))

    result = (
        df.with_columns(a=nw.col("a").rank(method=method, descending=True))
        .sort("i")
        .select("a")
    )
    expected_data = {"a": expected_desc[method]}
    assert_equal_data(result, expected_data)


@pytest.mark.parametrize("method", rank_methods)
def test_rank_expr_in_over_desc(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    method: Literal["average", "min", "max", "dense", "ordinal"],
) -> None:
    if (
        any(x in str(constructor) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if any(x in str(constructor) for x in ("pyarrow_table", "dask", "cudf")):
        # Pyarrow raises:
        # > pyarrow.lib.ArrowKeyError: No function registered with name: hash_rank
        # We can handle that to provide a better error message.
        # cudf: https://github.com/rapidsai/cudf/issues/18159
        request.applymarker(pytest.mark.xfail)

    if "pandas_pyarrow" in str(constructor) and PANDAS_VERSION < PkgVersion("2.1"):
        pytest.skip(reason="bug in old version")
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip(reason="too old version")

    df = nw.from_native(constructor(data_float))

    result = (
        df.with_columns(a=nw.col("a").rank(method=method, descending=True).over("b"))
        .sort("i")
        .select("a")
    )
    expected_data = {"a": expected_over_desc[method]}
    assert_equal_data(result, expected_data)


def test_rank_with_order_by(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if (
        any(x in str(constructor) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if "dask" in str(constructor):
        # `rank` is not implemented in Dask
        request.applymarker(pytest.mark.xfail)
    if "pandas_pyarrow" in str(constructor) and PANDAS_VERSION < PkgVersion("2.1"):
        pytest.skip(reason="bug in old version")
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.10"):
        pytest.skip(reason="too old")
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip(reason="too old version")

    context = (
        pytest.raises(NotImplementedError)
        if any(x in str(constructor) for x in ("pyspark", "duckdb", "ibis"))
        else does_not_raise()
    )

    df = nw.from_native(
        constructor(
            {"a": [1, 1, 2, 2, 3, 3], "b": [3, None, 4, 3, 5, 6], "i": list(range(6))}
        )
    )
    with context:
        result = df.with_columns(c=nw.col("a").rank("ordinal").over(order_by="b")).sort(
            "i"
        )
        expected = {
            "a": [1, 1, 2, 2, 3, 3],
            "b": [3, None, 4, 3, 5, 6],
            "i": [0, 1, 2, 3, 4, 5],
            "c": [2, 1, 4, 3, 5, 6],
        }
        assert_equal_data(result, expected)

    with context:
        # gh 3177
        df = nw.from_native(constructor({"i": [0, 1, 2], "j": [1, 2, 1]}))
        result = (
            df.with_columns(z=nw.col("j").rank("min").over(order_by="i"))
            .sort("i")
            .select("z")
        )
        expected = {"z": [1.0, 3.0, 1.0]}
        assert_equal_data(result, expected)


def test_rank_with_order_by_and_partition_by(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if (
        any(x in str(constructor) for x in ("pandas_pyarrow", "modin_pyarrow"))
        and is_windows()
    ):
        # https://github.com/pandas-dev/pandas/issues/61896
        pytest.skip()
    if any(x in str(constructor) for x in ("dask", "pyarrow_table", "cudf")):
        # `rank` is not implemented in Dask
        # pyarrow only supports aggregations in `over(partition_by=...)`
        # cudf: https://github.com/rapidsai/cudf/issues/18159
        request.applymarker(pytest.mark.xfail)
    if "pandas_pyarrow" in str(constructor) and PANDAS_VERSION < PkgVersion("2.1"):
        pytest.skip(reason="bug in old version")
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.10"):
        pytest.skip(reason="too old")
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip(reason="too old version")

    df = nw.from_native(
        constructor(
            {
                "a": [1, 1, 2, 2, 3, 3],
                "b": [3, None, 4, 3, 5, 6],
                "i": list(range(6)),
                "g": ["x", "x", "x", "y", "y", "y"],
            }
        )
    )
    context = (
        pytest.raises(NotImplementedError)
        if any(x in str(constructor) for x in ("pyspark", "duckdb", "ibis"))
        else does_not_raise()
    )
    with context:
        result = df.with_columns(
            c=nw.col("a").rank("ordinal").over("g", order_by="b")
        ).sort("i")
        expected = {
            "a": [1, 1, 2, 2, 3, 3],
            "b": [3, None, 4, 3, 5, 6],
            "i": [0, 1, 2, 3, 4, 5],
            "g": ["x", "x", "x", "y", "y", "y"],
            "c": [2, 1, 3, 1, 2, 3],
        }
        assert_equal_data(result, expected)


def test_rank_categorical(constructor: Constructor) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3841
    skip_if_no_categorical_ordering(constructor)

    data = {"c": ["dog", "cat", "cat", "bird", "dog"], "i": [1, 2, 3, 4, 5]}
    df = nw.from_native(constructor(data))
    result = (
        df.with_columns(r=nw.col("c").cast(nw.Categorical()).rank("dense"))
        .sort("i")
        .select("i", "r")
    )
    assert_equal_data(result, {"i": [1, 2, 3, 4, 5], "r": [3, 2, 2, 1, 3]})
