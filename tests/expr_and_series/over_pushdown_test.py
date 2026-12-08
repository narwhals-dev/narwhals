from __future__ import annotations

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import DUCKDB_VERSION, Constructor, assert_equal_data


def test_over_pushdown(constructor: Constructor) -> None:
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip()
    data = {"a": [1, 2, -4, 5, 6, -1], "b": [1, 1, 1, 2, 2, 2], "i": list(range(6))}
    df = nw.from_native(constructor(data))
    result = df.select(
        "i",
        a=nw.col("a").sum().abs().over("b"),
        b=nw.col("a").abs().sum().over("b"),
        c=nw.col("a").sum().over("b"),
        d=(nw.col("a").sum() + nw.col("a").sum()).over("b"),
        e=(nw.col("a").sum().abs() + nw.col("a").abs().sum()).over("b"),
    ).sort("i")
    expected = {
        "i": [0, 1, 2, 3, 4, 5],
        "a": [1, 1, 1, 10, 10, 10],
        "b": [7, 7, 7, 12, 12, 12],
        "c": [-1, -1, -1, 10, 10, 10],
        "d": [-2, -2, -2, 20, 20, 20],
        "e": [8, 8, 8, 22, 22, 22],
    }
    assert_equal_data(result, expected)


def test_over_transformed_partition_key(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    data = {"a": [-1, 1, -1, 1], "b": [-2, 3, -5, 7]}
    df = nw.from_native(constructor(data))
    if df.implementation is not nw.Implementation.DASK:
        pytest.skip("Regression test for the Dask plugin")
    if type(df._compliant_frame).__module__.startswith("narwhals._dask"):
        # Built-in Dask is frozen: this is fixed in the narwhals-dask plugin only.
        request.applymarker(pytest.mark.xfail(raises=AssertionError))

    result = df.with_columns(
        nw.col("a", "b").abs().sum().over("a").name.suffix("_sum")
    ).sort("a", "b")
    expected = {
        "a": [-1, -1, 1, 1],
        "b": [-5, -2, 3, 7],
        "a_sum": [2, 2, 2, 2],
        "b_sum": [7, 7, 10, 10],
    }
    assert_equal_data(result, expected)
