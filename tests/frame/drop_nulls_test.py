from __future__ import annotations

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import POLARS_VERSION, Constructor, assert_equal_data

data = {"alpha": [1.0, 2.0, None, 4.0], "beta gamma": [None, 3.0, None, 5.0]}


def test_drop_nulls(constructor: Constructor) -> None:
    result = nw.from_native(constructor(data)).drop_nulls()
    expected = {"alpha": [2.0, 4.0], "beta gamma": [3.0, 5.0]}
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("subset", "expected"),
    [
        ("alpha", {"alpha": [1, 2.0, 4.0], "beta gamma": [None, 3.0, 5.0]}),
        (["alpha"], {"alpha": [1, 2.0, 4.0], "beta gamma": [None, 3.0, 5.0]}),
        (["alpha", "beta gamma"], {"alpha": [2.0, 4.0], "beta gamma": [3.0, 5.0]}),
        ([], data),
    ],
)
def test_drop_nulls_subset(
    constructor: Constructor, subset: str | list[str], expected: dict[str, float]
) -> None:
    result = nw.from_native(constructor(data)).drop_nulls(subset=subset)
    assert_equal_data(result, expected)


def test_drop_nulls_keeps_nan(constructor: Constructor) -> None:
    if any(x in str(constructor) for x in ("pandas", "modin", "cudf", "dask")):
        pytest.skip(reason="pandas-like backends treat NaN as null.")
    lf = nw.from_native(constructor({"i": [0, 1], "a": [0.0, None]})).lazy()
    result = lf.with_columns(nw.col("a") / nw.col("a")).drop_nulls("a")
    assert_equal_data(result.select("i"), {"i": [0]})


def test_drop_nulls_no_columns(constructor: Constructor) -> None:
    if any(x in str(constructor) for x in ("duckdb", "sqlframe", "ibis")):
        pytest.skip(reason="SQL tables need at least one column.")
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("0.20.26"):
        pytest.skip(reason="Polars panics on frames without columns.")
    result = nw.from_native(constructor({"a": [1]})).drop("a").drop_nulls()
    assert result.collect_schema().names() == []


def test_drop_nulls_wide(constructor: Constructor) -> None:
    data = {f"c{i}": [i, i] for i in range(400)} | {"last": [1, None]}
    result = nw.from_native(constructor(data)).lazy().drop_nulls()
    assert_equal_data(result.select("c0", "last"), {"c0": [0], "last": [1]})
