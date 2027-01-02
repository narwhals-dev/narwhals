from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import DUCKDB_VERSION, PANDAS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from narwhals.dtypes import DType
    from tests.utils import Constructor, ConstructorEager

INT_DATA = {"a": [[3, None, 2, 2, 4, None], [-1], None, [None, None, None], []]}
INT_EXPECTED = [11, -1, None, 0, 0]
UINT_DATA = {"a": [[3, None, 2, 2, 4, None], [1], None, [None, None, None], []]}
UINT_EXPECTED = [11, 1, None, 0, 0]
FLOAT_DATA = {"a": [[1.5, None, 2.5, 0.5, None], [-1.0], None, [None, None, None], []]}
FLOAT_EXPECTED = [4.5, -1.0, None, 0.0, 0.0]

SUM_CASES = [
    pytest.param(INT_DATA, nw.Int32(), INT_EXPECTED, id="int32"),
    pytest.param(INT_DATA, nw.Int64(), INT_EXPECTED, id="int64"),
    pytest.param(UINT_DATA, nw.UInt32(), UINT_EXPECTED, id="uint32"),
    pytest.param(FLOAT_DATA, nw.Float32(), FLOAT_EXPECTED, id="float32"),
    pytest.param(FLOAT_DATA, nw.Float64(), FLOAT_EXPECTED, id="float64"),
]


@pytest.mark.parametrize(("data", "inner_dtype", "expected"), SUM_CASES)
def test_sum_expr(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    data: dict[str, Any],
    inner_dtype: DType,
    expected: list[Any],
) -> None:
    if "cudf" in str(constructor):
        request.applymarker(pytest.mark.xfail)
    if any(backend in str(constructor) for backend in ("pandas", "dask")):
        if PANDAS_VERSION < PkgVersion("2.2"):
            pytest.skip(reason="casting to `List` needs pandas>=2.2")
        pytest.importorskip("pyarrow")
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.2"):
        reason = "version too old, duckdb 1.2 required for LambdaExpression."
        pytest.skip(reason=reason)
    if (
        any(backend in str(constructor) for backend in ("pyspark", "sqlframe"))
        and inner_dtype.is_unsigned_integer()
    ):
        pytest.skip(reason="unsigned integer dtypes are not supported by spark-like")
    result = nw.from_native(constructor(data)).select(
        nw.col("a").cast(nw.List(inner_dtype)).list.sum()
    )
    assert_equal_data(result, {"a": expected})
    # PySpark initializes `F.aggregate` with `F.lit(0.0)`, widening integer sums to Float64.
    if not ("pyspark" in str(constructor) and inner_dtype.is_integer()):
        out_dtype = result.collect_schema()["a"]
        assert out_dtype.is_integer() == inner_dtype.is_integer()
        assert out_dtype.is_float() == inner_dtype.is_float()


@pytest.mark.parametrize(("data", "inner_dtype", "expected"), SUM_CASES)
def test_sum_series(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    data: dict[str, Any],
    inner_dtype: DType,
    expected: list[Any],
) -> None:
    if any(backend in str(constructor_eager) for backend in ("cudf",)):
        request.applymarker(pytest.mark.xfail)
    if "pandas" in str(constructor_eager):
        if PANDAS_VERSION < PkgVersion("2.2"):
            pytest.skip(reason="casting to `List` needs pandas>=2.2")
        pytest.importorskip("pyarrow")
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df["a"].cast(nw.List(inner_dtype)).list.sum()
    assert_equal_data({"a": result}, {"a": expected})
    assert result.dtype.is_integer() == inner_dtype.is_integer()
    assert result.dtype.is_float() == inner_dtype.is_float()


def test_sum_pyarrow_edge_cases() -> None:
    pa = pytest.importorskip("pyarrow")

    multi_chunk = pa.chunked_array(
        [[[1.5, 2.5], None], [[], [None, None], [3.0]]], type=pa.list_(pa.float64())
    )
    res = nw.from_native(multi_chunk, series_only=True).list.sum()
    assert_equal_data({"a": res}, {"a": [4.0, None, 0.0, 0.0, 3.0]})
    assert res.to_native().type == pa.float64()

    empty = pa.chunked_array([], type=pa.list_(pa.float64()))
    res = nw.from_native(empty, series_only=True).list.sum()
    assert res.to_list() == []
    assert res.to_native().type == pa.float64()

    all_empty = pa.chunked_array([[[], []]], type=pa.list_(pa.float64()))
    res = nw.from_native(all_empty, series_only=True).list.sum()
    assert_equal_data({"a": res}, {"a": [0.0, 0.0]})
    assert res.to_native().type == pa.float64()

    all_null = pa.chunked_array([[None, None]], type=pa.list_(pa.float64()))
    res = nw.from_native(all_null, series_only=True).list.sum()
    assert_equal_data({"a": res}, {"a": [None, None]})
    assert res.to_native().type == pa.float64()

    large_list = pa.chunked_array(
        [[[1.5, 2.5], [], None, [None]]], type=pa.large_list(pa.float64())
    )
    res = nw.from_native(large_list, series_only=True).list.sum()
    assert_equal_data({"a": res}, {"a": [4.0, 0.0, None, 0.0]})
    assert res.to_native().type == pa.float64()

    int_list = pa.chunked_array([[[3, None, 2], [], None]], type=pa.list_(pa.int32()))
    res = nw.from_native(int_list, series_only=True).list.sum()
    assert_equal_data({"a": res}, {"a": [5, 0, None]})
    assert res.to_native().type == pa.int64()

    uint_list = pa.chunked_array([[[3, None, 2], [], None]], type=pa.list_(pa.uint32()))
    res = nw.from_native(uint_list, series_only=True).list.sum()
    assert_equal_data({"a": res}, {"a": [5, 0, None]})
    assert res.to_native().type == pa.uint64()

    decimal_list = pa.chunked_array(
        [[[Decimal("1.50"), None, Decimal("2.50")], [], None, [None]]],
        type=pa.list_(pa.decimal128(10, 2)),
    )
    res = nw.from_native(decimal_list, series_only=True).list.sum()
    assert_equal_data(
        {"a": res}, {"a": [Decimal("4.00"), Decimal("0.00"), None, Decimal("0.00")]}
    )
    assert res.dtype == nw.Decimal
    assert res.to_native().type == pa.decimal128(38, 2)
