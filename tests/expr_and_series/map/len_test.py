from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import InvalidOperationError
from tests.expr_and_series.map.get_test import map_frame
from tests.utils import POLARS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from tests.utils import Constructor, ConstructorEager

# A null map has no length, but a null value still counts as an entry.
data = [{"x": 1, "y": 2}, {"x": None}, {}, None]
expected = {"a": [2, 1, 0, None]}


def test_len_expr(request: pytest.FixtureRequest, constructor: Constructor) -> None:
    df = nw.from_native(map_frame(request, constructor, data))
    result = df.select(nw.col("a").map.len())
    assert_equal_data(result, expected)
    # Spark has no unsigned integers.
    dtype = nw.Int32 if df.implementation.is_spark_like() else nw.UInt32
    assert result.collect_schema()["a"] == dtype


def test_len_series(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    df = nw.from_native(map_frame(request, constructor_eager, data), eager_only=True)
    result = df["a"].map.len()
    assert_equal_data({"a": result}, expected)
    assert result.name == "a"
    assert result.dtype == nw.UInt32


@pytest.mark.parametrize("values", [[[1, 2]], ["ab"]], ids=["list", "string"])
@pytest.mark.parametrize("method", ["keys", "len"])
def test_map_rejects_non_map(
    constructor: Constructor, values: list[Any], method: str
) -> None:
    is_polars = "polars" in str(constructor)
    is_pandas_like_or_arrow = constructor.__name__.startswith(
        ("modin_", "pandas_", "pyarrow_table_")
    )
    if method == "keys" and not (
        is_polars
        or is_pandas_like_or_arrow
        or constructor.__name__.startswith(("duckdb_", "ibis_"))
    ):
        pytest.skip(reason="map.keys() not yet implemented")
    if is_polars and POLARS_VERSION < PkgVersion("2"):  # pragma: no cover
        pytest.skip(reason="covered by test_map_polars_unsupported")
    # DuckDB's `cardinality` and Ibis' `length()` would count these instead of raising.
    df = nw.from_native(constructor({"a": values}))
    expr = getattr(nw.col("a").map, method)()
    error = (
        TypeError if is_pandas_like_or_arrow or df.implementation.is_ibis() else Exception
    )
    with pytest.raises(InvalidOperationError if is_polars else error) as exc_info:
        df.lazy().select(expr).collect()
    if df.implementation.is_ibis():
        dtype = "array<int64>" if isinstance(values[0], list) else "string"
        assert str(exc_info.value) == (
            f"`map.{method}()` requires a Map expression, found {dtype}."
        )


@pytest.mark.parametrize("key_type", ["string", "large_string", "dictionary"])
def test_map_arrow_sliced_chunks(key_type: str) -> None:
    pa = pytest.importorskip("pyarrow")
    dtype = (
        pa.dictionary(pa.int8(), pa.string())
        if key_type == "dictionary"
        else getattr(pa, key_type)()
    )
    maps = pa.array(
        [[("pad", 0)], [("x", 1), ("x", 2)], [("y", None)]],
        type=pa.map_(dtype, pa.int64()),
    )
    validity = pa.array([0, None, 0], type=pa.int32()).buffers()[0]
    # The null map still spans two entries in the offsets buffer.
    masked = pa.Array.from_buffers(
        maps.type,
        len(maps),
        [validity, maps.buffers()[1]],
        null_count=1,
        children=[maps.values],
    )
    chunks = pa.chunked_array([maps.slice(1), masked.slice(1), maps.slice(2, 0)])
    series = nw.from_native(chunks, series_only=True)
    lengths = series.map.len().to_native()
    keys = series.map.keys().to_native()

    assert lengths.to_pylist() == [2, 1, None, 1]
    assert lengths.type == pa.uint32()
    assert keys.to_pylist() == [["x", "x"], ["y"], None, ["y"]]
    assert keys.type == pa.list_(dtype)


def test_map_arrow_zero_chunks() -> None:
    pa = pytest.importorskip("pyarrow")
    chunks = pa.chunked_array([], type=pa.map_(pa.string(), pa.int64()))
    series = nw.from_native(chunks, series_only=True)
    lengths = series.map.len().to_native()
    keys = series.map.keys().to_native()

    assert len(lengths) == 0
    assert lengths.type == pa.uint32()
    assert len(keys) == 0
    assert keys.type == pa.list_(pa.string())
