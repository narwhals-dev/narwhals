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
    if method == "keys" and not is_polars:
        pytest.skip(reason="map.keys() currently requires Polars")
    if is_polars and POLARS_VERSION < PkgVersion("2"):  # pragma: no cover
        pytest.skip(reason="covered by test_map_polars_unsupported")
    # DuckDB's `cardinality` and Ibis' `length()` would count these instead of raising.
    df = nw.from_native(constructor({"a": values}))
    expr = getattr(nw.col("a").map, method)()
    with pytest.raises(InvalidOperationError if is_polars else Exception):
        df.lazy().select(expr).collect()


def test_len_arrow_sliced_chunks() -> None:
    pa = pytest.importorskip("pyarrow")
    maps = pa.array(
        [[("pad", 0)], [("x", 1), ("x", 2)], [("y", None)]],
        type=pa.map_(pa.string(), pa.int64()),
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
    result = series.map.len().to_native()

    assert result.to_pylist() == [2, 1, None, 1]
    assert result.type == pa.uint32()


def test_len_arrow_zero_chunks() -> None:
    pa = pytest.importorskip("pyarrow")
    chunks = pa.chunked_array([], type=pa.map_(pa.string(), pa.int64()))
    series = nw.from_native(chunks, series_only=True)
    result = series.map.len().to_native()

    assert len(result) == 0
    assert result.type == pa.uint32()
