from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.expr_and_series.map.get_test import map_frame
from tests.utils import PANDAS_VERSION, POLARS_VERSION, assert_equal_data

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
def test_len_non_map(constructor: Constructor, values: list[Any]) -> None:
    name = str(constructor)
    if any(backend in name for backend in ("dask", "cudf")):
        pytest.skip(reason="map namespace unavailable")
    if "polars" in name and POLARS_VERSION < PkgVersion("2"):  # pragma: no cover
        pytest.skip(reason="covered by test_map_polars_unsupported")

    df = nw.from_native(constructor({"a": values})).lazy()
    match = r"(?i)map_keys|requires (?:a |the )?map\b|pyarrow map type|not a map"
    with pytest.raises(Exception, match=match):
        df.select(nw.col("a").map.len()).collect()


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


@pytest.mark.skipif(
    not PkgVersion("2.0") <= PANDAS_VERSION < PkgVersion("2.1"),
    reason="exercises the map namespace version check on pandas 2.0",
)
def test_map_pandas_unsupported_version() -> None:  # pragma: no cover - Old pandas CI.
    pd = pytest.importorskip("pandas", minversion="2.0")
    pa = pytest.importorskip("pyarrow")

    maps = pa.array([[("x", 1)]], type=pa.map_(pa.string(), pa.int64()))
    native = pd.Series(maps, dtype=pd.ArrowDtype(maps.type), name="a")
    series = nw.from_native(native, series_only=True)
    frame = nw.from_native(native.to_frame())
    msg = r"`map` namespace is only supported for 'pandas>=2\.1'"

    with pytest.raises(NotImplementedError, match=msg):
        series.map.len()
    with pytest.raises(NotImplementedError, match=msg):
        series.map.get("x")
    with pytest.raises(NotImplementedError, match=msg):
        frame.select(nw.col("a").map.len())
    with pytest.raises(NotImplementedError, match=msg):
        frame.select(nw.col("a").map.get("x"))
