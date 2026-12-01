from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.expr_and_series.map.get_test import map_frame
from tests.utils import PANDAS_VERSION, POLARS_VERSION, assert_equal_data

if TYPE_CHECKING:
    import pandas as pd

    from tests.utils import Constructor, ConstructorEager, ConstructorPandasLike

# A null map has no length, but a null value still counts as an entry.
data = [{"x": 1, "y": 2}, {"x": None}, {}, None]
expected = {"a": [2, 1, 0, None]}


def skip_pizzlies(constructor: Constructor) -> None:
    if constructor.__module__ == "pizzlies.testing":
        pytest.skip(reason="Pizzlies does not support Map dtype")


def test_len_expr(request: pytest.FixtureRequest, constructor: Constructor) -> None:
    skip_pizzlies(constructor)
    df = nw.from_native(map_frame(request, constructor, data, include_row_id=True))
    result = df.select("row_id", nw.col("a").map.len()).sort("row_id")
    # Spark has no unsigned integers.
    dtype = nw.Int32 if df.implementation.is_spark_like() else nw.UInt32
    assert result.collect_schema()["a"] == dtype

    if result.implementation.is_ibis():
        import pyarrow as pa

        result = result.collect("pyarrow")
        assert result.to_native()["a"].type == pa.uint32()

    assert_equal_data(result, {"row_id": list(range(len(data))), **expected})


def test_len_series(
    request: pytest.FixtureRequest, constructor_eager: ConstructorEager
) -> None:
    skip_pizzlies(constructor_eager)
    df = nw.from_native(map_frame(request, constructor_eager, data), eager_only=True)
    result = df["a"].map.len()
    assert_equal_data({"a": result}, expected)
    assert result.name == "a"
    assert result.dtype == nw.UInt32


@pytest.mark.parametrize("dtype", ["array<int64>", "string"])
def test_len_ibis_non_map(
    dtype: str,
) -> None:  # pragma: no cover - Ibis runs in separate CI.
    ibis = pytest.importorskip("ibis")
    frame = nw.from_native(ibis.table({"a": dtype}, name="non_maps"))
    msg = re.escape(f"`map.len()` requires a Map expression, found {dtype}.")
    with pytest.raises(TypeError, match=msg):
        frame.select(nw.col("a").map.len())


@pytest.mark.parametrize("list_size", [-1, 2], ids=["list", "array"])
def test_len_duckdb_non_map(list_size: int) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import duckdb
    import pyarrow as pa

    data = pa.array([[1, 2]], type=pa.list_(pa.int64(), list_size))
    frame = nw.from_native(duckdb.from_arrow(pa.table({"a": data})))

    with pytest.raises(
        (duckdb.InvalidInputException, duckdb.BinderException),
        match=r"(?i)not a map|map_keys\(",
    ):
        frame.select(nw.col("a").map.len())


@pytest.fixture
def spark_like_constructor(constructor: Constructor) -> Constructor:
    if not any(backend in str(constructor) for backend in ("sqlframe", "pyspark")):
        pytest.skip(reason="requires a Spark-like constructor")
    return constructor


def test_len_spark_like_non_map(spark_like_constructor: Constructor) -> None:
    frame = nw.from_native(spark_like_constructor({"a": [[1, 2]]}))
    errors: tuple[type[Exception], ...]
    if frame.implementation.is_pyspark() or frame.implementation.is_pyspark_connect():
        from pyspark.errors import AnalysisException

        errors = (AnalysisException,)
    else:
        from duckdb import BinderException, InvalidInputException

        errors = (BinderException, InvalidInputException)

    with pytest.raises(errors, match=r"(?i)map_keys|not a map"):
        frame.select(nw.col("a").map.len()).collect_schema()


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
        children=[maps.values],  # noqa: PD011 - Arrow map child array.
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


@pytest.fixture
def pandas_like_map_frame(
    request: pytest.FixtureRequest, constructor_pandas_like: ConstructorPandasLike
) -> pd.DataFrame:
    pytest.importorskip("pandas", minversion="2.1")
    import pandas as pd

    maps = [[("x", 1), ("x", 2)], [("x", None)], [], None]
    frame: pd.DataFrame = map_frame(request, constructor_pandas_like, maps)
    frame.index = pd.Index([9, 4, 9, 2], name="row")
    return frame


def test_len_pandas_like_expr(pandas_like_map_frame: pd.DataFrame) -> None:
    import pandas as pd
    import pyarrow as pa

    frame = nw.from_native(pandas_like_map_frame)
    result = frame.select(nw.col("a").map.len())
    native = result.to_native()

    assert_equal_data(result, expected)
    assert result.schema == {"a": nw.UInt32}
    assert native["a"].dtype == pd.ArrowDtype(pa.uint32())
    assert native["a"].name == "a"
    pd.testing.assert_index_equal(
        native.index, pandas_like_map_frame.index, check_names=True
    )


def test_len_pandas_non_pyarrow() -> None:
    pd = pytest.importorskip("pandas")
    series = nw.from_native(pd.Series([{"x": 1}], dtype=object), series_only=True)
    msg = re.escape("Series must be of PyArrow Map type to support map namespace.")

    with pytest.raises(TypeError, match=msg):
        series.map.len()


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


@pytest.mark.skipif(
    POLARS_VERSION >= PkgVersion("2"), reason="native Map dtype requires Polars 2.0"
)
def test_len_polars_unsupported() -> None:  # pragma: no cover - Polars 2 in coverage CI.
    pl = pytest.importorskip("polars")
    frame = nw.from_native(pl.DataFrame({"a": [1]}))
    msg = "`Map` dtype is only supported for 'polars>=2.0'"

    with pytest.raises(NotImplementedError, match=re.escape(msg)):
        frame.select(nw.col("a").map.len())
