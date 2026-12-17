from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.expr_and_series.map.get_test import int_data, map_frame
from tests.utils import PANDAS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from tests.utils import Constructor, ConstructorEager

key_cases = pytest.mark.parametrize(
    ("data", "expected", "dtype"),
    [
        (
            [{"z": 1, "a": 2}, {"x": None}, {}, None],
            [["z", "a"], ["x"], [], None],
            nw.List(nw.String),
        ),
        (int_data, [[10, 20], [20], [], None], nw.List(nw.Int64)),
    ],
    ids=["string", "integer"],
)


@key_cases
def test_keys_expr(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    data: list[Any],
    expected: list[Any],
    dtype: nw.List,
) -> None:
    if not constructor.__name__.startswith(
        ("duckdb_", "ibis_", "modin_", "pandas_", "polars_", "pyarrow_table_")
    ):
        request.applymarker(pytest.mark.xfail(reason="map.keys() not yet implemented"))
    df = nw.from_native(map_frame(request, constructor, data))
    result = df.with_columns(a_keys=nw.col("a").map.keys())
    assert result.collect_schema()["a_keys"] == dtype
    assert_equal_data(result.select("a_keys"), {"a_keys": expected})


@key_cases
def test_keys_series(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    data: list[Any],
    expected: list[Any],
    dtype: nw.List,
) -> None:
    if not constructor_eager.__name__.startswith(
        ("modin_", "pandas_", "polars_", "pyarrow_table_")
    ):
        request.applymarker(pytest.mark.xfail(reason="map.keys() not yet implemented"))
    df = nw.from_native(map_frame(request, constructor_eager, data), eager_only=True)
    result = df["a"].map.keys()
    assert result.name == "a"
    assert result.dtype == dtype
    assert_equal_data({"a": result}, {"a": expected})


@pytest.mark.skipif(
    PANDAS_VERSION < PkgVersion("2.1"),
    reason="map namespace requires pandas 2.1 or newer",
)
def test_keys_pandas_dictionary() -> None:
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")
    key_type = pa.dictionary(pa.int8(), pa.string())
    maps = pa.array(
        [[("z", 1), ("a", None)], [], None], type=pa.map_(key_type, pa.int64())
    )
    index = pd.Index([7, 2, 9], name="row")
    native = pd.Series(maps, dtype=pd.ArrowDtype(maps.type), index=index, name="m")
    result = nw.from_native(native, series_only=True).map.keys()
    assert result.to_native().dtype == pd.ArrowDtype(pa.list_(key_type))
    pd.testing.assert_index_equal(result.to_native().index, index)
    assert result.name == "m"
    assert_equal_data({"m": result}, {"m": [["z", "a"], [], None]})
