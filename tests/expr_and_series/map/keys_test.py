from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw
from tests.expr_and_series.map.get_test import int_data, map_frame
from tests.utils import assert_equal_data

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
    if not constructor.__name__.startswith(("polars_", "pyarrow_table_")):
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
    if not constructor_eager.__name__.startswith(("polars_", "pyarrow_table_")):
        request.applymarker(pytest.mark.xfail(reason="map.keys() not yet implemented"))
    df = nw.from_native(map_frame(request, constructor_eager, data), eager_only=True)
    result = df["a"].map.keys()
    assert result.name == "a"
    assert result.dtype == dtype
    assert_equal_data({"a": result}, {"a": expected})
