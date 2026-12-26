from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import IBIS_VERSION, assert_equal_data

if TYPE_CHECKING:
    import ibis
    import polars as pl

    from tests.utils import Constructor
else:
    ibis = pytest.importorskip("ibis")
    pl = pytest.importorskip("polars")


@pytest.fixture
def ibis_constructor() -> Constructor:
    def func(data: dict[str, Any]) -> ibis.Table:
        df = pl.DataFrame(data)
        return ibis.memtable(df)

    return func


def test_from_native(ibis_constructor: Constructor) -> None:
    df = nw.from_native(ibis_constructor({"a": [1, 2, 3], "b": [4, 5, 6]}))
    assert df.columns == ["a", "b"]


@pytest.mark.skipif(
    IBIS_VERSION < PkgVersion("9.0"),
    reason="Ibis<9.0 only coalesces direct same-name inner join keys",
)
def test_inner_join_transitive_key_equality(ibis_constructor: Constructor) -> None:
    left = nw.from_native(
        ibis_constructor({"a": [1, 2], "c": [1, 3], "a_right": [10, 20]})
    ).lazy()
    right = nw.from_native(ibis_constructor({"b": [1, 2], "a": [1, 3]})).lazy()
    result = left.join(right, left_on=["a", "c", "c"], right_on=["b", "b", "a"])
    assert_equal_data(result, {"a": [1], "c": [1], "a_right": [10], "b": [1]})

    t2 = nw.from_native(ibis_constructor({"b": [1, 2]})).lazy()
    t3 = nw.from_native(ibis_constructor({"a": [1, 2], "d": [100, 200]})).lazy()
    chained = left.join(t2, left_on="a", right_on="b").join(t3, left_on="b", right_on="a")
    assert_equal_data(
        chained.sort("a"),
        {"a": [1, 2], "c": [1, 3], "a_right": [10, 20], "b": [1, 2], "d": [100, 200]},
    )


@pytest.mark.parametrize(
    ("left_data", "right_data", "kwargs"),
    [
        (
            {"a": [1], "c": [1], "a_right": [2]},
            {"b": [1], "a": [1]},
            {"left_on": ["a", "c"], "right_on": ["b", "a"]},
        ),
        (
            {"a": [1], "c": [1], "a_right": [2], "x": [3], "x_right": [4]},
            {"b": [1], "a": [1], "x": [5]},
            {"left_on": ["a", "c", "c"], "right_on": ["b", "b", "a"]},
        ),
        ({"a": [1], "x": [2]}, {"a": [1], "x": [3]}, {"on": "a", "suffix": ""}),
    ],
)
def test_inner_join_duplicate_column_names(
    ibis_constructor: Constructor,
    left_data: dict[str, list[int]],
    right_data: dict[str, list[int]],
    kwargs: dict[str, Any],
) -> None:
    left = nw.from_native(ibis_constructor(left_data)).lazy()
    right = nw.from_native(ibis_constructor(right_data)).lazy()
    with pytest.raises(nw.exceptions.DuplicateError):
        left.join(right, **kwargs)
