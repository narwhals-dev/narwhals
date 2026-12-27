from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import PANDAS_VERSION, POLARS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from typing import Any

    from tests.utils import Constructor, ConstructorEager


data = {"a": [[3, 2, 2, 4, -10, None, None], [-1], None, [None, None, None], []]}
expected_desc_nulls_last = [
    [4, 3, 2, 2, -10, None, None],
    [-1],
    None,
    [None, None, None],
    [],
]
expected_desc_nulls_first = [
    [None, None, 4, 3, 2, 2, -10],
    [-1],
    None,
    [None, None, None],
    [],
]
expected_asc_nulls_last = [
    [-10, 2, 2, 3, 4, None, None],
    [-1],
    None,
    [None, None, None],
    [],
]
expected_asc_nulls_first = [
    [None, None, -10, 2, 2, 3, 4],
    [-1],
    None,
    [None, None, None],
    [],
]


@pytest.mark.parametrize(
    ("descending", "nulls_last", "expected"),
    [
        (True, True, expected_desc_nulls_last),
        (True, False, expected_desc_nulls_first),
        (False, True, expected_asc_nulls_last),
        (False, False, expected_asc_nulls_first),
    ],
)
def test_sort_expr_args(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    descending: bool,  # noqa: FBT001
    nulls_last: bool,  # noqa: FBT001
    expected: list[Any],
) -> None:
    if "cudf" in str(constructor):
        request.applymarker(pytest.mark.xfail)
    if "ibis" in str(constructor) and descending:
        # https://github.com/ibis-project/ibis/issues/11735
        request.applymarker(pytest.mark.xfail)
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("0.20.5"):
        pytest.skip()
    if any(backend in str(constructor) for backend in ("pandas", "dask")):
        if PANDAS_VERSION < PkgVersion("2.2"):
            pytest.skip()
        pytest.importorskip("pyarrow")
    result = nw.from_native(constructor(data)).select(
        nw.col("a")
        .cast(nw.List(nw.Int32()))
        .list.sort(descending=descending, nulls_last=nulls_last)
    )
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("descending", "nulls_last", "expected"),
    [
        (True, True, expected_desc_nulls_last),
        (True, False, expected_desc_nulls_first),
        (False, True, expected_asc_nulls_last),
        (False, False, expected_asc_nulls_first),
    ],
)
def test_sort_series_args(
    request: pytest.FixtureRequest,
    constructor_eager: ConstructorEager,
    descending: bool,  # noqa: FBT001
    nulls_last: bool,  # noqa: FBT001
    expected: list[Any],
) -> None:
    if any(backend in str(constructor_eager) for backend in ("dask", "cudf")):
        request.applymarker(pytest.mark.xfail)
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("0.20.5"):
        pytest.skip()
    if "pandas" in str(constructor_eager):
        if PANDAS_VERSION < PkgVersion("2.2"):
            pytest.skip()
        pytest.importorskip("pyarrow")
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = (
        df["a"]
        .cast(nw.List(nw.Int32()))
        .list.sort(descending=descending, nulls_last=nulls_last)
    )
    assert_equal_data({"a": result}, {"a": expected})


@pytest.mark.parametrize("offset_bits", [32, 64])
def test_sort_preserves_arrow_list_type(offset_bits: int) -> None:
    pa = pytest.importorskip("pyarrow")
    field = pa.field("value", pa.int64(), metadata={b"unit": b"test"})
    list_type = pa.large_list(field) if offset_bits == 64 else pa.list_(field)
    source = pa.chunked_array([[[2, None, 1], []], [None, [5, 3, 4]]], type=list_type)
    df = nw.from_native(pa.table({"a": source}), eager_only=True)

    expr = nw.col("a").list.sort(descending=True, nulls_last=True)
    expr_result = df.select(expr).to_native()["a"]
    series_result = df["a"].list.sort(descending=True, nulls_last=True).to_native()

    expected = [[2, 1, None], [], None, [5, 4, 3]]
    for result in (expr_result, series_result):
        assert result.to_pylist() == expected
        assert result.type.equals(list_type, check_metadata=True)


@pytest.mark.parametrize("offset_bits", [32, 64])
def test_sort_arrow_null_list_with_hidden_values(offset_bits: int) -> None:
    pa = pytest.importorskip("pyarrow")
    list_array_cls, offset_type = (
        (pa.LargeListArray, pa.int64())
        if offset_bits == 64
        else (pa.ListArray, pa.int32())
    )
    # The null list still has one child value in Arrow's values buffer.
    source = list_array_cls.from_arrays(
        pa.array([0, 2, 3, 3, 5], type=offset_type),
        pa.array([2, 1, 99, 5, 3]),
        mask=pa.array([False, True, False, False]),
    )
    chunked = pa.chunked_array([source.slice(0, 2), source.slice(2)])
    df = nw.from_native(pa.table({"a": chunked}), eager_only=True)

    expected = {"a": [[1, 2], None, [], [3, 5]]}
    assert_equal_data(df.select(nw.col("a").list.sort()), expected)
    assert_equal_data({"a": df["a"].list.sort()}, expected)
