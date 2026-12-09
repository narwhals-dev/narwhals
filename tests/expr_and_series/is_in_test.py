from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
import narwhals.stable.v1 as nw_v1
import narwhals.stable.v2 as nw_v2
from tests.conftest import (
    dask_lazy_p1_constructor,
    dask_lazy_p2_constructor,
    modin_constructor,
    pandas_constructor,
)
from tests.utils import POLARS_VERSION, Constructor, ConstructorEager, assert_equal_data

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator

data = {"a": [1, 4, 2, 5]}

NON_NULLABLE_CONSTRUCTORS = [
    pandas_constructor,
    dask_lazy_p1_constructor,
    dask_lazy_p2_constructor,
    modin_constructor,
]


def test_expr_is_in(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").is_in([4, 5]))
    expected = {"a": [False, True, False, True]}

    assert_equal_data(result, expected)


def test_expr_is_in_empty_list(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").is_in([]))
    expected = {"a": [False, False, False, False]}

    assert_equal_data(result, expected)


def test_ser_is_in(constructor_eager: ConstructorEager) -> None:
    ser = nw.from_native(constructor_eager(data), eager_only=True)["a"]
    result = {"a": ser.is_in([4, 5])}
    expected = {"a": [False, True, False, True]}

    assert_equal_data(result, expected)


def test_is_in_other(constructor: Constructor) -> None:
    df_raw = constructor(data)
    msg = re.escape(
        "Narwhals `is_in` doesn't accept expressions as an argument, as opposed to "
        "Polars. You should provide an iterable instead."
    )
    with pytest.raises(NotImplementedError, match=msg):
        nw.from_native(df_raw).with_columns(contains=nw.col("a").is_in("sets"))


def test_filter_is_in_with_series(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 4, 2, 5], "b": [1, 0, 2, 0]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.filter(nw.col("a").is_in(df["b"]))
    expected = {"a": [1, 2], "b": [1, 2]}
    assert_equal_data(result, expected)


def test_expr_is_in_with_null(constructor: Constructor) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3851
    data_with_null = {"a": [1, 2, None, 4]}
    df = nw.from_native(constructor(data_with_null))
    result = df.select(nw.col("a").is_in([1, 2]))

    expected: dict[str, list[Any]]
    if any(constructor is c for c in NON_NULLABLE_CONSTRUCTORS):
        # Null values are coerced to NaN for non-nullable datatypes, and
        # `is_in` treats them like a regular (non-matching) value.
        expected = {"a": [True, True, False, False]}
    else:
        expected = {"a": [True, True, None, False]}

    assert_equal_data(result, expected)


def test_filter_is_in_with_null(constructor: Constructor) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3851
    data_with_null = {"a": [1, 2, None, 4]}
    df = nw.from_native(constructor(data_with_null))
    result = df.filter(~nw.col("a").is_in([1, 2]))

    expected: dict[str, list[Any]]
    if any(constructor is c for c in NON_NULLABLE_CONSTRUCTORS):
        expected = {"a": [None, 4]}
    else:
        expected = {"a": [4]}

    assert_equal_data(result, expected)


def test_expr_is_in_with_null_in_other(constructor: Constructor) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3851
    # A `None` in `other` shouldn't match anything (not even a null `a`), and
    # shouldn't turn non-null, non-matching values into "unknown" either.
    data_with_null = {"a": [1, 2, None, 4]}
    df = nw.from_native(constructor(data_with_null))
    result = df.select(nw.col("a").is_in([1, None]))

    expected: dict[str, list[Any]]
    if any(constructor is c for c in NON_NULLABLE_CONSTRUCTORS):
        expected = {"a": [True, False, False, False]}
    else:
        expected = {"a": [True, False, None, False]}

    assert_equal_data(result, expected)


def test_expr_is_in_with_only_null_in_other(constructor: Constructor) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3851
    data_with_null = {"a": [1, 2, None, 4]}
    df = nw.from_native(constructor(data_with_null))
    result = df.select(nw.col("a").is_in([None]))

    expected: dict[str, list[Any]]
    if any(constructor is c for c in NON_NULLABLE_CONSTRUCTORS):
        expected = {"a": [False, False, False, False]}
    else:
        expected = {"a": [False, False, None, False]}

    assert_equal_data(result, expected)


def test_is_in_incompatible_dtype(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "polars" in str(constructor) and POLARS_VERSION >= PkgVersion("2"):
        reason = "Polars>=2.0 rejects operands which can't be coerced losslessly"
        request.applymarker(pytest.mark.xfail(reason=reason))

    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").is_in([1.0, 2.5]))
    expected = {"a": [True, False, False, False]}

    assert_equal_data(result, expected)


ITERATORS: list[Callable[[], Iterator[int]]] = [
    lambda: (x for x in (4, 5)),
    lambda: iter((4, 5)),
]
COLLECTIONS: list[Collection[int]] = [(4, 5), {4, 5}, frozenset({4, 5}), range(4, 6)]
ITERATOR_MSG = "`is_in` doesn't accept an iterator"


@pytest.mark.parametrize("make_other", ITERATORS, ids=["generator", "iter_tuple"])
def test_expr_is_in_iterator_raises(
    constructor: Constructor, make_other: Callable[[], Iterator[int]]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3195
    df = nw.from_native(constructor(data))
    other = make_other()
    with pytest.raises(TypeError, match=ITERATOR_MSG):
        df.select(nw.col("a").is_in(other))  # type: ignore[arg-type]
    assert list(other) == [4, 5]


@pytest.mark.parametrize("make_other", ITERATORS, ids=["generator", "iter_tuple"])
def test_ser_is_in_iterator_raises(
    constructor_eager: ConstructorEager, make_other: Callable[[], Iterator[int]]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3195
    ser = nw.from_native(constructor_eager(data), eager_only=True)["a"]
    other = make_other()
    with pytest.raises(TypeError, match=ITERATOR_MSG):
        ser.is_in(other)  # type: ignore[arg-type]
    assert list(other) == [4, 5]


@pytest.mark.parametrize("other", COLLECTIONS, ids=["tuple", "set", "frozenset", "range"])
def test_expr_is_in_collection(constructor: Constructor, other: Collection[int]) -> None:
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").is_in(other))
    expected = {"a": [False, True, False, True]}
    assert_equal_data(result, expected)


@pytest.mark.parametrize("other", COLLECTIONS, ids=["tuple", "set", "frozenset", "range"])
def test_ser_is_in_collection(
    constructor_eager: ConstructorEager, other: Collection[int]
) -> None:
    ser = nw.from_native(constructor_eager(data), eager_only=True)["a"]
    result = {"a": ser.is_in(other)}
    expected = {"a": [False, True, False, True]}
    assert_equal_data(result, expected)


def test_stable_v1_is_in_iterator_unchanged(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    # The stable namespaces keep accepting (and passing through) iterators.
    if "polars" in str(constructor_eager):
        reason = "Polars can't create a literal from an iterator"
        request.applymarker(pytest.mark.xfail(reason=reason, raises=TypeError))
    df = nw_v1.from_native(constructor_eager(data), eager_only=True)
    expected = {"a": [False, True, False, True]}
    assert_equal_data(df.select(nw_v1.col("a").is_in(iter((4, 5)))), expected)
    assert_equal_data({"a": df["a"].is_in(x for x in (4, 5))}, expected)


def test_stable_v2_is_in_iterator_unchanged(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    # The stable namespaces keep accepting (and passing through) iterators.
    if "polars" in str(constructor_eager):
        reason = "Polars can't create a literal from an iterator"
        request.applymarker(pytest.mark.xfail(reason=reason, raises=TypeError))
    df = nw_v2.from_native(constructor_eager(data), eager_only=True)
    expected = {"a": [False, True, False, True]}
    assert_equal_data(df.select(nw_v2.col("a").is_in(iter((4, 5)))), expected)
    assert_equal_data({"a": df["a"].is_in(x for x in (4, 5))}, expected)
