from __future__ import annotations

import re
from datetime import datetime
from importlib.util import find_spec
from typing import Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.conftest import (
    dask_lazy_p1_constructor,
    dask_lazy_p2_constructor,
    modin_constructor,
    pandas_constructor,
    pandas_nullable_constructor,
)
from tests.utils import (
    POLARS_VERSION,
    PYARROW_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
)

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


@pytest.mark.parametrize(
    "values",
    [["x", "y", None], [1, 2, None], [datetime(2020, 1, 1), datetime(2021, 1, 1), None]],
)
def test_expr_is_in_ignores_nulls_in_other(
    constructor: Constructor, values: list[Any], request: pytest.FixtureRequest
) -> None:
    df = nw.from_native(constructor({"a": values}))
    if type(df._compliant_frame).__module__.startswith("narwhals._dask") and isinstance(
        values[0], (str, datetime)
    ):
        request.applymarker(
            pytest.mark.xfail(
                reason="Fixed in the narwhals-dask plugin only, the built-in backend is frozen",
                raises=AssertionError,
            )
        )
    result = df.select(
        empty=nw.col("a").is_in([]),
        only_null=nw.col("a").is_in([None]),
        mixed=nw.col("a").is_in([values[0], None]),
    )
    # `pandas[nullable]` has no nullable datetimes.
    is_nullable = not any(constructor is c for c in NON_NULLABLE_CONSTRUCTORS) and not (
        constructor is pandas_nullable_constructor and isinstance(values[0], datetime)
    )
    null_row = None if is_nullable else False
    expected = {
        "empty": [False, False, null_row],
        "only_null": [False, False, null_row],
        "mixed": [True, False, null_row],
    }
    assert_equal_data(result, expected)


@pytest.mark.parametrize("dtype", [nw.String, nw.Categorical])
def test_ser_is_in_all_null_series(
    constructor_eager: ConstructorEager, dtype: type[nw.String | nw.Categorical]
) -> None:
    if (
        "pyarrow_table" in str(constructor_eager)
        and dtype is nw.Categorical
        and PYARROW_VERSION < PkgVersion("15.0.0")
    ):
        pytest.skip(reason="Unsupported cast from string to dictionary")
    data = {"a": ["x", "y"], "b": [None, None]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    ser = df["a"].cast(dtype)
    result = {"empty": ser.is_in([]), "all_null": ser.is_in(df["b"])}
    assert_equal_data(result, {"empty": [False, False], "all_null": [False, False]})


def test_ser_is_in_pandas_nullable_string() -> None:
    pd = pytest.importorskip("pandas")

    ser = nw.from_native(pd.Series(["x", "y", None], dtype="string"), series_only=True)
    result = ser.is_in(["x"]).to_native()
    assert str(result.dtype) == "boolean"
    pd.testing.assert_series_equal(
        result, pd.Series([True, False, pd.NA], dtype="boolean")
    )


def test_expr_is_in_native_dask_collection() -> None:
    if find_spec("dask") is None or find_spec("narwhals_dask") is None:
        pytest.skip(reason="requires narwhals-dask")
    import dask.dataframe as dd
    from dask.callbacks import Callback

    df = dd.from_dict({"a": ["x", "y", "z", "x"]}, npartitions=2)
    frame = nw.from_native(df)
    if type(frame._compliant_frame).__module__.startswith("narwhals._dask"):
        pytest.skip(reason="requires narwhals-dask")
    calls: list[int] = []
    with Callback(start=lambda _dsk: calls.append(1)):
        other = dd.from_dict({"b": ["x"]}, npartitions=1)["b"]
        result = frame.select(nw.col("a").is_in(other))
        assert not calls
        with pytest.raises(NotImplementedError, match="isin"):
            frame.select(nw.col("a").is_in(df["a"]))
        null_frame = nw.from_native(dd.from_dict({"a": ["x", None, "y"]}, npartitions=1))
        null_other = dd.from_dict({"b": ["x", None]}, npartitions=1)["b"]
        null_result = null_frame.select(nw.col("a").is_in(null_other))
        assert not calls
        assert result.collect().to_native()["a"].tolist() == [True, False, False, True]
        assert null_result.collect().to_native()["a"].tolist() == [True, False, False]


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
