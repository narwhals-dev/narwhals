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


STRINGS = ["x", "y", None]
INTEGERS = [1, 2, None]
DATETIMES = [datetime(2020, 1, 1), datetime(2021, 1, 1), None]


def expected_for_null_row(
    constructor: Constructor | ConstructorEager, column: list[Any]
) -> bool | None:
    """Return the `is_in` result for a null row, `False` if the result can't hold nulls."""
    is_non_nullable = any(constructor is c for c in NON_NULLABLE_CONSTRUCTORS)
    # `pandas[nullable]` still uses NumPy-backed datetimes.
    is_numpy_datetime = constructor is pandas_nullable_constructor and isinstance(
        column[0], datetime
    )
    return False if is_non_nullable or is_numpy_datetime else None


@pytest.mark.parametrize("column", [STRINGS, INTEGERS, DATETIMES])
def test_expr_is_in_ignores_nulls_in_other(
    constructor: Constructor, column: list[Any], request: pytest.FixtureRequest
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3851
    # https://github.com/narwhals-dev/narwhals/issues/4397
    if (
        "dask" in str(constructor)
        and find_spec("narwhals_dask") is None
        and column is not INTEGERS
    ):
        request.applymarker(
            pytest.mark.xfail(
                reason="Built-in Dask matches null rows with nulls in `other`",
                raises=AssertionError,
                strict=True,
            )
        )
    df = nw.from_native(constructor({"a": column}))
    result = df.select(
        empty=nw.col("a").is_in([]),
        only_null=nw.col("a").is_in([None]),
        mixed=nw.col("a").is_in([column[0], None]),
    )
    null_row = expected_for_null_row(constructor, column)
    expected = {
        "empty": [False, False, null_row],
        "only_null": [False, False, null_row],
        "mixed": [True, False, null_row],
    }
    assert_equal_data(result, expected)


@pytest.mark.parametrize("column", [STRINGS, DATETIMES])
def test_ser_is_in_ignores_nulls_from_series(
    constructor_eager: ConstructorEager, column: list[Any]
) -> None:
    ser = nw.from_native(constructor_eager({"a": column}), eager_only=True)["a"]
    other = ser[1:]
    # `to_list` returns `NaN`, `NaT` or `pd.NA` for the null, depending on the pandas dtype.
    result = {"series": ser.is_in(other), "list": ser.is_in(other.to_list())}
    expected = [False, True, expected_for_null_row(constructor_eager, column)]
    assert_equal_data(result, {"series": expected, "list": expected})


def test_ser_is_in_all_null_column(constructor_eager: ConstructorEager) -> None:
    ser = nw.from_native(constructor_eager({"a": [None, None]}), eager_only=True)["a"]
    # pandas only has a dtype for all-null columns with PyArrow, and infers it from 2.2.
    is_object = str(getattr(ser.to_native(), "dtype", None)) == "object"
    null_row = False if is_object else None
    assert_equal_data({"a": ser.is_in(["x"])}, {"a": [null_row, null_row]})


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


def test_expr_is_in_does_not_compute_dask_collection() -> None:
    pytest.importorskip("dask")
    import dask.dataframe as dd
    from dask.callbacks import Callback

    df = nw.from_native(dd.from_dict({"a": ["x", "y", "z"]}, npartitions=2))
    other = dd.from_dict({"b": ["x"]}, npartitions=1)["b"]
    computed_graphs: list[Any] = []
    with Callback(start=computed_graphs.append):
        result = df.select(nw.col("a").is_in(other))
    assert not computed_graphs
    assert_equal_data(result, {"a": [True, False, False]})


def test_expr_is_in_dask_pyarrow_float() -> None:
    pytest.importorskip("narwhals_dask")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import dask.dataframe as dd

    df_pd = pd.DataFrame({"a": pd.Series([1.0, 2.0, None], dtype="float64[pyarrow]")})
    df = nw.from_native(dd.from_pandas(df_pd, npartitions=1))
    result = df.select(nw.col("a").is_in([1.0, None]))
    assert_equal_data(result, {"a": [True, False, False]})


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


def test_ser_is_in_numpy_array(constructor_eager: ConstructorEager) -> None:
    np = pytest.importorskip("numpy")
    ser = nw.from_native(constructor_eager(data), eager_only=True)["a"]
    result = {"a": ser.is_in(np.array([4, 5]))}
    assert_equal_data(result, {"a": [False, True, False, True]})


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
