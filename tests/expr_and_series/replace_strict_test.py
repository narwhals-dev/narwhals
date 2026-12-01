from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import InvalidOperationError
from tests.utils import (
    POLARS_VERSION,
    PYARROW_VERSION,
    PYSPARK_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    xfail_if_pyspark_connect,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from narwhals.dtypes import DType

polars_lt_v1 = POLARS_VERSION < PkgVersion("1")
skip_reason = "replace_strict only available after 1.0"
pl_skip_reason = "replace_strict only available after 1.0"


def xfail_if_no_default(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    lazy_non_polars_constructors = ("dask", "duckdb", "ibis", "pyspark", "sqlframe")
    if any(x in str(constructor) for x in lazy_non_polars_constructors):
        reason = "non-polars lazy backends require default parameter to be provided"
        request.applymarker(pytest.mark.xfail(reason=reason))


@pytest.mark.parametrize(
    ("old", "new", "return_dtype"),
    [
        (["one", "two", "three"], [1, 2, 3], nw.Int8()),
        (["one", "two", "three"], [1, 2, 3], None),
        ({"one": 1, "two": 2, "three": 3}, None, nw.Float32()),
    ],
)
def test_replace_strict_expr_basic(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    old: Sequence[Any] | Mapping[Any, Any],
    new: Sequence[Any] | None,
    return_dtype: DType | None,
) -> None:
    xfail_if_no_default(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": ["one", "two", "three"]}))
    result = df.select(nw.col("a").replace_strict(old, new, return_dtype=return_dtype))
    assert_equal_data(result, {"a": [1, 2, 3]})
    if return_dtype is not None:
        assert result.collect_schema() == {"a": return_dtype}


@pytest.mark.parametrize(
    ("old", "new", "return_dtype"),
    [
        ([1, 2, 3], ["one", "two", "three"], nw.String()),
        ([1, 2, 3], ["one", "two", "three"], None),
        ({1: "one", 2: "two", 3: "three"}, None, nw.String()),
    ],
)
def test_replace_strict_series_basic(
    constructor_eager: ConstructorEager,
    old: Sequence[Any] | Mapping[Any, Any],
    new: Sequence[Any] | None,
    return_dtype: DType | None,
) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor_eager({"a": [1, 2, 3]}))
    result = df["a"].replace_strict(old, new, return_dtype=return_dtype)
    assert_equal_data({"a": result}, {"a": ["one", "two", "three"]})
    result = df["a"].replace_strict(old, new, return_dtype=return_dtype)
    assert_equal_data({"a": result}, {"a": ["one", "two", "three"]})


def test_replace_strict_non_full(constructor: Constructor) -> None:
    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2, 3]}))
    expr = nw.col("a").replace_strict([1, 3], [3, 4], return_dtype=nw.Int64)
    if isinstance(df, nw.LazyFrame):
        # NOTE: non-lazy polars backends raise ValueError since `default=no_default`
        with pytest.raises((ValueError, InvalidOperationError)):
            df.select(expr).collect()
    else:
        with pytest.raises((ValueError, InvalidOperationError)):
            df.select(expr)


def test_replace_strict_invalid_expr(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor_eager({"a": [1, 2, 3]}))
    msg = "`new` argument is required if `old` argument is not a Mapping type"
    with pytest.raises(TypeError, match=msg):
        df.select(nw.col("a").replace_strict(old=[1, 2, 3]))


def test_replace_strict_invalid_series(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor_eager({"a": [1, 2, 3]}))

    msg = "`new` argument is required if `old` argument is not a Mapping type"
    with pytest.raises(TypeError, match=msg):
        df["a"].replace_strict([1, 2, 3])


def test_replace_strict_pandas_unnamed_series() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    ser = nw.from_native(pd.Series([1, 2, 3]), series_only=True)
    result = ser.replace_strict([1, 2, 3], ["one", "two", "three"])
    assert result.name is None


@pytest.mark.parametrize("return_dtype", [nw.String(), None])
def test_replace_strict_expr_with_default(
    constructor: Constructor, request: pytest.FixtureRequest, return_dtype: DType | None
) -> None:
    spark_connect_reason = (
        "`mapping_expr[expr]` raises: pyspark.errors.exceptions.base.PySparkTypeError: "
        "[UNSUPPORTED_DATA_TYPE] Unsupported DataType `Column`."
    )
    xfail_if_pyspark_connect(constructor, request, reason=spark_connect_reason)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2, 3, 4]}))
    result = df.select(
        nw.col("a").replace_strict(
            [1, 2], ["one", "two"], default="other", return_dtype=return_dtype
        )
    )
    assert_equal_data(result, {"a": ["one", "two", "other", "other"]})


@pytest.mark.parametrize("return_dtype", [nw.String(), None])
def test_replace_strict_series_with_default(
    constructor_eager: ConstructorEager, return_dtype: DType | None
) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor_eager({"a": [1, 2, 3, 4]}))
    result = df.select(
        df["a"].replace_strict(
            [1, 2], ["one", "two"], default="other", return_dtype=return_dtype
        )
    )
    assert_equal_data(result, {"a": ["one", "two", "other", "other"]})


def test_replace_strict_with_default_and_nulls(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2, None, 4]}))
    result = df.select(
        nw.col("a").replace_strict([1, 2], [10, 20], default=99, return_dtype=nw.Int64)
    )
    assert_equal_data(result, {"a": [10, 20, 99, 99]})


def test_replace_strict_with_default_mapping(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2, 3, 4]}))
    result = df.select(
        nw.col("a").replace_strict(
            {1: "one", 2: "two", 3: None}, default="other", return_dtype=nw.String()
        )
    )
    assert_equal_data(result, {"a": ["one", "two", None, "other"]})


def test_replace_strict_with_expressified_default(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    data = {"a": [1, 2, 3, 4], "b": ["beluga", "narwhal", "orca", "vaquita"]}
    df = nw.from_native(constructor(data))
    result = df.select(
        nw.col("a").replace_strict(
            {1: "one", 2: "two"}, default=nw.col("b"), return_dtype=nw.String
        )
    )

    assert_equal_data(result, {"a": ["one", "two", "orca", "vaquita"]})


def test_replace_strict_with_series_default(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    data = {"a": [1, 2, 3, 4], "b": ["beluga", "narwhal", "orca", "vaquita"]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    series, default = df["a"], df["b"]
    result = series.replace_strict(
        {1: "one", 2: "two"}, default=default, return_dtype=nw.String
    )

    assert_equal_data({"a": result}, {"a": ["one", "two", "orca", "vaquita"]})


def test_mapping_key_not_in_expr(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    data = {"a": [1, 2]}
    df = nw.from_native(constructor(data))

    result = df.select(
        nw.col("a").replace_strict({1: "one", 2: "two", 3: "three"}, default="hundred")
    )
    assert_equal_data(result, {"a": ["one", "two"]})


def test_mapping_key_not_in_series(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    data = {"a": [1, 2]}
    df = nw.from_native(constructor_eager(data))

    result = df["a"].replace_strict({1: "one", 2: "two", 3: "three"})
    assert_equal_data({"a": result}, {"a": ["one", "two"]})


@pytest.mark.parametrize(
    "default",
    [
        -1,
        # Old NumPy/pandas warn inside pandas' constructor when comparing mixed
        # objects, then cast the string correctly.
        pytest.param(
            "-1",
            marks=[
                pytest.mark.filterwarnings(
                    "ignore:elementwise comparison failed:FutureWarning"
                ),
                pytest.mark.filterwarnings(
                    "ignore:Values are too large to be losslessly cast:FutureWarning"
                ),
            ],
        ),
        nw.col("b"),
    ],
)
def test_replace_strict_with_default_keeps_return_dtype(
    constructor: Constructor, request: pytest.FixtureRequest, default: Any
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4219
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2, 3], "b": [5, 6, -1]}))
    result = df.select(
        nw.col("a").replace_strict({1: 0, 2: 1}, default=default, return_dtype=nw.Int8)
    )
    assert result.collect_schema() == {"a": nw.Int8()}
    assert_equal_data(result, {"a": [0, 1, -1]})


@pytest.mark.parametrize(
    ("mapping", "default", "expected"),
    [
        ({1: 10, 2: 20}, "other", ["10", "20", "other"]),
        ({1: 10, 2: 20}, nw.col("b"), ["10", "20", "z"]),
        ({1: "p", 2: "q"}, 0, ["p", "q", "0"]),
    ],
)
def test_replace_strict_return_dtype_with_default_of_other_type(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    mapping: dict[int, Any],
    default: Any,
    expected: list[str],
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4224
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2, 3], "b": ["x", "y", "z"]}))
    result = df.select(
        nw.col("a").replace_strict(mapping, default=default, return_dtype=nw.String)
    )
    assert result.collect_schema() == {"a": nw.String()}
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("data", "mapping", "expected"),
    [
        ([1], {1: 10, 2: 1000}, [10]),
        ([2, 3], {1: 1000, 2: 10}, [10, -1]),
        ([3], {1: 1000, 2: 2000}, [-1]),
    ],
)
def test_replace_strict_unused_value_out_of_return_dtype_range(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    data: list[int],
    mapping: dict[int, int],
    expected: list[int],
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4225
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": data}))
    result = df.select(
        nw.col("a").replace_strict(mapping, default=-1, return_dtype=nw.Int8)
    )
    assert result.collect_schema() == {"a": nw.Int8()}
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("a", "default", "expected"),
    [([1, 3], nw.col("b"), [0, -1]), ([1, 1], 1000, [0, 0]), ([1, 1], "unused", [0, 0])],
)
def test_replace_strict_unused_default_out_of_return_dtype_range(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    a: list[int],
    default: Any,
    expected: list[int],
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": a, "b": [1000, -1]}))
    result = df.select(
        nw.col("a").replace_strict({1: 0}, default=default, return_dtype=nw.Int8)
    )
    assert result.collect_schema() == {"a": nw.Int8()}
    assert_equal_data(result, {"a": expected})


def test_replace_strict_large_default_stays_exact(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    # No value matches, and float64 can't hold `2**53 + 1` exactly.
    df = nw.from_native(constructor({"a": [2]}))
    result = df.select(
        nw.col("a").replace_strict({1: 0}, default=2**53 + 1, return_dtype=nw.Int64)
    )
    assert result.collect_schema() == {"a": nw.Int64()}
    assert_equal_data(result, {"a": [2**53 + 1]})


@pytest.mark.parametrize(
    ("mapping", "default"), [({1: 1000}, -1), ({1: 0}, 1000), ({1: 0}, nw.col("b"))]
)
def test_replace_strict_used_value_out_of_return_dtype_range(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    mapping: dict[int, int],
    default: Any,
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor):
        if polars_lt_v1:
            pytest.skip(reason=pl_skip_reason)
        # With a `default`, Polars turns values that don't fit into nulls:
        # https://github.com/pola-rs/polars/issues/21395
        request.applymarker(pytest.mark.xfail(reason="Polars returns null"))
    if (
        "pyspark" in str(constructor)
        and "sqlframe" not in str(constructor)
        and PYSPARK_VERSION < PkgVersion("4")
    ):
        request.applymarker(pytest.mark.xfail(reason="Spark<4 (ANSI off) returns null"))

    # The null `b` that row 4 takes means the result can't be cast back to an int.
    df = nw.from_native(constructor({"a": [1, 3, 4], "b": [None, 1000, None]}))
    if type(df._compliant_frame).__module__.startswith("narwhals._dask") and isinstance(
        default, int
    ):
        # NumPy `astype` wraps the values around instead of raising (with the null
        # `b`, it raises on casting the NaN instead).
        request.applymarker(
            pytest.mark.xfail(
                reason="Fixed in the narwhals-dask plugin only, the built-in backend is frozen"
            )
        )
    expr = nw.col("a").replace_strict(mapping, default=default, return_dtype=nw.Int8)
    with pytest.raises(Exception) as exc_info:  # noqa: PT011
        df.lazy().select(expr).collect()
    # PySpark Connect raises this for `replace_strict` itself, not for the overflow.
    assert not isinstance(exc_info.value, NotImplementedError)


@pytest.mark.parametrize(
    ("default", "expected"), [(None, [0, None, None]), (nw.col("b"), [0, None, 9])]
)
def test_replace_strict_null_default_int_return_dtype(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    default: Any,
    expected: list[int | None],
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4226
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, None, 3], "b": [7, None, 9]}))
    if type(df._compliant_frame).__module__.startswith("narwhals._dask"):
        request.applymarker(
            pytest.mark.xfail(
                reason="Fixed in the narwhals-dask plugin only, the built-in backend is frozen"
            )
        )
    result = df.select(
        nw.col("a").replace_strict({1: 0}, default=default, return_dtype=nw.Int8)
    )
    assert result.collect_schema() == {"a": nw.Int8()}
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("data", "mapping", "default", "expected"),
    [([2], {1: "a"}, "a", ["a"]), ([1, 3], {1: "a", 2: "b"}, "b", ["a", "b"])],
)
@pytest.mark.parametrize("enum", [False, True])
def test_replace_strict_categorical_return_dtype(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    data: list[int],
    mapping: dict[int, str],
    default: str,
    expected: list[str],
    *,
    enum: bool,
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)
    unsupported = ("pyarrow_table" if enum else "duckdb", "ibis", "pyspark", "sqlframe")
    if any(x in str(constructor) for x in unsupported):
        request.applymarker(pytest.mark.xfail(reason="Categorical/Enum not supported"))
    if "pyarrow_table" in str(constructor) and PYARROW_VERSION < PkgVersion("15"):
        request.applymarker(
            pytest.mark.xfail(reason="pyarrow<15 cannot cast `string` to `dictionary`")
        )

    return_dtype = nw.Enum(["a", "b"]) if enum else nw.Categorical()
    df = nw.from_native(constructor({"a": data}))
    result = df.select(
        nw.col("a").replace_strict(mapping, default=default, return_dtype=return_dtype)
    )
    assert result.collect_schema() == {"a": return_dtype}
    assert_equal_data(result, {"a": expected})


def test_replace_strict_dask_nullable_value_out_of_return_dtype_range(
    request: pytest.FixtureRequest,
) -> None:
    # The `dask` constructor is NumPy-backed, while casts between nullable ints
    # are the ones that wrap values around instead of raising.
    pytest.importorskip("dask")
    pd = pytest.importorskip("pandas")
    import dask.dataframe as dd

    frame = pd.DataFrame({"a": [1, 3]}).convert_dtypes()
    df = nw.from_native(dd.from_pandas(frame, npartitions=1))
    is_builtin = type(df._compliant_frame).__module__.startswith("narwhals._dask")
    request.applymarker(
        pytest.mark.xfail(
            is_builtin,
            reason="Fixed in the narwhals-dask plugin only, the built-in backend is frozen",
        )
    )
    expr = nw.col("a").replace_strict({1: 1000}, default=-1, return_dtype=nw.Int8)
    with pytest.raises(InvalidOperationError):
        df.select(expr).collect()
