from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import InvalidOperationError, UnsupportedDTypeError
from tests.utils import (
    PANDAS_VERSION,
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
    from narwhals.typing import NonNestedDType

polars_lt_v1 = POLARS_VERSION < PkgVersion("1")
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


def _is_builtin_dask(df: nw.DataFrame[Any] | nw.LazyFrame[Any]) -> bool:
    return type(df._compliant_frame).__module__.startswith("narwhals._dask")


BUILTIN_DASK_FROZEN = (
    "Fixed in the narwhals-dask plugin only, the built-in backend is frozen"
)


@pytest.mark.parametrize(
    ("data", "mapping", "default", "return_dtype", "expected"),
    [
        # https://github.com/narwhals-dev/narwhals/issues/4219
        ({"a": [1, 2, 3]}, {1: 0, 2: 1}, -1, nw.Int8, [0, 1, -1]),
        ({"a": [1, 2, 3]}, {1: 0, 2: 1}, "-1", nw.Int8, [0, 1, -1]),
        (
            {"a": [1, 2, 3], "b": [5, 6, -1]},
            {1: 0, 2: 1},
            nw.col("b"),
            nw.Int8,
            [0, 1, -1],
        ),
        # https://github.com/narwhals-dev/narwhals/issues/4224
        ({"a": [1, 2, 3]}, {1: 10, 2: 20}, "other", nw.String, ["10", "20", "other"]),
        (
            {"a": [1, 2, 3], "b": ["x", "y", "z"]},
            {1: 10, 2: 20},
            nw.col("b"),
            nw.String,
            ["10", "20", "z"],
        ),
        ({"a": [1, 2, 3]}, {1: "p", 2: "q"}, 0, nw.String, ["p", "q", "0"]),
        # https://github.com/narwhals-dev/narwhals/issues/4225
        ({"a": [1]}, {1: 10, 2: 1000}, -1, nw.Int8, [10]),
        ({"a": [2, 3]}, {1: 1000, 2: 10}, -1, nw.Int8, [10, -1]),
        ({"a": [3]}, {1: 1000, 2: 2000}, -1, nw.Int8, [-1]),
        ({"a": [1, 3], "b": [1000, -1]}, {1: 0}, nw.col("b"), nw.Int8, [0, -1]),
        ({"a": [1, 1]}, {1: 0}, 1000, nw.Int8, [0, 0]),
        ({"a": [1, 1]}, {1: 0}, "unused", nw.Int8, [0, 0]),
        # float64 can't hold `2**53 + 1` exactly.
        ({"a": [2]}, {1: 0}, 2**53 + 1, nw.Int64, [2**53 + 1]),
        ({"a": [1, 2]}, {1: True}, False, nw.Boolean, [True, False]),
        (
            {"a": [1, 2], "b": [True, False]},
            {1: True},
            nw.col("b"),
            nw.Boolean,
            [True, False],
        ),
        ({"a": [1, 2]}, {1: True}, 0, nw.Boolean, [True, False]),
        ({"a": [1, 2]}, {1: 10}, None, nw.String, ["10", None]),
        ({"a": [1, 2]}, {1: 10}, 2.5, nw.String, ["10", "2.5"]),
        ({"a": [1, 2]}, {1: 10, 2: None}, "x", nw.String, ["10", None]),
    ],
)
def test_replace_strict_return_dtype(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    data: dict[str, list[Any]],
    mapping: dict[int, Any],
    default: Any,
    return_dtype: type[NonNestedDType],
    expected: list[Any],
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    if (
        isinstance(default, str)
        and default.lstrip("-").isdigit()
        and PANDAS_VERSION < PkgVersion("1.4")
        and constructor.__name__ in {"pandas_constructor", "pandas_nullable_constructor"}
    ):
        reason = "pandas<1.4 nullable ints can't parse strings"
        request.applymarker(pytest.mark.xfail(reason=reason))

    df = nw.from_native(constructor(data))
    result = df.select(
        nw.col("a").replace_strict(mapping, default=default, return_dtype=return_dtype)
    )
    assert result.collect_schema() == {"a": return_dtype()}
    assert_equal_data(result, {"a": expected})
    if constructor.__name__ == "pandas_constructor" and return_dtype is not nw.String:
        # Without nulls, NumPy dtypes stay NumPy.
        native_dtype = result.lazy().collect()["a"].to_native().dtype
        assert type(native_dtype).__module__.startswith("numpy")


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
        request.applymarker(pytest.mark.xfail(reason="Spark<4 (ANSI off) wraps around"))

    # Row 4 takes the null `b`: values that don't fit must raise next to nulls too.
    df = nw.from_native(constructor({"a": [1, 3, 4], "b": [None, 1000, None]}))
    if _is_builtin_dask(df) and isinstance(default, int):
        # NumPy `astype` wraps the values around instead of raising (with the null
        # `b`, it raises on casting the NaN instead).
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    expr = nw.col("a").replace_strict(mapping, default=default, return_dtype=nw.Int8)
    with pytest.raises(Exception) as exc_info:  # noqa: PT011
        df.lazy().select(expr).collect()
    # PySpark Connect raises this for `replace_strict` itself, not for the overflow,
    # and old pandas only warns (the test config turns warnings into errors).
    assert not isinstance(exc_info.value, (NotImplementedError, Warning))


@pytest.mark.parametrize(
    ("mapping", "default", "return_dtype", "expected"),
    [
        ({1: 0}, None, nw.Int8, [0, None, None]),
        ({1: 0}, nw.col("b"), nw.Int8, [0, None, 9]),
        ({1: 5}, nw.col("c"), nw.Int8, [5, None, 0]),
        ({1: True}, None, nw.Boolean, [True, None, None]),
        ({1: True}, nw.col("b"), nw.Boolean, [True, None, True]),
        ({1: True}, nw.col("c"), nw.Boolean, [True, None, False]),
    ],
)
def test_replace_strict_null_default_int_or_bool_return_dtype(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    mapping: dict[int, Any],
    default: Any,
    return_dtype: type[NonNestedDType],
    expected: list[Any],
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4226
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    data = {"a": [1, None, 3], "b": [7, None, 9], "c": [True, None, False]}
    df = nw.from_native(constructor(data))
    if _is_builtin_dask(df):
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    elif "dask" in str(constructor) and repr(default) == repr(nw.col("c")):
        reason = "Dask stores the object column `c` as strings, which can't be cast"
        request.applymarker(pytest.mark.xfail(reason=reason))
    result = df.select(
        nw.col("a").replace_strict(mapping, default=default, return_dtype=return_dtype)
    )
    assert result.collect_schema() == {"a": return_dtype()}
    assert_equal_data(result, {"a": expected})
    if constructor.__name__ == "pandas_constructor":
        # NumPy ints and bools can't hold nulls, their nullable variants can.
        assert result.lazy().collect()["a"].to_native().dtype.name in {"Int8", "boolean"}


@pytest.mark.parametrize("default", ["False", nw.col("b")])
def test_replace_strict_boolean_return_dtype_with_string_default(
    constructor: Constructor, request: pytest.FixtureRequest, default: Any
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    df = nw.from_native(constructor({"a": [1, 2], "b": ["True", "False"]}))
    if _is_builtin_dask(df):
        # NumPy's bool cast turns any non-empty string into `True`.
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    expr = nw.col("a").replace_strict({1: True}, default=default, return_dtype=nw.Boolean)
    # These raise instead of parsing strings (pandas>=3.2 would cast them by truthiness).
    if any(x in str(constructor) for x in ("polars", "pandas", "modin", "cudf", "dask")):
        with pytest.raises(Exception) as exc_info:  # noqa: PT011
            df.lazy().select(expr).collect()
        assert not isinstance(exc_info.value, NotImplementedError)
    else:
        assert_equal_data(df.select(expr), {"a": [True, False]})


def test_replace_strict_boolean_return_dtype_with_null_string_default(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor):
        if polars_lt_v1:
            pytest.skip(reason=pl_skip_reason)
        reason = "Polars can't cast String to Boolean, not even unused values"
        request.applymarker(pytest.mark.xfail(reason=reason))

    # Only the null of `b` is in use, so there's no string to cast.
    df = nw.from_native(constructor({"a": [1, 2], "b": ["x", None]}))
    if _is_builtin_dask(df):
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    expr = nw.col("a").replace_strict(
        {1: True}, default=nw.col("b"), return_dtype=nw.Boolean
    )
    assert_equal_data(df.select(expr), {"a": [True, None]})


@pytest.mark.parametrize(
    ("replacement", "default"), [(2**53 + 1, -1), (2**53 + 1, "-1"), (str(2**53 + 1), -1)]
)
def test_replace_strict_int_replacement_next_to_null_is_exact(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    replacement: int | str,
    default: int | str,
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    # float64 can't hold `2**53 + 1` exactly.
    df = nw.from_native(constructor({"a": [1, 2, 3]}))
    if _is_builtin_dask(df):
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    expr = nw.col("a").replace_strict(
        {1: replacement, 2: None}, default=default, return_dtype=nw.Int64
    )
    assert_equal_data(df.select(expr), {"a": [2**53 + 1, None, -1]})


@pytest.mark.parametrize(("replacement", "default"), [(5, 2**64 - 1), (2**64 - 1, 5)])
def test_replace_strict_large_uint64(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    replacement: int,
    default: int,
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    no_large_literals = ("pyarrow_table", "ibis", "pyspark", "sqlframe")
    if any(x in str(constructor) for x in no_large_literals) or (
        "polars" in str(constructor)
        and POLARS_VERSION < PkgVersion("1.17")
        and replacement > default
    ):
        reason = "These backends can't create a literal above the Int64 range"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if "dask" in str(constructor):
        pytest.skip(reason="Dask mixes Int64 and UInt64 as Float64")
    df = nw.from_native(constructor({"a": [1, 2]}))
    expr = nw.col("a").replace_strict(
        {1: replacement}, default=default, return_dtype=nw.UInt64
    )
    assert_equal_data(df.select(expr), {"a": [replacement, default]})


@pytest.mark.parametrize("replacement", ["", 2.5])
def test_replace_strict_not_an_integer_raises(
    constructor_eager: ConstructorEager,
    request: pytest.FixtureRequest,
    replacement: str | float,
) -> None:
    if "polars" in str(constructor_eager):
        if polars_lt_v1:
            pytest.skip(reason=pl_skip_reason)
        request.applymarker(pytest.mark.xfail(reason="Polars returns null or truncates"))

    df = nw.from_native(constructor_eager({"a": [1, 2]}))
    with pytest.raises(Exception) as exc_info:  # noqa: PT011
        df["a"].replace_strict({1: replacement}, default=0, return_dtype=nw.Int64)
    assert not isinstance(exc_info.value, NotImplementedError)


@pytest.mark.filterwarnings(
    "ignore:.*out-of-bound Python integers.*:DeprecationWarning"  # NumPy 1.24 to 1.26
)
@pytest.mark.parametrize("data", [[1], [1, 2]])
@pytest.mark.parametrize(
    ("replacement", "return_dtype"),
    [
        (1000, nw.Int8),
        ("1000", nw.Int8),
        (-1, nw.UInt8),
        (2**63, nw.Int64),
        ("x", nw.Int64),
    ],
)
def test_replace_strict_unfit_number_error_type(
    constructor: Constructor,
    data: list[int],
    replacement: int | str,
    return_dtype: type[NonNestedDType],
) -> None:
    df = nw.from_native(constructor({"a": data}))
    is_dask_plugin = df.implementation.is_dask() and not _is_builtin_dask(df)
    if not (df.implementation.is_pandas_like() or is_dask_plugin):
        pytest.skip(reason="Other backends raise their native errors")
    if is_dask_plugin and replacement == 2**63:
        pytest.skip(reason="pandas' `replace` fails on ints above the Int64 range")
    # The unmatched 2 adds a null, which changes the native dtype for NumPy.
    expr = nw.col("a").replace_strict(
        {1: replacement}, default=None, return_dtype=return_dtype
    )
    with pytest.raises(InvalidOperationError, match="don't fit"):
        df.lazy().select(expr).collect()


def test_replace_strict_float_above_int64_raises(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    if "polars" in str(constructor_eager):
        if polars_lt_v1:
            pytest.skip(reason=pl_skip_reason)
        request.applymarker(pytest.mark.xfail(reason="Polars returns null"))

    if "pyarrow_table" in str(constructor_eager):
        pytest.skip(reason="PyArrow only raises on some CPU architectures")

    # As a float, `2**63 - 1` rounds to `2**63`.
    df = nw.from_native(constructor_eager({"a": [2], "b": [2.0**63]}))
    with pytest.raises(Exception, match=r"(?i)fit|range|overflow|cast"):
        df["a"].replace_strict({1: 0}, default=df["b"], return_dtype=nw.Int64)


def test_replace_strict_list_return_dtype(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    if "pandas" in str(constructor_eager) or "modin" in str(constructor_eager):
        if PANDAS_VERSION < PkgVersion("2.2"):
            pytest.skip(reason="narwhals supports List from pandas 2.2")
        pytest.importorskip("pyarrow")

    # NumPy could stack lists of the same length into a 2D array.
    df = nw.from_native(constructor_eager({"a": [1, 2]}))
    result = df["a"].replace_strict(
        {1: [1, 2], 2: [3, 4]}, return_dtype=nw.List(nw.Int64)
    )
    assert_equal_data({"a": result}, {"a": [[1, 2], [3, 4]]})


def test_replace_strict_datetime_to_boolean_raises(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    if (
        "pyspark" in str(constructor)
        and "sqlframe" not in str(constructor)
        and PYSPARK_VERSION < PkgVersion("4")
    ):
        request.applymarker(pytest.mark.xfail(reason="Spark<4 (ANSI off) casts dates"))

    df = nw.from_native(constructor({"a": [1, 2], "b": [datetime(2020, 1, 1)] * 2}))
    if _is_builtin_dask(df):
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    expr = nw.col("a").replace_strict(
        {1: True}, default=nw.col("b"), return_dtype=nw.Boolean
    )
    with pytest.raises(Exception, match=r"(?i)bool|invalid object type"):
        df.lazy().select(expr).collect()


def test_replace_strict_unused_default_of_uncastable_type(
    constructor_eager: ConstructorEager, request: pytest.FixtureRequest
) -> None:
    if "polars" in str(constructor_eager):
        if polars_lt_v1:
            pytest.skip(reason=pl_skip_reason)
        reason = "Polars can't cast integers to Categorical, not even unused values"
        can_cast = PkgVersion("1.32") <= POLARS_VERSION < PkgVersion("2")
        request.applymarker(pytest.mark.xfail(not can_cast, reason=reason))
    if "pyarrow_table" in str(constructor_eager) and PYARROW_VERSION < PkgVersion("15"):
        request.applymarker(
            pytest.mark.xfail(reason="pyarrow<15 cannot cast `string` to `dictionary`")
        )

    df = nw.from_native(constructor_eager({"a": [1, 1]}))
    result = df["a"].replace_strict({1: "x"}, default=0, return_dtype=nw.Categorical)
    assert_equal_data({"a": result}, {"a": ["x", "x"]})


def test_replace_strict_int_column_default_with_nulls_is_exact(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor) and polars_lt_v1:
        pytest.skip(reason=pl_skip_reason)

    # float64 can't hold `2**53 + 1` exactly, so `b` must keep its null as an int.
    df = nw.from_native(constructor({"a": [2, 3], "b": [2**53 + 1, 2**53 + 1]}))
    if _is_builtin_dask(df):
        request.applymarker(pytest.mark.xfail(reason=BUILTIN_DASK_FROZEN))
    default = nw.when(nw.col("a") == 2).then(nw.col("b"))
    if df.select(default).collect_schema()["b"] != nw.Int64:
        pytest.skip(reason="NumPy-backed ints turn into floats next to a null")
    expr = nw.col("a").replace_strict({1: 0}, default=default, return_dtype=nw.Int64)
    assert_equal_data(df.select(expr), {"a": [2**53 + 1, None]})


@pytest.mark.parametrize(
    ("data", "mapping", "default", "expected"),
    [
        ([2], {1: "a"}, "a", ["a"]),
        ([1, 3], {1: "a", 2: "b"}, "b", ["a", "b"]),
        ([1, 3], {1: "a"}, nw.col("b"), ["a", "b"]),
    ],
)
@pytest.mark.parametrize("enum", [False, True])
def test_replace_strict_categorical_return_dtype(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    data: list[int],
    mapping: dict[int, str],
    default: Any,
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
    df = nw.from_native(constructor({"a": data, "b": ["b"] * len(data)}))
    result = df.select(
        nw.col("a").replace_strict(mapping, default=default, return_dtype=return_dtype)
    )
    assert result.collect_schema() == {"a": return_dtype}
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("mapping", "default"), [({1: "a"}, "c"), ({1: "c"}, "a"), ({1: "a"}, nw.col("b"))]
)
def test_replace_strict_value_not_in_enum_categories(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    mapping: dict[int, str],
    default: Any,
) -> None:
    xfail_if_pyspark_connect(constructor, request)

    if "polars" in str(constructor):
        if polars_lt_v1:
            pytest.skip(reason=pl_skip_reason)
        request.applymarker(pytest.mark.xfail(reason="Polars returns null"))
    if any(
        x in str(constructor) for x in ("pyarrow_table", "ibis", "pyspark", "sqlframe")
    ):
        request.applymarker(pytest.mark.xfail(reason="Enum not supported"))
    if "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="Dask casts them to null"))

    df = nw.from_native(constructor({"a": [1, 2], "b": ["a", "c"]}))
    expr = nw.col("a").replace_strict(
        mapping, default=default, return_dtype=nw.Enum(["a", "b"])
    )
    with pytest.raises(Exception) as exc_info:  # noqa: PT011
        df.lazy().select(expr).collect()
    # pandas>=3 warns before turning them into nulls (the test config raises warnings).
    unwanted = (NotImplementedError, UnsupportedDTypeError, Warning)
    assert not isinstance(exc_info.value, unwanted)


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
    request.applymarker(
        pytest.mark.xfail(_is_builtin_dask(df), reason=BUILTIN_DASK_FROZEN)
    )
    expr = nw.col("a").replace_strict({1: 1000}, default=-1, return_dtype=nw.Int8)
    with pytest.raises(InvalidOperationError):
        df.select(expr).collect()
