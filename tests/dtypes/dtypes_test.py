from __future__ import annotations

import enum
import re
import sys
from contextlib import AbstractContextManager, nullcontext as does_not_warn
from datetime import UTC, datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals.exceptions import InvalidOperationError, PerformanceWarning
from tests.utils import (
    NOT_INSTALLED,
    PANDAS_VERSION,
    POLARS_VERSION,
    PYARROW_VERSION,
    assert_equal_hash,
    pyspark_session,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from narwhals.typing import IntoFrame, IntoSeries, NonNestedDType
    from tests.utils import Constructor, ConstructorPandasLike, NestedOrEnumDType


@pytest.mark.parametrize("time_unit", ["us", "ns", "ms"])
@pytest.mark.parametrize("time_zone", ["Europe/Rome", UTC, None])
def test_datetime_valid(
    time_unit: Literal["us", "ns", "ms"], time_zone: str | timezone | None
) -> None:
    dtype = nw.Datetime(time_unit=time_unit, time_zone=time_zone)

    assert dtype == nw.Datetime(time_unit=time_unit, time_zone=time_zone)
    assert dtype == nw.Datetime

    if time_zone:
        assert dtype != nw.Datetime(time_unit=time_unit)
    if time_unit != "ms":
        assert dtype != nw.Datetime(time_unit="ms")


@pytest.mark.parametrize("time_unit", ["abc"])
def test_datetime_invalid(time_unit: str) -> None:
    with pytest.raises(ValueError, match="invalid `time_unit`"):
        nw.Datetime(time_unit=time_unit)  # type: ignore[arg-type]


@pytest.mark.parametrize("time_unit", ["us", "ns", "ms"])
def test_duration_valid(time_unit: Literal["us", "ns", "ms"]) -> None:
    dtype = nw.Duration(time_unit=time_unit)

    assert dtype == nw.Duration(time_unit=time_unit)
    assert dtype == nw.Duration

    if time_unit != "ms":
        assert dtype != nw.Duration(time_unit="ms")


@pytest.mark.parametrize("time_unit", ["abc"])
def test_duration_invalid(time_unit: str) -> None:
    with pytest.raises(ValueError, match="invalid `time_unit`"):
        nw.Duration(time_unit=time_unit)  # type: ignore[arg-type]


def test_list_valid() -> None:
    dtype = nw.List(nw.Int64)
    assert dtype == nw.List(nw.Int64)
    assert dtype == nw.List
    assert dtype != nw.List(nw.Float32)
    assert dtype != nw.Duration
    assert repr(dtype) == "List(Int64)"
    dtype = nw.List(nw.List(nw.Int64))
    assert dtype == nw.List(nw.List(nw.Int64))
    assert dtype == nw.List
    assert dtype != nw.List(nw.List(nw.Float32))
    assert_equal_hash(dtype, nw.List(nw.List(nw.Int64)))


def test_array_valid() -> None:
    dtype = nw.Array(nw.Int64, 2)
    assert dtype == nw.Array(nw.Int64, 2)
    assert dtype == nw.Array
    assert dtype != nw.Array(nw.Int64, 3)
    assert dtype != nw.Array(nw.Float32, 2)
    assert dtype != nw.Duration
    assert repr(dtype) == "Array(Int64, shape=(2,))"
    dtype = nw.Array(nw.Array(nw.Int64, 2), 2)
    assert dtype == nw.Array(nw.Array(nw.Int64, 2), 2)
    assert dtype == nw.Array
    assert dtype != nw.Array(nw.Array(nw.Float32, 2), 2)
    assert_equal_hash(dtype, nw.Array(nw.Array(nw.Int64, 2), 2))

    with pytest.raises(TypeError, match="invalid input for shape"):
        nw.Array(nw.Int64(), shape=None)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="invalid input for shape"):
        nw.Array(nw.Int64(), shape="invalid_type")  # type: ignore[arg-type]


def test_map_valid() -> None:
    dtype = nw.Map(nw.Int64, nw.String)
    assert dtype == nw.Map(nw.Int64, nw.String)
    assert dtype == nw.Map
    assert dtype != nw.Map(nw.Int64, nw.Int64)
    assert dtype != nw.Duration
    assert repr(dtype) == "Map(Int64, String)"
    assert_equal_hash(dtype, nw.Map(nw.Int64, nw.String))


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        (nw.Object, nw.Int64, "`Object` is not allowed as a `Map` key dtype."),
        (nw.Object(), nw.Int64, "`Object` is not allowed as a `Map` key dtype."),
        (nw.List, nw.Int64, "'nw.List' is not valid in this context."),
        (nw.String, nw.Struct, "'nw.Struct' is not valid in this context."),
        ("str", nw.Int64, "Expected Narwhals dtype, got: 'str'."),
    ],
)
def test_map_invalid(key: Any, value: Any, match: str) -> None:
    with pytest.raises(TypeError, match=re.escape(match)):
        nw.Map(key, value)


def test_struct_valid() -> None:
    dtype = nw.Struct([nw.Field("a", nw.Int64)])
    assert dtype == nw.Struct([nw.Field("a", nw.Int64)])
    assert dtype == nw.Struct
    assert dtype != nw.Struct([nw.Field("a", nw.Float32)])
    assert dtype != nw.Duration
    assert repr(dtype) == "Struct({'a': Int64})"

    dtype = nw.Struct({"a": nw.Int64, "b": nw.String})
    assert dtype == nw.Struct({"a": nw.Int64, "b": nw.String})
    assert dtype.to_schema() == nw.Struct({"a": nw.Int64, "b": nw.String}).to_schema()
    assert dtype == nw.Struct
    assert dtype != nw.Struct({"a": nw.Int32, "b": nw.String})
    assert_equal_hash(dtype, nw.Struct({"a": nw.Int64, "b": nw.String}))


def test_struct_reverse() -> None:
    dtype1 = nw.Struct({"a": nw.Int64, "b": nw.String})
    dtype1_reversed = nw.Struct([nw.Field(*field) for field in reversed(dtype1)])
    dtype2 = nw.Struct({"b": nw.String, "a": nw.Int64})
    assert dtype1_reversed == dtype2


def test_field_repr() -> None:
    dtype = nw.Field("a", nw.Int32)
    assert repr(dtype) == "Field('a', Int32)"


def test_field_eq() -> None:
    field_1 = nw.Field("a", nw.String)
    field_2 = nw.Field("a", nw.String())
    field_3 = nw.Field("b", nw.Datetime())
    field_4 = nw.Field("b", nw.Datetime("ms"))
    field_5 = nw.Field("b", nw.Datetime)

    assert field_1 == field_2
    assert field_2 != field_3
    # bit of a head-scratcher
    assert field_3 != field_4
    assert field_3 == field_5
    assert field_4 == field_5
    assert field_1 != field_1.dtype


def test_struct_hashes() -> None:
    dtypes = (
        nw.Struct,
        nw.Struct([nw.Field("a", nw.Int64)]),
        nw.Struct([nw.Field("a", nw.Int64), nw.Field("b", nw.List(nw.Int64))]),
    )
    assert len({hash(tp) for tp in (dtypes)}) == 3


def test_2d_array(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    version_conditions = [
        (PANDAS_VERSION < PkgVersion("2.2"), "Requires pandas 2.2+ for 2D array support"),
        (
            "pyarrow_table" in str(constructor) and PYARROW_VERSION < PkgVersion("14"),
            "PyArrow 14+ required for 2D array support",
        ),
    ]
    for condition, reason in version_conditions:
        if condition:
            pytest.skip(reason)
    if "pandas" in str(constructor):
        pytest.importorskip("pyarrow")

    if any(x in str(constructor) for x in ("dask", "cudf", "pyspark")):
        request.applymarker(
            pytest.mark.xfail(
                reason="2D array operations not supported in these backends"
            )
        )

    data = {"a": [[[1, 2], [3, 4], [5, 6]]]}
    df = nw.from_native(constructor(data)).cast({"a": nw.Array(nw.Int64(), (3, 2))})
    assert df.collect_schema()["a"] == nw.Array(nw.Int64(), (3, 2))
    assert df.collect_schema()["a"] == nw.Array(nw.Array(nw.Int64(), 2), 3)


def test_array_inner_recursive() -> None:
    # https://github.com/pola-rs/polars/blob/210b34bee60db71ece147db060f570a41ba63c5d/py-polars/tests/unit/datatypes/test_array.py#L360-L365
    shape = (2, 3, 4, 5)
    dtype = nw.Array(nw.Int64, shape=shape)
    for dim in shape:
        assert isinstance(dtype, nw.Array)
        assert dtype.size == dim
        dtype = dtype.inner


@pytest.mark.skipif(
    sys.platform == "emscripten",
    reason="Pyodide can overflow the WebAssembly stack before `RecursionError` (pyodide#5959)",
)
def test_array_inner_recursive_repr() -> None:
    dtype_1 = nw.Array(nw.Int64, 2)
    dtype_2 = nw.Array(dtype_1, 1)
    dtype_3 = nw.Array(dtype_2, 2)
    dtype_1.inner = dtype_3.inner
    with pytest.raises(RecursionError):
        repr(dtype_3)


def test_second_time_unit() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import numpy as np
    import pandas as pd
    import pyarrow as pa

    s: IntoSeries = pd.Series(np.array([np.datetime64("2020-01-01", "s")]))
    result = nw.from_native(s, series_only=True)
    expected_unit: Literal["ns", "us", "ms", "s"] = (
        "s" if PANDAS_VERSION >= PkgVersion("2") else "ns"
    )
    assert result.dtype == nw.Datetime(expected_unit)

    ts_sec = pa.timestamp("s")
    s = pa.chunked_array([pa.array([datetime(2020, 1, 1)], type=ts_sec)], type=ts_sec)
    result = nw.from_native(s, series_only=True)
    assert result.dtype == nw.Datetime("s")

    s = pd.Series(np.array([np.timedelta64(1, "s")]))
    result = nw.from_native(s, series_only=True)
    assert result.dtype == nw.Duration(expected_unit)

    dur_sec = pa.duration("s")
    s = pa.chunked_array([pa.array([timedelta(1)], type=dur_sec)], type=dur_sec)
    result = nw.from_native(s, series_only=True)
    assert result.dtype == nw.Duration("s")


@pytest.mark.skipif(
    PANDAS_VERSION >= PkgVersion("3"),
    reason="pandas 3.0+ disallows this kind of inplace modification",
)
@pytest.mark.filterwarnings("ignore:Setting an item of incompatible")
def test_pandas_inplace_modification_1267() -> None:  # pragma: no cover
    pytest.importorskip("pandas")
    import pandas as pd

    # Without Any, the assignment `s[0] = 999.5` is correctly spotted as a typing issue
    s: pd.Series[Any] = pd.Series([1, 2, 3])
    snw = nw.from_native(s, series_only=True)
    assert snw.dtype == nw.Int64
    s[0] = 999.5
    assert snw.dtype == nw.Float64


def test_pandas_fixed_offset_1302() -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    import pandas as pd

    result = nw.from_native(
        pd.Series(pd.to_datetime(["2020-01-01T00:00:00.000000000+01:00"])),
        series_only=True,
    ).dtype
    expected_timezone = (
        "UTC+01:00" if PANDAS_VERSION >= PkgVersion("2") else "pytz.FixedOffset(60)"
    )
    assert result == nw.Datetime("ns", expected_timezone)

    if PANDAS_VERSION >= PkgVersion("2"):
        result = nw.from_native(
            pd.Series(
                pd.to_datetime(["2020-01-01T00:00:00.000000000+01:00"])
            ).convert_dtypes(dtype_backend="pyarrow"),
            series_only=True,
        ).dtype
        assert result == nw.Datetime("ns", "+01:00")
    else:  # pragma: no cover
        pass


@pytest.mark.parametrize(
    ("native_dtype", "expected"),
    [
        ("datetime64[ns, Etc/GMT+5]", nw.Datetime("ns", "Etc/GMT+5")),
        ("datetime64[us, Etc/GMT-14]", nw.Datetime("us", "Etc/GMT-14")),
        (
            "datetime64[ms, America/Argentina/Buenos_Aires]",
            nw.Datetime("ms", "America/Argentina/Buenos_Aires"),
        ),
        (
            "datetime64[s, America/Port-au-Prince]",
            nw.Datetime("s", "America/Port-au-Prince"),
        ),
        ("datetime64[ns, EST5EDT]", nw.Datetime("ns", "EST5EDT")),
        ("datetime64[ns, UTC-05:30]", nw.Datetime("ns", "UTC-05:30")),
        (
            "datetime64[ns, pytz.FixedOffset(-60)]",
            nw.Datetime("ns", "pytz.FixedOffset(-60)"),
        ),
    ],
)
def test_pandas_datetime_time_zone_names_4220(
    native_dtype: str, expected: nw.Datetime
) -> None:
    pytest.importorskip("pandas")
    from narwhals._pandas_like.utils import native_to_narwhals_dtype
    from narwhals._utils import Implementation, Version

    result = native_to_narwhals_dtype(native_dtype, Version.MAIN, Implementation.PANDAS)
    assert result == expected


def test_unhashable_categorical_dtype_4089() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    from narwhals._pandas_like.utils import native_to_narwhals_dtype
    from narwhals._utils import Implementation, Version

    # Mimics cuDF's `CategoricalDtype`, which defines `__eq__` but not `__hash__`.
    class UnhashableCategoricalDtype(pd.CategoricalDtype):
        __hash__ = None  # type: ignore[assignment]

    dtype = UnhashableCategoricalDtype(["a", "b"])
    result = native_to_narwhals_dtype(dtype, Version.MAIN, Implementation.PANDAS)
    assert result == nw.Categorical


def from_native_collect_schema(native: IntoFrame) -> nw.Schema:
    return nw.from_native(native).collect_schema()


def test_huge_int() -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("polars")

    import duckdb
    import polars as pl

    df = pl.DataFrame({"a": [1, 2, 3]})

    if POLARS_VERSION >= PkgVersion("1.18"):
        result = from_native_collect_schema(df.select(pl.col("a").cast(pl.Int128)))
        assert result["a"] == nw.Int128
        assert result.to_polars()["a"] == pl.Int128
    else:  # pragma: no cover
        # Int128 was not available yet
        pass
    if POLARS_VERSION >= PkgVersion("1.34"):
        result = from_native_collect_schema(df.select(pl.col("a").cast(pl.UInt128)))
        assert result["a"] == nw.UInt128
        assert result.to_polars()["a"] == pl.UInt128
    else:  # pragma: no cover
        pass

    conn = duckdb.connect()
    rel = conn.sql("""
        select cast(a as int128) as a
        from df
                     """)
    assert rel is not None
    with pytest.warns(PerformanceWarning):
        result = nw.from_native(rel).schema
    assert result["a"] == nw.Int128

    rel = conn.sql("""
        select cast(a as uint128) as a
        from df
                     """)
    assert rel is not None
    result = from_native_collect_schema(rel)
    assert result["a"] == nw.UInt128

    # TODO(unassigned): once other libraries support Int128/UInt128,
    # add tests for them too


def test_float16() -> None:
    pytest.importorskip("pyarrow")
    import numpy as np
    import pyarrow as pa

    # Build from a NumPy half-float array: passing Python floats with
    # `type=pa.float16()` is rejected ("Expected np.float16 instance") on several
    # PyArrow versions. Reading a half-float array works on all of them.
    ca = pa.chunked_array([pa.array(np.array([1.0, 2.0, 3.0], dtype=np.float16))])
    assert nw.from_native(ca, series_only=True).dtype == nw.Float16

    if POLARS_VERSION >= PkgVersion("1.36"):
        import polars as pl

        s = pl.Series([1.0, 2.0, 3.0], dtype=pl.Float16)
        assert nw.from_native(s, series_only=True).dtype == nw.Float16
    else:  # pragma: no cover
        # Polars added `Float16` in 1.36.0
        pass


@pytest.mark.parametrize(
    ("source_dtype", "expected_native_dtype"),
    [
        ("float64", "float16"),  # NumPy-backed
        # pandas has no nullable (extension) `Float16`, so this degrades to NumPy
        ("Float64", "float16"),
        ("float64[pyarrow]", "halffloat[pyarrow]"),  # PyArrow-backed
    ],
)
def test_float16_pandas(source_dtype: str, expected_native_dtype: str) -> None:
    pytest.importorskip("pandas")
    if "pyarrow" in source_dtype:
        pytest.importorskip("pyarrow")
        if PYARROW_VERSION < PkgVersion("16"):  # pragma: no cover
            pytest.skip("PyArrow added casting to/from half-float in 16.0")

    import pandas as pd

    series = pd.Series([1.0, 2.0, 3.0], dtype=source_dtype)

    result = nw.from_native(series, series_only=True).cast(nw.Float16)
    assert result.dtype == nw.Float16
    native = result.to_native()
    assert str(native.dtype) == expected_native_dtype

    assert nw.from_native(native, series_only=True).dtype == nw.Float16


def test_decimal() -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("polars")

    import duckdb
    import polars as pl

    df = pl.DataFrame({"a": [1]}, schema={"a": pl.Decimal})
    result = nw.from_native(df).schema
    assert result["a"] == nw.Decimal
    con = duckdb.connect()
    rel = con.sql("""
        select *
        from df
                     """)
    assert rel is not None
    result = nw.from_native(rel).collect_schema()
    assert result["a"] == nw.Decimal
    result = nw.from_native(
        df.to_pandas(use_pyarrow_extension_array=True)
    ).collect_schema()
    assert result["a"] == nw.Decimal
    result = nw.from_native(df.to_arrow()).collect_schema()
    assert result["a"] == nw.Decimal


def test_dtype_is_x() -> None:
    dtypes = (
        nw.Array,
        nw.Boolean,
        nw.Categorical,
        nw.Date,
        nw.Datetime,
        nw.Decimal,
        nw.Duration,
        nw.Enum,
        nw.Float16,
        nw.Float32,
        nw.Float64,
        nw.Int8,
        nw.Int16,
        nw.Int32,
        nw.Int64,
        nw.Int128,
        nw.List,
        nw.Object,
        nw.String,
        nw.Struct,
        nw.Time,
        nw.UInt8,
        nw.UInt16,
        nw.UInt32,
        nw.UInt64,
        nw.UInt128,
        nw.Unknown,
        nw.Binary,
    )

    is_signed_integer = {nw.Int8, nw.Int16, nw.Int32, nw.Int64, nw.Int128}
    is_unsigned_integer = {nw.UInt8, nw.UInt16, nw.UInt32, nw.UInt64, nw.UInt128}
    is_float = {nw.Float16, nw.Float32, nw.Float64}
    is_decimal = {nw.Decimal}
    is_temporal = {nw.Datetime, nw.Date, nw.Duration, nw.Time}
    is_nested = {nw.Array, nw.List, nw.Struct}
    is_boolean = {nw.Boolean}

    for dtype in dtypes:
        assert dtype.is_numeric() == (
            dtype
            in is_signed_integer.union(is_unsigned_integer)
            .union(is_float)
            .union(is_decimal)
        )
        assert dtype.is_integer() == (
            dtype in is_signed_integer.union(is_unsigned_integer)
        )
        assert dtype.is_signed_integer() == (dtype in is_signed_integer)
        assert dtype.is_unsigned_integer() == (dtype in is_unsigned_integer)
        assert dtype.is_float() == (dtype in is_float)
        assert dtype.is_decimal() == (dtype in is_decimal)
        assert dtype.is_temporal() == (dtype in is_temporal)
        assert dtype.is_nested() == (dtype in is_nested)
        assert dtype.is_boolean() == (dtype in is_boolean)


@pytest.mark.skipif(POLARS_VERSION < PkgVersion("1.18"), reason="too old for Int128")
def test_huge_int_to_native() -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("polars")

    import duckdb
    import polars as pl

    df = pl.DataFrame({"a": [1, 2, 3]})
    df_casted = (
        nw.from_native(df).with_columns(a_int=nw.col("a").cast(nw.Int128())).to_native()
    )
    assert df_casted.schema["a_int"] == pl.Int128

    con = duckdb.connect()
    rel = con.sql("""
        select cast(a as int64) as a
        from df
                     """)
    assert rel is not None
    result = (
        nw.from_native(rel)
        .with_columns(
            a_int=nw.col("a").cast(nw.Int128()), a_unit=nw.col("a").cast(nw.UInt128())
        )
        .select("a_int", "a_unit")
        .to_native()
    )
    type_a_int, type_a_unit = result.types
    assert type_a_int == "HUGEINT"
    assert type_a_unit == "UHUGEINT"


@pytest.mark.parametrize(
    ("precision", "scale"), [(None, 1), (None, 20), (2, 1), (10, 1), (10, 8)]
)
def test_cast_decimal_to_native(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    precision: int | None,
    scale: int,
) -> None:
    if "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="Unsupported dtype"))

    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1"):
        pytest.skip(reason="too old to convert to decimal")

    data = {"a": [1.1, 2.2, 3.3]}

    df = nw.from_native(constructor(data))

    if df.implementation.is_pandas_like() and (
        PYARROW_VERSION == NOT_INSTALLED or PANDAS_VERSION < PkgVersion("2.2")
    ):
        pytest.skip(reason="pyarrow is required to convert to decimal dtype")

    native_result = df.cast(
        {"a": nw.Decimal(precision=precision, scale=scale)}
    ).to_native()

    schema = nw.from_native(native_result).collect_schema()
    assert schema["a"] == nw.Decimal(precision, scale)


@pytest.mark.parametrize(
    ("precision", "scale", "exception", "msg"),
    [
        (2.1, 0, TypeError, "precision must be a positive integer between 0 and 38"),
        ("foo", 0, TypeError, "precision must be a positive integer between 0 and 38"),
        (-1, 0, ValueError, "precision must be a positive integer between 0 and 38"),
        (39, 0, ValueError, "precision must be a positive integer between 0 and 38"),
        (None, 2.1, TypeError, "scale must be a positive integer"),
        (None, "foo", TypeError, "scale must be a positive integer"),
        (None, -1, ValueError, "scale must be a positive integer"),
        (2, 3, InvalidOperationError, "scale must be less than or equal to precision"),
    ],
)
def test_decimal_invalid(
    precision: int | None, scale: int, exception: type[Exception], msg: str
) -> None:
    with pytest.raises(exception, match=msg):
        nw.Decimal(precision=precision, scale=scale)


@pytest.mark.parametrize(
    "categories", [["a", "b"], enum.Enum("Test", "a b"), [1, 2, 3], []]
)
def test_enum_valid(categories: Iterable[Any] | type[enum.Enum]) -> None:
    dtype = nw.Enum(categories)
    assert dtype == nw.Enum
    assert len(dtype.categories) == len([*categories])


def test_enum_valid_numpy() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    categories = [np.str_("a"), np.str_("b")]
    dtype = nw.Enum(categories)
    assert dtype == nw.Enum
    assert len(dtype.categories) == len([*categories])


def test_enum_from_series() -> None:
    pytest.importorskip("polars")
    import polars as pl

    elements = "a", "d", "e", "b", "c"
    categories = pl.Series(elements)
    categories_nw = nw.from_native(categories, series_only=True)
    assert nw.Enum(categories_nw).categories == elements
    assert nw.Enum(categories).categories == elements


def test_enum_categories_immutable() -> None:
    dtype = nw.Enum(["a", "b"])
    with pytest.raises(TypeError, match="does not support item assignment"):
        dtype.categories[0] = "c"  # type: ignore[index]
    with pytest.raises(AttributeError):
        dtype.categories = "a", "b", "c"  # type: ignore[misc]


def test_enum_repr_pd() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw.from_native(
        pd.DataFrame(
            {"a": ["broccoli", "cabbage"]}, dtype=pd.CategoricalDtype(ordered=True)
        )
    )
    dtype = df.schema["a"]
    assert isinstance(dtype, nw.Enum)
    assert dtype.categories == ("broccoli", "cabbage")
    assert "Enum(categories=['broccoli', 'cabbage'])" in str(dtype)


def test_enum_repr_pl() -> None:
    pytest.importorskip("polars")
    import polars as pl

    df = nw.from_native(
        pl.DataFrame(
            {"a": ["broccoli", "cabbage"]}, schema={"a": pl.Enum(["broccoli", "cabbage"])}
        )
    )
    dtype = df.schema["a"]
    assert isinstance(dtype, nw.Enum)
    assert dtype.categories == ("broccoli", "cabbage")
    assert "Enum(categories=['broccoli', 'cabbage'])" in repr(dtype)


@pytest.mark.skipif(
    POLARS_VERSION < PkgVersion("1.32"), reason="`pl.Categories` was introduced in 1.32"
)
def test_polars_categorical_with_defined_categories() -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3719
    pytest.importorskip("polars")
    import polars as pl

    import narwhals.selectors as ncs

    dtype = pl.Categorical(categories=pl.Categories("my_name"))
    df = nw.from_native(
        pl.DataFrame({"cat": pl.Series(["a", "b", "a", "c"], dtype=dtype)})
    )

    assert df.schema["cat"] == nw.Categorical
    assert isinstance(df.schema["cat"], nw.Categorical)
    assert df.select(ncs.categorical()).columns == ["cat"]


def test_enum_repr() -> None:
    result = nw.Enum(["a", "b"])
    assert "Enum(categories=['a', 'b'])" in repr(result)
    result = nw.Enum(nw.Implementation)
    assert "Enum(categories=['pandas', 'modin', 'cudf'" in repr(result)


def test_enum_hash() -> None:
    dtype = nw.Enum(["a", "b"])
    assert_equal_hash(dtype, nw.Enum(["a", "b"]))
    with pytest.raises(AssertionError):
        assert_equal_hash(dtype, nw.Enum(["a", "b", "c"]))


@pytest.mark.xfail(
    reason="https://github.com/narwhals-dev/narwhals/pull/3213#discussion_r2437271987"
)
@pytest.mark.parametrize("dtype_name", ["Datetime", "Duration", "Enum"])
def test_dtype_repr_versioned(dtype_name: str) -> None:
    from narwhals.stable import v1 as nw_v1

    dtype_class_main = getattr(nw, dtype_name)
    dtype_class_v1 = getattr(nw_v1, dtype_name)

    assert dtype_class_main is not dtype_class_v1
    assert repr(dtype_class_main) != repr(dtype_class_v1)


def test_datetime_w_tz_duckdb() -> None:
    pytest.importorskip("duckdb")
    import duckdb

    conn = duckdb.connect()
    conn.sql("""set timezone = 'Europe/Amsterdam'""")
    df = nw.from_native(
        conn.sql("""select * from values (timestamptz '2020-01-01')df(a)""")
    )
    result = df.collect_schema()
    assert result["a"] == nw.Datetime("us", "Europe/Amsterdam")
    conn.sql("""set timezone = 'Asia/Kathmandu'""")
    result = df.collect_schema()
    assert result["a"] == nw.Datetime("us", "Asia/Kathmandu")

    df = nw.from_native(
        conn.sql(
            """select * from values (timestamptz '2020-01-01', [[timestamptz '2020-01-02']])df(a,b)"""
        )
    )
    result = df.collect_schema()
    assert result["a"] == nw.Datetime("us", "Asia/Kathmandu")
    assert result["b"] == nw.List(nw.List(nw.Datetime("us", "Asia/Kathmandu")))

    con = duckdb.connect()
    con.sql("""set timezone = 'Asia/Kolkata'""")
    rel = con.sql("""select timestamptz '2020-01-01' as a where false""")
    result = nw.from_native(rel).collect_schema()
    assert result["a"] == nw.Datetime("us", "Asia/Kolkata")


@pytest.mark.slow
def test_datetime_w_tz_pyspark() -> None:  # pragma: no cover
    pytest.importorskip("pyspark")
    session = pyspark_session()

    df = nw.from_native(
        session.createDataFrame([(datetime(2020, 1, 1, tzinfo=UTC),)], ["a"])
    )
    result = df.collect_schema()
    assert result["a"] == nw.Datetime("us", "UTC")
    df = nw.from_native(
        session.createDataFrame([([datetime(2020, 1, 1, tzinfo=UTC)],)], ["a"])
    )
    result = df.collect_schema()
    assert result["a"] == nw.List(nw.Datetime("us", "UTC"))


@pytest.mark.slow
def test_interval_dtypes_pyspark() -> None:  # pragma: no cover
    pytest.importorskip("pyspark")
    from datetime import timedelta

    import pyspark.sql.types as pyspark_types

    session = pyspark_session()
    schema = pyspark_types.StructType(
        [
            pyspark_types.StructField("a", pyspark_types.DayTimeIntervalType(), True),
            pyspark_types.StructField("b", pyspark_types.YearMonthIntervalType(), True),
        ]
    )
    df = nw.from_native(session.createDataFrame([(timedelta(days=1), None)], schema))
    result = df.collect_schema()
    assert result["a"] == nw.Duration("us")
    assert result["b"] == nw.Unknown()
    assert df.select(nw.col("a").cast(nw.Duration("us"))).collect_schema()["a"] == nw.Duration(
        "us"
    )


def test_spark_like_interval_dtype_mapping() -> None:
    from types import SimpleNamespace
    from typing import Any

    from narwhals._spark_like.utils import (
        native_to_narwhals_dtype,
        narwhals_to_native_dtype,
    )
    from narwhals._utils import Version
    from narwhals.exceptions import UnsupportedDTypeError

    spark_type_names = (
        "DoubleType",
        "FloatType",
        "LongType",
        "IntegerType",
        "ShortType",
        "ByteType",
        "StringType",
        "VarcharType",
        "CharType",
        "BooleanType",
        "DateType",
        "TimestampNTZType",
        "TimestampType",
        "DecimalType",
        "ArrayType",
        "StructType",
        "MapType",
        "BinaryType",
        "YearMonthIntervalType",
        "CalendarIntervalType",
    )
    base_types: dict[str, Any] = {name: type(name, (), {}) for name in spark_type_names}
    day_time_cls = type("DayTimeIntervalType", (), {})
    pyspark_stub: Any = SimpleNamespace(**base_types, DayTimeIntervalType=day_time_cls)
    sqlframe_stub: Any = SimpleNamespace(**base_types)
    session: Any = object()

    assert native_to_narwhals_dtype(
        day_time_cls(), Version.MAIN, pyspark_stub, session
    ) == nw.Duration("us")
    assert (
        native_to_narwhals_dtype(
            pyspark_stub.YearMonthIntervalType(), Version.MAIN, pyspark_stub, session
        )
        == nw.Unknown()
    )
    assert (
        native_to_narwhals_dtype(
            pyspark_stub.CalendarIntervalType(), Version.MAIN, pyspark_stub, session
        )
        == nw.Unknown()
    )
    assert isinstance(
        narwhals_to_native_dtype(nw.Duration("us"), Version.MAIN, pyspark_stub, session),
        day_time_cls,
    )
    assert isinstance(
        narwhals_to_native_dtype(nw.Duration, Version.MAIN, pyspark_stub, session),
        day_time_cls,
    )
    with pytest.raises(ValueError, match="Only microsecond precision"):
        narwhals_to_native_dtype(nw.Duration("ms"), Version.MAIN, pyspark_stub, session)
    with pytest.raises(UnsupportedDTypeError, match="SQLFrame"):
        narwhals_to_native_dtype(nw.Duration("us"), Version.MAIN, sqlframe_stub, session)


def test_dtype_base_type_non_nested(non_nested_type: type[NonNestedDType]) -> None:
    assert non_nested_type.base_type() is non_nested_type().base_type()


def test_dtype_base_type_nested(nested_dtype: NestedOrEnumDType) -> None:
    base = nested_dtype.base_type()
    assert base.base_type() == nested_dtype.base_type()


@pytest.mark.parametrize(
    ("dtype", "context"),
    [
        (nw.Datetime("ns"), does_not_warn()),
        (nw.Datetime, does_not_warn()),
        (nw.Datetime(), pytest.warns(UserWarning, match="time_unit")),
        (nw.Datetime("us"), pytest.warns(UserWarning, match="time_unit='us'")),
        (nw.Datetime("s"), pytest.warns(UserWarning, match="time_unit='s'")),
    ],
)
def test_pandas_datetime_ignored_time_unit_warns(
    constructor_pandas_like: ConstructorPandasLike,
    dtype: nw.Datetime | type[nw.Datetime],
    context: AbstractContextManager[Any],
) -> None:
    data = {"a": [datetime(2001, 1, 1), None, datetime(2001, 1, 3)]}
    expr = nw.col("a").cast(dtype)
    df = nw.from_native(constructor_pandas_like(data))
    ctx = does_not_warn() if PANDAS_VERSION >= PkgVersion("2") else context
    with ctx:
        df.select(expr)


def test_dtype___slots___non_nested(non_nested_type: type[NonNestedDType]) -> None:
    dtype = non_nested_type()
    with pytest.raises(AttributeError):
        dtype.i_dont_exist = 100  # type: ignore[union-attr]
    with pytest.raises(AttributeError):
        dtype.__dict__  # noqa: B018
    _ = dtype.__slots__


def test_dtype___slots___nested(nested_dtype: NestedOrEnumDType) -> None:
    with pytest.raises(AttributeError):
        nested_dtype.i_dont_exist = 999  # type: ignore[union-attr]
    with pytest.raises(AttributeError):
        nested_dtype.__dict__  # noqa: B018
    slots = nested_dtype.__slots__
    assert len(slots) != 0, slots
