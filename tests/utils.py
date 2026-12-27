from __future__ import annotations

import math
import os
import sys
import threading
import warnings
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
import narwhals.selectors as ncs
from narwhals._utils import Implementation
from narwhals.dependencies import get_numpy, get_pandas
from narwhals.translate import from_native

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import TypeAlias

    import pandas as pd
    from duckdb import DuckDBPyConnection, DuckDBPyRelation
    from pyspark.sql import SparkSession
    from sqlframe.duckdb import DuckDBSession

    from narwhals._native import NativeLazyFrame
    from narwhals.typing import Frame, IntoDataFrame, TimeUnit

    NativeFrameT = TypeVar("NativeFrameT", bound="NativeLazyFrame | IntoDataFrame")


NOT_INSTALLED = PkgVersion("0")
"""Sentinel version for backends which are not installed."""


def get_module_version(module_name: str) -> PkgVersion:
    """Return the installed version of `module_name`, or `NOT_INSTALLED`.

    Only the release segment is kept, so `3.0.0rc1` passes `>= 3.0` gates.
    """
    try:
        version = __import__(module_name).__version__
    except ImportError:
        return NOT_INSTALLED
    return PkgVersion(PkgVersion(version).base_version)


IBIS_VERSION = get_module_version("ibis")
NUMPY_VERSION = get_module_version("numpy")
PANDAS_VERSION = get_module_version("pandas")
DUCKDB_VERSION = get_module_version("duckdb")
POLARS_VERSION = get_module_version("polars")
DASK_VERSION = get_module_version("dask")
PYARROW_VERSION = get_module_version("pyarrow")
PYSPARK_VERSION = get_module_version("pyspark")
CUDF_VERSION = get_module_version("cudf")
CUDF_POLARS_VERSION = get_module_version("cudf_polars")

Constructor: TypeAlias = Callable[[Any], "NativeLazyFrame | IntoDataFrame"]
ConstructorEager: TypeAlias = Callable[[Any], "IntoDataFrame"]
ConstructorLazy: TypeAlias = Callable[[Any], "NativeLazyFrame"]
ConstructorPandasLike: TypeAlias = Callable[[Any], "pd.DataFrame"]

POLARS_GPU = bool(os.environ.get("NARWHALS_POLARS_GPU"))
"""Whether lazy Polars frames are collected on the GPU engine (cudf-polars)."""


def is_polars_gpu(constructor: Constructor | ConstructorEager) -> bool:
    return POLARS_GPU and "polars_lazy" in str(constructor)


NestedOrEnumDType: TypeAlias = "nw.List | nw.Array | nw.Struct | nw.Enum"
"""`DType`s which **cannot** be used as bare types."""

ID_PANDAS_LIKE = frozenset(
    ("pandas", "pandas[nullable]", "pandas[pyarrow]", "modin", "modin[pyarrow]", "cudf")
)
ID_CUDF = frozenset(("cudf",))
_CONSTRUCTOR_FIXTURE_NAMES = frozenset[str](
    ("constructor_eager", "constructor", "constructor_pandas_like")
)


def _to_comparable_list(column_values: Any) -> Any:
    if isinstance(column_values, nw.Series) and column_values.implementation.is_pyarrow():
        import pyarrow as pa

        if isinstance(column_values.to_native(), pa.Array):  # pragma: no cover
            # Narwhals Series for PyArrow should be backed by ChunkedArray, not Array.
            msg = "Did not expect to see Arrow Array here"
            raise TypeError(msg)
    if (
        hasattr(column_values, "_compliant_series")
        and column_values._compliant_series._implementation is Implementation.CUDF
    ):  # pragma: no cover
        column_values = column_values.to_pandas()
    if hasattr(column_values, "to_list"):
        return column_values.to_list()
    return list(column_values)


def skip_if_no_categorical_ordering(
    constructor: Constructor | ConstructorEager, /
) -> None:
    """Skip if the backend cannot order a `Categorical` column by its values.

    - `pyspark`, `duckdb` and `ibis` have no categorical dtype.
    - `dask` encodes the categories per partition, so ordering them by value would
      need a compute.
    - `polars<1.32` orders by the physical encoding instead of by value
      (https://github.com/pola-rs/polars/pull/23779).
    - `pyarrow<15` cannot cast `string` to `dictionary`, so the column cannot even be
      created.
    """
    id_ = str(constructor)
    if any(x in id_ for x in ("pyspark", "duckdb", "ibis", "dask")):
        pytest.skip(reason="no `Categorical` dtype")
    if "polars" in id_ and POLARS_VERSION < PkgVersion("1.32"):
        pytest.skip(reason="orders `Categorical` by physical encoding")
    if "pyarrow_table" in id_ and PYARROW_VERSION < PkgVersion("15"):
        pytest.skip(reason="cannot cast `string` to `dictionary`")


def skip_if_no_windowed_corr_cov(constructor: Constructor, /) -> None:
    """Skip unless the backend supports `corr`/`cov` with `over`."""
    id_ = str(constructor)
    if not any(x in id_ for x in ("duckdb", "pyspark", "sqlframe")):
        pytest.skip(reason="no windowed `corr`/`cov`")
    if "duckdb" in id_ and DUCKDB_VERSION < PkgVersion("1.3"):
        pytest.skip(reason="`over` requires DuckDB 1.3.0")


def is_pd_na(value: Any) -> bool:
    return (pd := get_pandas()) is not None and pd.isna(value)


def assert_equal_data(result: Any, expected: Mapping[str, Any]) -> None:
    is_duckdb = (
        hasattr(result, "_compliant_frame")
        and result._compliant_frame._implementation is Implementation.DUCKDB
    )
    is_ibis = (
        hasattr(result, "_compliant_frame")
        and result._compliant_frame._implementation is Implementation.IBIS
    )
    is_spark_like = (
        hasattr(result, "_compliant_frame")
        and result._compliant_frame._implementation.is_spark_like()
    )
    if is_duckdb:
        result = from_native(result.collect("pyarrow"))
    if is_ibis:  # pragma: no cover
        result = from_native(result.to_native().to_pyarrow())
    if hasattr(result, "collect"):
        kwargs: dict[Implementation, dict[str, Any]] = {Implementation.POLARS: {}}

        if os.environ.get("NARWHALS_POLARS_GPU", None):  # pragma: no cover
            kwargs[Implementation.POLARS].update({"engine": "gpu"})
        if engine := os.environ.get("NARWHALS_POLARS_ENGINE"):  # pragma: no cover
            kwargs[Implementation.POLARS].update({"engine": engine})

        result = result.collect(**kwargs.get(result.implementation, {}))

    result_keys = (
        list(result.columns) if hasattr(result, "columns") else list(result.keys())
    )
    assert result_keys == list(expected.keys()), (
        f"Result keys {result_keys}, expected keys: {list(expected.keys())}"
    )
    result = {key: _to_comparable_list(result[key]) for key in expected}

    for key, expected_value in expected.items():
        result_value = result[key]
        # cuDF series can't be iterated over, so convert expected series too.
        comparable_expected = _to_comparable_list(expected_value)
        for i, (lhs, rhs) in enumerate(
            zip(result_value, comparable_expected, strict=True)
        ):
            if isinstance(lhs, float) and not math.isnan(lhs):
                are_equivalent_values = rhs is not None and math.isclose(
                    lhs, rhs, rel_tol=0, abs_tol=1e-6
                )
            elif isinstance(lhs, float) and math.isnan(lhs):
                are_equivalent_values = rhs is None or math.isnan(rhs)
            elif isinstance(rhs, float) and math.isnan(rhs):
                are_equivalent_values = lhs is None or is_pd_na(lhs) or math.isnan(lhs)
            elif lhs is None:
                are_equivalent_values = rhs is None
            elif isinstance(lhs, list) and isinstance(rhs, list):
                are_equivalent_values = len(lhs) == len(rhs) and all(
                    left_side == right_side
                    for left_side, right_side in zip(lhs, rhs, strict=True)
                )
            elif is_pd_na(lhs):
                are_equivalent_values = is_pd_na(rhs)
            elif type(lhs) is date and type(rhs) is datetime:
                are_equivalent_values = datetime(lhs.year, lhs.month, lhs.day) == rhs
            elif (
                is_spark_like
                and isinstance(lhs, datetime)
                and isinstance(rhs, datetime)
                and rhs.tzinfo is None
                and lhs.tzinfo
            ):
                # PySpark converts timezone-naive to timezone-aware by default in many cases.
                # For now, we just assert that the local result matches the expected one.
                # https://github.com/narwhals-dev/narwhals/issues/2793
                are_equivalent_values = lhs.replace(tzinfo=None) == rhs
            else:
                are_equivalent_values = lhs == rhs

            if (np := get_numpy()) is not None and isinstance(
                are_equivalent_values, np.bool_
            ):
                are_equivalent_values = bool(are_equivalent_values)

            assert are_equivalent_values is True, (
                f"Mismatch at index {i}, key {key}: {lhs} != {rhs}\nExpected: {expected}\nGot: {result}"
            )


def assert_equal_series(
    result: nw.Series[Any], expected: Sequence[Any], name: str
) -> None:
    assert_equal_data(result.to_frame(), {name: expected})


def assert_equal_hash(left: Any, right: Any) -> None:
    """Assert that left and right produce identical hash values."""
    __tracebackhide__ = True
    assert left in {right}, (  # noqa: FURB171
        f"inputs do not compare equal by `__hash__`\n[left]: {left}\n[right]: {right}"
    )


def sqlframe_session() -> DuckDBSession:
    from sqlframe.duckdb import DuckDBSession

    # Pin the time zone like `pyspark_session`: on Windows `TZ=UTC` resolves to `Etc/UTC`.
    return DuckDBSession.builder.config("spark.sql.session.timeZone", "UTC").getOrCreate()


def pyspark_session() -> SparkSession:  # pragma: no cover
    if is_spark_connect := os.environ.get("SPARK_CONNECT", None):
        from pyspark.sql.connect.session import SparkSession as _SparkSession
    else:
        from pyspark.sql import SparkSession as _SparkSession
    builder = _SparkSession.builder.appName("unit-tests")
    builder = (
        builder.remote(f"sc://localhost:{os.environ.get('SPARK_PORT', '15002')}")
        if is_spark_connect
        else builder.master("local[1]").config("spark.ui.enabled", "false")
    )
    ret = (
        builder.config("spark.default.parallelism", "1")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    return cast("SparkSession", ret)


def maybe_get_modin_df(df_pandas: pd.DataFrame) -> Any:  # pragma: no cover
    """Convert a pandas DataFrame to a Modin DataFrame if Modin is available."""
    try:
        import modin.pandas as mpd
    except ImportError:  # pragma: no cover
        return df_pandas.copy()
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            return mpd.DataFrame(df_pandas.to_dict(orient="list"))


def interchange_frame(df: pd.DataFrame) -> Any:
    """Return the interchange object of a pandas DataFrame.

    `pandas-stubs` no longer declares `DataFrame.__dataframe__`, as the
    interchange protocol is deprecated since pandas 3.0.
    """
    return df.__dataframe__()  # type: ignore[operator]


def is_windows() -> bool:
    """Check if the current platform is Windows."""
    return sys.platform in {"win32", "cygwin"}


def windows_has_tzdata() -> bool:  # pragma: no cover
    """From PyArrow: python/pyarrow/tests/util.py."""
    return (Path.home() / "Downloads" / "tzdata").exists()


def is_pyarrow_windows_no_tzdata(constructor: Constructor, /) -> bool:
    """Skip test on Windows when the tz database is not configured."""
    return "pyarrow" in str(constructor) and is_windows() and not windows_has_tzdata()


def uses_pyarrow_backend(constructor: Constructor | ConstructorEager) -> bool:
    """Checks if the pandas-like constructor uses pyarrow backend."""
    return constructor.__name__ in {
        "pandas_pyarrow_constructor",
        "modin_pyarrow_constructor",
    }


def skip_if_no_tz_support(constructor: Constructor, /) -> None:
    """Skip pyarrow-backed constructors on Windows without a tz database."""
    if is_pyarrow_windows_no_tzdata(constructor):
        pytest.skip(reason="pyarrow needs a tz database on Windows")


_duckdb_local = threading.local()


def duckdb_relation(
    data: Mapping[str, Any], *, time_zone: str = "UTC"
) -> DuckDBPyRelation:
    """Build a relation on a DuckDB connection shared per thread and time zone.

    DuckDB has one time zone per connection. Connections are not safe for concurrent
    use, and pytest-run-parallel runs the same test in several threads at once. Relations
    from different connections cannot be combined, so frames built within one test
    (thread) share a connection.

    See: https://duckdb.org/docs/lts/guides/python/multiple_threads
    """
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import duckdb
    import pyarrow as pa

    connections: dict[str, DuckDBPyConnection] = _duckdb_local.__dict__
    if (conn := connections.get(time_zone)) is None:
        conn = duckdb.connect()
        conn.sql(f"set timezone = '{time_zone}'")
        connections[time_zone] = conn

    _df = pa.table(data)
    return conn.sql("select * from _df")


def _to_utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        msg = f"Expected a time-zone-aware datetime, got: {value!r}"
        raise ValueError(msg)
    return value.astimezone(UTC)


def constructor_with_tz(
    constructor: Callable[[Any], NativeFrameT], data: Mapping[str, Any], *, time_zone: str
) -> NativeFrameT:
    """Build `data` with `constructor`, converting its datetimes to `time_zone`.

    Datetimes in `data` must be time-zone-aware, in any zone. Backends which cannot
    hold `time_zone` are skipped.

    DuckDB frames can only be combined with frames in the same `time_zone`.
    """
    skip_if_no_tz_support(constructor)
    utc_data = {
        name: [_to_utc(x) if isinstance(x, datetime) else x for x in values]
        for name, values in data.items()
    }
    if time_zone == "UTC":
        return constructor(utc_data)
    if any(x in str(constructor) for x in ("pyspark", "sqlframe", "ibis")):
        pytest.skip(reason="the shared session is in UTC")
    if PANDAS_VERSION < PkgVersion("2.1") and uses_pyarrow_backend(constructor):
        pytest.skip(reason="converting Arrow-backed time zones requires pandas>=2.1")
    if "duckdb" in str(constructor):
        return cast("NativeFrameT", duckdb_relation(utc_data, time_zone=time_zone))
    native: NativeLazyFrame | IntoDataFrame = constructor(utc_data)
    df = nw.from_native(native)
    result = df.with_columns(ncs.datetime().dt.convert_time_zone(time_zone))
    return cast("NativeFrameT", result.to_native())


def constructor_with_ns(
    constructor: Callable[[Any], NativeFrameT],
    data: Mapping[str, Sequence[Any]],
    *,
    columns: Sequence[str],
) -> NativeFrameT:
    """Build `data` with `constructor`, with `columns` as `Datetime("ns")`.

    Values in `columns` are integer nanoseconds since the Unix epoch, or `None`.
    Avoid `-2**63`: NumPy-backed paths reserve it for `NaT`.
    Constructors that cannot preserve nanoseconds are skipped.
    """
    constructor_id = str(constructor)
    if "pyspark" in constructor_id or "sqlframe" in constructor_id:
        pytest.skip(reason="Spark-like test constructors use microsecond timestamps")
    if constructor.__module__ == "pizzlies.testing":  # pragma: no cover
        pytest.skip(reason="pizzlies uses microsecond timestamps")

    converted: dict[str, Any] = dict(data)
    # The Polars-only CI job has no NumPy.
    if "polars" in constructor_id:
        pytest.importorskip("polars")
        import polars as pl

        for name in columns:
            converted[name] = pl.Series(data[name], dtype=pl.Int64).cast(
                pl.Datetime("ns")
            )
    else:
        pytest.importorskip("numpy")
        import numpy as np

        for name in columns:
            converted[name] = np.array(data[name], dtype="datetime64[ns]")

    return constructor(converted)


def maybe_collect(df: Frame) -> Frame:
    """Collect to DataFrame if it is a LazyFrame.

    Use this function to test specific behaviors during collection.
    For example, Polars only errors when we call `collect` in the lazy case.
    """
    return df.collect() if isinstance(df, nw.LazyFrame) else df


def time_unit_compat(time_unit: TimeUnit, request: pytest.FixtureRequest, /) -> TimeUnit:
    """Replace `time_unit` with one that is supported by the requested backend.

    The backend is read from the test id (`request.node.callspec.id`), which only
    contains a backend name if the test is parametrized by a `constructor*` fixture.
    Matching on the id by hand is error-prone (`"pyarrow"` also matches
    `"pandas[pyarrow]"`), so this function does it once.

    The test does not have to call the constructor, only to request one of
    `_CONSTRUCTOR_FIXTURE_NAMES` next to `request`.
    """
    if _CONSTRUCTOR_FIXTURE_NAMES.isdisjoint(request.fixturenames):  # pragma: no cover
        msg = (
            "`time_unit_compat` reads the backend from the test id, so the test must "
            f"request one of these fixtures: {sorted(_CONSTRUCTOR_FIXTURE_NAMES)!r}"
        )
        raise NotImplementedError(msg)
    request_id = request.node.callspec.id
    if "duckdb" in request_id:
        return "us"
    pandas_like = ID_PANDAS_LIKE - ID_CUDF
    if PANDAS_VERSION < PkgVersion("2") and any(
        name in request_id for name in pandas_like
    ):
        return "ns"
    return time_unit


def is_pyspark_connect(constructor: Constructor) -> bool:
    is_spark_connect = bool(os.environ.get("SPARK_CONNECT", None))
    return is_spark_connect and ("pyspark" in str(constructor))


def xfail_if_pyspark_connect(  # pragma: no cover
    constructor: Constructor, request: pytest.FixtureRequest, reason: str = ""
) -> None:
    if is_pyspark_connect(constructor):
        request.applymarker(pytest.mark.xfail(reason=reason))


def any_integer_like_floats(values: list[Any]) -> bool:
    """Return True if any value is a float that represents an integer (e.g. 1.0, 2.0)."""
    return any(isinstance(v, float) and v.is_integer() for v in values)
