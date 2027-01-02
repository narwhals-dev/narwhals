from __future__ import annotations

import operator
import threading
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import duckdb
from duckdb import Expression

from narwhals._utils import (
    Implementation,
    Version,
    extend_bool,
    generate_temporary_column_name,
    isinstance_or_issubclass,
    requires,
)
from narwhals.exceptions import ColumnNotFoundError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import TypeAlias

    from duckdb import DuckDBPyRelation

    from narwhals._compliant.typing import CompliantLazyFrameAny
    from narwhals._duckdb.dataframe import DuckDBLazyFrame
    from narwhals._duckdb.expr import DuckDBExpr
    from narwhals.dtypes import DType
    from narwhals.typing import IntoDType, TimeUnit

Incomplete: TypeAlias = Any
"""Review if an progress is made towards [#131].

[#131]: https://github.com/duckdb/duckdb-python/issues/131"""

BACKEND_VERSION = Implementation.DUCKDB._backend_version()
"""Static backend version for `duckdb`."""

if TYPE_CHECKING or BACKEND_VERSION >= (1, 4):
    from duckdb import sqltypes as duckdb_dtypes
else:  # pragma: no cover
    from duckdb import typing as duckdb_dtypes

UNITS_DICT = {
    "y": "year",
    "q": "quarter",
    "mo": "month",
    "d": "day",
    "h": "hour",
    "m": "minute",
    "s": "second",
    "ms": "millisecond",
    "us": "microsecond",
    "ns": "nanosecond",
}
DESCENDING_TO_ORDER = {True: "desc", False: "asc"}
NULLS_LAST_TO_NULLS_POS = {True: "nulls last", False: "nulls first"}

col = duckdb.ColumnExpression
"""Alias for `duckdb.ColumnExpression`."""

lit = duckdb.ConstantExpression
"""Alias for `duckdb.ConstantExpression`."""

when = duckdb.CaseExpression
"""Alias for `duckdb.CaseExpression`."""

F = duckdb.FunctionExpression
"""Alias for `duckdb.FunctionExpression`."""


def qualified_col(table: str, name: str) -> Expression:
    """Column `name` of the relation aliased as `table`."""
    # DuckDB>=2.0 no longer splits `'table."name"'`; the multi-part form needs DuckDB>=1.2.
    return col(f'{table}."{name}"') if BACKEND_VERSION < (1, 2) else col(table, name)


def lambda_expr(
    params: str | Expression | tuple[Expression, ...], expr: Expression, /
) -> Expression:
    """Wraps [`duckdb.LambdaExpression`].

    [`duckdb.LambdaExpression`]: https://duckdb.org/docs/stable/sql/functions/lambda
    """
    try:
        from duckdb import LambdaExpression
    except ModuleNotFoundError as exc:
        msg = f"DuckDB>=1.2.0 is required for this operation. Found: DuckDB {duckdb.__version__}"
        raise NotImplementedError(msg) from exc
    args = (params,) if isinstance(params, Expression) else params
    return LambdaExpression(args, expr)


def concat_str(*exprs: Expression, separator: str = "") -> Expression:
    """Concatenate many strings, NULL inputs are skipped.

    Wraps [concat] and [concat_ws] `FunctionExpression`(s).

    Arguments:
        exprs: Native columns.
        separator: String that will be used to separate the values of each column.


    [concat]: https://duckdb.org/docs/stable/sql/functions/char.html#concatstring-
    [concat_ws]: https://duckdb.org/docs/stable/sql/functions/char.html#concat_wsseparator-string-
    """
    return F("concat_ws", lit(separator), *exprs) if separator else F("concat", *exprs)


def evaluate_exprs_and_aliases(
    df: DuckDBLazyFrame, /, *exprs: DuckDBExpr
) -> list[tuple[str, Expression]]:
    native_results: list[tuple[str, Expression]] = []
    for expr in exprs:
        native_series_list = expr(df)
        output_names = expr._evaluate_output_names(df)
        if expr._alias_output_names is not None:
            output_names = expr._alias_output_names(output_names)
        if len(output_names) != len(native_series_list):  # pragma: no cover
            msg = f"Internal error: got output names {output_names}, but only got {len(native_series_list)} results"
            raise AssertionError(msg)
        native_results.extend(zip(output_names, native_series_list, strict=False))
    return native_results


class DeferredTimeZone:
    """Object which gets passed between `native_to_narwhals_dtype` calls.

    DuckDB stores the time zone in the connection, rather than in the dtypes, so
    this ensures that when calculating the schema of a dataframe with multiple
    timezone-aware columns, that the connection's time zone is only fetched once.

    Note: we cannot make the time zone a cached `DuckDBLazyFrame` property because
    the time zone can be modified after `DuckDBLazyFrame` creation:

    ```python
    df = nw.from_native(rel)
    print(df.collect_schema())
    rel.query("set timezone = 'Asia/Kolkata'")
    print(df.collect_schema())  # should change to reflect new time zone
    ```
    """

    _cached_time_zone: str | None = None

    def __init__(self, rel: DuckDBPyRelation) -> None:
        self._rel = rel

    @property
    def time_zone(self) -> str:
        """Fetch relation time zone (if it wasn't calculated already)."""
        if self._cached_time_zone is None:
            self._cached_time_zone = fetch_rel_time_zone(self._rel)
        return self._cached_time_zone


def native_to_narwhals_dtype(
    duckdb_dtype: duckdb_dtypes.DuckDBPyType,
    version: Version,
    deferred_time_zone: DeferredTimeZone,
) -> DType:
    duckdb_dtype_id: str = duckdb_dtype.id
    dtypes = version.dtypes

    # Handle nested data types first
    if duckdb_dtype_id == "list":
        return dtypes.List(
            native_to_narwhals_dtype(duckdb_dtype.child, version, deferred_time_zone)
        )

    if duckdb_dtype_id == "struct":
        children: list[tuple[Incomplete, Incomplete]] = duckdb_dtype.children
        return dtypes.Struct(
            [
                dtypes.Field(
                    name=child[0],
                    dtype=native_to_narwhals_dtype(child[1], version, deferred_time_zone),
                )
                for child in children
            ]
        )

    if duckdb_dtype_id == "map":
        key_type: Incomplete
        value_type: Incomplete
        (_, key_type), (_, value_type) = duckdb_dtype.children
        return dtypes.Map(
            native_to_narwhals_dtype(key_type, version, deferred_time_zone),
            native_to_narwhals_dtype(value_type, version, deferred_time_zone),
        )

    if duckdb_dtype_id == "array":
        child: Incomplete
        size: Incomplete
        child, size = duckdb_dtype.children
        shape = [size[1]]

        while child[1].id == "array":
            child, size = child[1].children
            shape.insert(0, size[1])

        inner = native_to_narwhals_dtype(child[1], version, deferred_time_zone)
        return dtypes.Array(inner=inner, shape=tuple(shape))

    if duckdb_dtype_id == "enum":
        if version is Version.V1:
            return dtypes.Enum()  # type: ignore[call-arg]
        categories: Incomplete = duckdb_dtype.children[0][1]
        return dtypes.Enum(categories)

    if duckdb_dtype_id == "timestamp with time zone":
        return dtypes.Datetime(time_zone=deferred_time_zone.time_zone)

    if duckdb_dtype_id == "decimal":
        precision: Incomplete
        scale: Incomplete
        (_, precision), (_, scale) = duckdb_dtype.children
        return dtypes.Decimal(precision, scale)

    return _non_nested_native_to_narwhals_dtype(duckdb_dtype_id, version)


_TIME_ZONE_LOCK = threading.Lock()
"""Serializes the only query Narwhals issues *implicitly* on a user's connection.

A connection must not be used concurrently (see [multiple threads]), and a relation
gives us no way to reach its own connection to open a per-thread `.cursor()`.
This keeps `collect_schema()` safe on relations sharing a connection; explicit execution
(`collect`, ...) still follows DuckDB's rules, see [docs/concepts/thread_safety.md].

Note that it only serializes Narwhals against *itself*: a caller running its own query
on the same connection from another thread still races us, and no lock we hold can
prevent that.

[multiple threads]: https://duckdb.org/docs/stable/guides/python/multiple_threads
"""

DEFAULT_CONNECTION_LOCK = threading.Lock()
"""Serializes Narwhals' `duckdb.sql` calls on the default connection (duckdb<2.0 only).

On duckdb<2.0, concurrent `duckdb.sql` calls that replacement-scan a relation from
another connection deadlock; on duckdb>=2.0 they raise `ResourceInUseException`.
"""


def fetch_rel_time_zone(rel: duckdb.DuckDBPyRelation) -> str:
    # Not `rel.query`: on DuckDB>=2.0 its temporary catalog entry makes every relation
    # on the connection rebind. `count()` keeps one row when `rel` is empty.
    time_zone = F("current_setting", lit("TimeZone"))
    with _TIME_ZONE_LOCK:
        result = rel.limit(0).aggregate([time_zone, F("count")]).fetchall()
    return result[0][0]  # type: ignore[no-any-return]


@lru_cache(maxsize=16)
def _non_nested_native_to_narwhals_dtype(duckdb_dtype_id: str, version: Version) -> DType:
    dtypes = version.dtypes
    return {
        "hugeint": dtypes.Int128(),
        "bigint": dtypes.Int64(),
        "integer": dtypes.Int32(),
        "smallint": dtypes.Int16(),
        "tinyint": dtypes.Int8(),
        "uhugeint": dtypes.UInt128(),
        "ubigint": dtypes.UInt64(),
        "uinteger": dtypes.UInt32(),
        "usmallint": dtypes.UInt16(),
        "utinyint": dtypes.UInt8(),
        "double": dtypes.Float64(),
        "float": dtypes.Float32(),
        "varchar": dtypes.String(),
        "date": dtypes.Date(),
        "timestamp_s": dtypes.Datetime("s"),
        "timestamp_ms": dtypes.Datetime("ms"),
        "timestamp": dtypes.Datetime(),
        "timestamp_ns": dtypes.Datetime("ns"),
        "boolean": dtypes.Boolean(),
        "interval": dtypes.Duration(),
        "time": dtypes.Time(),
        "blob": dtypes.Binary(),
    }.get(duckdb_dtype_id, dtypes.Unknown())


dtypes = Version.MAIN.dtypes
NW_TO_DUCKDB_DTYPES: Mapping[type[DType], duckdb_dtypes.DuckDBPyType] = {
    dtypes.Float64: duckdb_dtypes.DOUBLE,
    dtypes.Float32: duckdb_dtypes.FLOAT,
    dtypes.Binary: duckdb_dtypes.BLOB,
    dtypes.String: duckdb_dtypes.VARCHAR,
    dtypes.Boolean: duckdb_dtypes.BOOLEAN,
    dtypes.Date: duckdb_dtypes.DATE,
    dtypes.Time: duckdb_dtypes.TIME,
    dtypes.Int8: duckdb_dtypes.TINYINT,
    dtypes.Int16: duckdb_dtypes.SMALLINT,
    dtypes.Int32: duckdb_dtypes.INTEGER,
    dtypes.Int64: duckdb_dtypes.BIGINT,
    dtypes.Int128: duckdb_dtypes.HUGEINT,
    dtypes.UInt8: duckdb_dtypes.UTINYINT,
    dtypes.UInt16: duckdb_dtypes.USMALLINT,
    dtypes.UInt32: duckdb_dtypes.UINTEGER,
    dtypes.UInt64: duckdb_dtypes.UBIGINT,
    dtypes.UInt128: duckdb_dtypes.UHUGEINT,
}
TIME_UNIT_TO_TIMESTAMP: Mapping[TimeUnit, duckdb_dtypes.DuckDBPyType] = {
    "s": duckdb_dtypes.TIMESTAMP_S,
    "ms": duckdb_dtypes.TIMESTAMP_MS,
    "us": duckdb_dtypes.TIMESTAMP,
    "ns": duckdb_dtypes.TIMESTAMP_NS,
}
UNSUPPORTED_DTYPES = (dtypes.Categorical, dtypes.Float16)


def narwhals_to_native_dtype(  # noqa: PLR0912, C901
    dtype: IntoDType, version: Version, deferred_time_zone: DeferredTimeZone
) -> duckdb_dtypes.DuckDBPyType:
    dtypes = version.dtypes
    base_type = dtype.base_type()
    if duckdb_type := NW_TO_DUCKDB_DTYPES.get(base_type):
        return duckdb_type
    if isinstance_or_issubclass(dtype, dtypes.Enum):
        if version is Version.V1:
            msg = "Converting to Enum is not supported in narwhals.stable.v1"
            raise NotImplementedError(msg)
        if isinstance(dtype, dtypes.Enum):
            categories = ", ".join(
                "'" + category.replace("'", "''") + "'" for category in dtype.categories
            )
            return duckdb_dtypes.DuckDBPyType(f"ENUM({categories})")
        msg = "Can not cast / initialize Enum without categories present"
        raise ValueError(msg)
    if isinstance_or_issubclass(dtype, dtypes.Datetime):
        tu = dtype.time_unit
        tz = dtype.time_zone
        if not tz:
            return TIME_UNIT_TO_TIMESTAMP[tu]
        if tu != "us":
            msg = f"Only microsecond precision is supported for timezone-aware `Datetime` in DuckDB, got {tu} precision"
            raise ValueError(msg)
        if tz != (rel_tz := deferred_time_zone.time_zone):  # pragma: no cover
            msg = f"Only the connection time zone {rel_tz} is supported, got: {tz}."
            raise ValueError(msg)
        # TODO(unassigned): cover once https://github.com/narwhals-dev/narwhals/issues/2742 addressed
        return duckdb_dtypes.TIMESTAMP_TZ  # pragma: no cover
    if isinstance_or_issubclass(dtype, dtypes.Duration):
        if (tu := dtype.time_unit) != "us":  # pragma: no cover
            msg = f"Only microsecond-precision Duration is supported, got {tu} precision"
        return duckdb_dtypes.INTERVAL
    if isinstance_or_issubclass(dtype, dtypes.List):
        inner = narwhals_to_native_dtype(dtype.inner, version, deferred_time_zone)
        return duckdb.list_type(inner)
    if isinstance_or_issubclass(dtype, dtypes.Map):
        return duckdb.map_type(
            narwhals_to_native_dtype(dtype.key, version, deferred_time_zone),
            narwhals_to_native_dtype(dtype.value, version, deferred_time_zone),
        )
    if isinstance_or_issubclass(dtype, dtypes.Struct):
        fields = {
            field.name: narwhals_to_native_dtype(field.dtype, version, deferred_time_zone)
            for field in dtype.fields
        }
        return duckdb.struct_type(fields)
    if isinstance(dtype, dtypes.Array):
        nw_inner: IntoDType = dtype
        while isinstance(nw_inner, dtypes.Array):
            nw_inner = nw_inner.inner
        duckdb_inner = narwhals_to_native_dtype(nw_inner, version, deferred_time_zone)
        duckdb_shape_fmt = "".join(f"[{item}]" for item in dtype.shape)
        return duckdb_dtypes.DuckDBPyType(f"{duckdb_inner}{duckdb_shape_fmt}")
    if isinstance(dtype, dtypes.Decimal):
        return duckdb_dtypes.DuckDBPyType(f"DECIMAL({dtype.precision}, {dtype.scale})")
    if issubclass(base_type, UNSUPPORTED_DTYPES):
        msg = f"Converting to {base_type.__name__} dtype is not supported for DuckDB."
        raise NotImplementedError(msg)
    msg = f"Unknown dtype: {dtype}"  # pragma: no cover
    raise AssertionError(msg)


def parse_into_expression(into_expression: str | Expression) -> Expression:
    return col(into_expression) if isinstance(into_expression, str) else into_expression


def generate_partition_by_sql(  # pragma: no cover
    *partition_by: str | Expression,
) -> str:
    if not partition_by:
        return ""
    by_sql = ", ".join([f"{parse_into_expression(x)}" for x in partition_by])
    return f"partition by {by_sql}"


def join_column_names(*names: str) -> str:
    return ", ".join(str(col(name)) for name in names)


def temporary_view_name(rel: duckdb.DuckDBPyRelation) -> str:
    """Unique name for `rel.query`'s `virtual_table_name`.

    `rel.query(view, sql)` registers `rel` as a view named `view` and runs `sql` on
    `rel`'s own connection (see [relational api]). On duckdb<2.0 we only use it when
    `duckdb.sql(statement)` fails: that runs on the global default connection, which
    cannot see relations from other connections (see
    [using connections in parallel python programs]), but leaves no view behind.

    The name must be unique per call: views persist and the lazy result re-binds by
    name on execution, so a reused name shadows earlier views and corrupts their plans.
    `rel.query` must also run in the frame whose locals the SQL references, as
    [replacement scans] only see the caller's frame.

    We cannot clean the view up: the returned relation is lazy and re-binds the name
    every time it executes, so dropping the view before the caller is done with the
    frame turns any later execution into a `CatalogException`. Where the view lands
    depends on the DuckDB version:

    * duckdb-python >= 1.5.4 ([#471]) puts it in the `temp` catalog, so it is scoped to
      the cursor and released when that cursor is closed.
    * Older versions put it in the connection's current database. That is harmless in
      memory, but a file-backed database would keep it on disk after reopening, and a
      read-only one rejects it (#3567), so we raise for both instead. See
      [thread safety] for the user-facing note.

    [relational api]: https://duckdb.org/docs/current/clients/python/relational_api
    [using connections in parallel python programs]: https://duckdb.org/docs/current/clients/python/overview#using-connections-in-parallel-python-programs
    [replacement scans]: https://duckdb.org/docs/current/clients/c/replacement_scans
    [#471]: https://github.com/duckdb/duckdb-python/pull/471
    [thread safety]: https://narwhals-dev.github.io/narwhals/concepts/thread_safety/
    """
    if BACKEND_VERSION < (1, 5, 4):
        on_disk = "(select path is not null or readonly from duckdb_databases() where database_name = current_database())"
        # `count(*)` forces one row out of the empty `limit(0)`, which avoids a scan.
        if rel.limit(0).aggregate(f"{on_disk}, count(*)").fetchall()[0][0]:
            msg = (
                "`join_asof` and `unpivot` on a file-backed or read-only database require "
                f"'duckdb>=1.5.4', found version {requires._unparse_version(BACKEND_VERSION)!r}: "
                "older versions would write a view into the database itself."
            )
            raise NotImplementedError(msg)
    return generate_temporary_column_name(8, [], prefix="_narwhals_")


def generate_order_by_sql(  # pragma: no cover
    *order_by: str | Expression, descending: Sequence[bool], nulls_last: Sequence[bool]
) -> str:
    if not order_by:
        return ""
    by_sql = ",".join(
        f"{parse_into_expression(x)} {DESCENDING_TO_ORDER[_descending]} {NULLS_LAST_TO_NULLS_POS[_nulls_last]}"
        for x, _descending, _nulls_last in zip(
            order_by, descending, nulls_last, strict=True
        )
    )
    return f"order by {by_sql}"


def order_by_keys(
    *order_by: str | Expression, descending: Sequence[bool], nulls_last: Sequence[bool]
) -> list[Expression]:
    keys = []
    for x, _descending, _nulls_last in zip(order_by, descending, nulls_last, strict=True):
        key = parse_into_expression(x)
        key = key.desc() if _descending else key.asc()
        keys.append(key.nulls_last() if _nulls_last else key.nulls_first())
    return keys


def window_expression(
    expr: Expression,
    partition_by: Sequence[str | Expression] = (),
    order_by: Sequence[str | Expression] = (),
    rows_start: int | None = None,
    rows_end: int | None = None,
    *,
    descending: Sequence[bool] | None = None,
    nulls_last: Sequence[bool] | None = None,
    ignore_nulls: bool = False,
) -> Expression:
    flags = extend_bool(False, len(order_by))
    descending = descending or flags
    nulls_last = nulls_last or flags
    if BACKEND_VERSION < (2, 0, 1):  # pragma: no cover
        return _window_expression_sql(
            expr,
            partition_by,
            order_by,
            rows_start,
            rows_end,
            descending=descending,
            nulls_last=nulls_last,
            ignore_nulls=ignore_nulls,
        )
    if ignore_nulls:
        expr = expr.ignore_nulls()
    no_frame = rows_start is None and rows_end is None
    return expr.over(
        [parse_into_expression(x) for x in partition_by],
        order_by_keys(*order_by, descending=descending, nulls_last=nulls_last),
        rows=None if no_frame else (rows_start, rows_end),
    )


def _window_expression_sql(  # pragma: no cover
    expr: Expression,
    partition_by: Sequence[str | Expression],
    order_by: Sequence[str | Expression],
    rows_start: int | None,
    rows_end: int | None,
    *,
    descending: Sequence[bool],
    nulls_last: Sequence[bool],
    ignore_nulls: bool,
) -> Expression:
    pb = generate_partition_by_sql(*partition_by)
    ob = generate_order_by_sql(*order_by, descending=descending, nulls_last=nulls_last)

    if rows_start is not None and rows_end is not None:
        rows = f"rows between {-rows_start} preceding and {rows_end} following"
    elif rows_end is not None:
        rows = f"rows between unbounded preceding and {rows_end} following"
    elif rows_start is not None:
        rows = f"rows between {-rows_start} preceding and unbounded following"
    else:
        rows = ""

    func = f"{str(expr).removesuffix(')')} ignore nulls)" if ignore_nulls else str(expr)
    return sql_expression(f"{func} over ({pb} {ob} {rows})")


def catch_duckdb_exception(
    exception: Exception, frame: CompliantLazyFrameAny, /
) -> ColumnNotFoundError | Exception:
    if isinstance(exception, duckdb.BinderException) and any(
        msg in str(exception)
        for msg in (
            "not found in FROM clause",
            "this column cannot be referenced before it is defined",
        )
    ):
        return ColumnNotFoundError.from_available_column_names(
            available_columns=frame.columns
        )
    # Just return exception as-is.
    return exception


def _floordiv(dividend: Expression, divisor: Expression) -> Expression:
    # DuckDB's `//` truncates integers and is true division on floats.
    quotient = dividend // divisor
    # `floor` would turn integers into DOUBLE.
    truncated = F("trunc", quotient)
    # `typeof` folds at bind time, so DuckDB only evaluates the arm for this dtype.
    is_float = F("typeof", quotient).isin(lit("FLOAT"), lit("DOUBLE"))
    is_negative_inexact = when(is_float, quotient < truncated).otherwise(
        (dividend % divisor != lit(0)) & ((dividend < lit(0)) != (divisor < lit(0)))
    )
    return when(is_negative_inexact, truncated - lit(1)).otherwise(truncated)


_BINARY_OPS: Mapping[str, Callable[[Expression, Expression], Expression]] = {
    "divide": operator.truediv,
    "floordiv": _floordiv,
    "and": operator.and_,
}


def function(name: str, *args: Expression) -> Expression:
    if name in _BINARY_OPS:
        return _BINARY_OPS[name](*args)
    if name in {"isnull", "isnotnull"}:
        return getattr(args[0], name)()  # type: ignore[no-any-return]
    if name == "count_distinct":
        if BACKEND_VERSION < (2, 0, 1):  # pragma: no cover
            return sql_expression(f"count(distinct {args[0]})")
        return args[0].n_unique()
    return F(name, *args)


def sql_expression(expr: str) -> Expression:
    try:
        from duckdb import SQLExpression
    except ImportError as exc:  # pragma: no cover
        msg = f"DuckDB>=1.3.0 is required for this operation. Found: DuckDB {duckdb.__version__}"
        raise NotImplementedError(msg) from exc
    return SQLExpression(expr)


__all__ = [
    "UNITS_DICT",
    "DeferredTimeZone",
    "F",
    "catch_duckdb_exception",
    "col",
    "concat_str",
    "duckdb_dtypes",
    "fetch_rel_time_zone",
    "function",
    "generate_order_by_sql",
    "generate_partition_by_sql",
    "join_column_names",
    "lambda_expr",
    "lit",
    "narwhals_to_native_dtype",
    "native_to_narwhals_dtype",
    "order_by_keys",
    "parse_into_expression",
    "sql_expression",
    "when",
    "window_expression",
]
