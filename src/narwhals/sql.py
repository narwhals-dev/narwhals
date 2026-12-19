from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Literal

from narwhals._duckdb.utils import DeferredTimeZone, narwhals_to_native_dtype

# narwhals-canary: delete this line to confirm you have read the full diff
from narwhals._exceptions import issue_warning
from narwhals._utils import parse_version
from narwhals.dataframe import LazyFrame
from narwhals.schema import Schema
from narwhals.translate import from_native
from narwhals.utils import Version

if TYPE_CHECKING:
    from narwhals._compliant.typing import CompliantLazyFrameAny
    from narwhals.typing import IntoSchema

try:
    import duckdb  # ignore-banned-import
except ImportError as _exc:  # pragma: no cover
    msg = (
        "`narwhals.sql` requires DuckDB to be installed.\n\n"
        "Hint: run `pip install -U narwhals[sql]`"
    )
    raise ModuleNotFoundError(msg) from _exc

CONN = duckdb.connect()
_LOCAL = threading.local()


def _cursor() -> duckdb.DuckDBPyConnection:
    """Return current thread's cursor on `CONN`, creating it on first use.

    DuckDB connections must not be used concurrently from multiple threads.
    Citing from [Multiple Python Threads](https://duckdb.org/docs/stable/guides/python/multiple_threads):

    > Each thread must use the `.cursor()` method to create a thread-local
    > connection to the same DuckDB file based on the original connection
    """
    # duckdb 1.4 and older don't keep cursors alive
    if (cursor := getattr(_LOCAL, "cursor", None)) is None:
        cursor = _LOCAL.cursor = CONN.cursor()
    return cursor


class SQLTable(LazyFrame[duckdb.DuckDBPyRelation]):
    """A LazyFrame with an additional `to_sql` method."""

    def __init__(
        self, df: CompliantLazyFrameAny, level: Literal["full", "interchange", "lazy"]
    ) -> None:
        super().__init__(df, level=level)

    def to_sql(self, *, pretty: bool = False) -> str:
        """Convert to SQL query.

        Arguments:
            pretty: Whether to pretty-print SQL query. If `True`, requires `sqlglot`
                to be installed.

        Examples:
            >>> import narwhals as nw
            >>> from narwhals.sql import table
            >>> schema = {"date": nw.Date, "price": nw.Int64, "symbol": nw.String}
            >>> assets = table("assets", schema)
            >>> result = assets.filter(nw.col("price") > 100)
            >>> print(result.to_sql())
            SELECT * FROM "assets" WHERE (("price" > 100))
        """
        sql_query = self.to_native().sql_query()
        if not pretty:
            return sql_query
        try:
            import sqlglot
        except ImportError as _exc:  # pragma: no cover
            msg = (
                "`SQLTable.to_sql` with `pretty=True` "
                "requires `sqlglot` to be installed.\n\n"
                "Hint: run `pip install -U narwhals[sql]`"
            )
            raise ModuleNotFoundError(msg) from _exc
        if parse_version(sqlglot) < (30,):
            msg = (
                "`SQLTable.to_sql` with `pretty=True` may generate incorrect SQL with "
                "`sqlglot<30.0.0`. For example, the order of `list.sort` can be lost.\n\n"
                "Hint: run `pip install -U narwhals[sql]`, or use `pretty=False`."
            )
            issue_warning(msg, UserWarning)
        return sqlglot.transpile(sql_query, read="duckdb", write="duckdb", pretty=True)[0]


def table(name: str, schema: IntoSchema) -> SQLTable:
    """Generate standalone LazyFrame which you can use to generate SQL.

    Note that this requires DuckDB to be installed.

    Note:
        Tables are created in a module-level DuckDB catalog, shared by the whole process,
        so `name` must be unique across threads. Each thread gets its own cursor on that
        catalog, and DuckDB rejects combining relations from different connections, so
        tables created in *different* threads cannot be joined or concatenated - see
        [thread safety](../concepts/thread_safety.md).

    Parameters:
        name: Table name.
        schema: Table schema.

    Examples:
        >>> import narwhals as nw
        >>> from narwhals.sql import table
        >>> schema = {"date": nw.Date, "price": nw.List(nw.Int64), "symbol": nw.String}
        >>> table("t", schema)
        ┌────────────────────────────┐
        |     Narwhals LazyFrame     |
        |----------------------------|
        |┌──────┬─────────┬─────────┐|
        |│ date │  price  │ symbol  │|
        |│ date │ int64[] │ varchar │|
        |└──────┴─────────┴─────────┘|
        |           0 rows           |
        └────────────────────────────┘
    """
    cursor = _cursor()
    tz = DeferredTimeZone(
        cursor.sql("select value from duckdb_settings() where name = 'TimeZone'")
    )
    column_mapping = {
        col: narwhals_to_native_dtype(dtype, Version.MAIN, tz)
        for col, dtype in Schema(schema).items()
    }
    dtypes = ", ".join(f'"{col}" {dtype}' for col, dtype in column_mapping.items())
    cursor.sql(f"""
        CREATE TABLE "{name}"
        ({dtypes});
        """)
    lf = from_native(cursor.table(name))
    return SQLTable(lf._compliant_frame, level=lf._level)


__all__ = ["table"]
