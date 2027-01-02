from __future__ import annotations

from functools import reduce
from operator import and_
from typing import TYPE_CHECKING, Any

from narwhals._exceptions import issue_warning
from narwhals._native import is_native_spark_like
from narwhals._spark_like.utils import (
    all_of,
    catch_pyspark_connect_exception,
    catch_pyspark_sql_exception,
    evaluate_exprs,
    import_functions,
    import_native_dtypes,
    import_window,
    native_to_narwhals_dtype,
    needs_quoting,
    quote_if_needed,
)
from narwhals._sql.dataframe import SQLLazyFrame
from narwhals._utils import (
    Implementation,
    ValidateBackendVersion,
    check_column_names_are_unique,
    extend_bool,
    generate_temporary_column_name,
    not_implemented,
    parse_columns_to_drop,
    to_pyarrow_table,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from io import BytesIO
    from pathlib import Path
    from types import ModuleType
    from typing import Self, TypeAlias

    import pyarrow as pa
    from sqlframe.base.column import Column
    from sqlframe.base.dataframe import BaseDataFrame
    from sqlframe.base.window import Window
    from typing_extensions import TypeIs

    from narwhals._compliant.typing import CompliantDataFrameAny
    from narwhals._spark_like.expr import SparkLikeExpr
    from narwhals._spark_like.group_by import SparkLikeLazyGroupBy
    from narwhals._spark_like.namespace import SparkLikeNamespace
    from narwhals._spark_like.utils import SparkSession
    from narwhals._typing import _EagerAllowedImpl
    from narwhals._utils import Version, _LimitedContext
    from narwhals.dataframe import LazyFrame
    from narwhals.dtypes import DType
    from narwhals.typing import JoinStrategy, UniqueKeepStrategy

    SQLFrameDataFrame = BaseDataFrame[Any, Any, Any, Any, Any]

Incomplete: TypeAlias = Any  # pragma: no cover
"""Marker for working code that fails type checking."""


class SparkLikeLazyFrame(
    SQLLazyFrame["SparkLikeExpr", "SQLFrameDataFrame", "LazyFrame[SQLFrameDataFrame]"],
    ValidateBackendVersion,
):
    def __init__(
        self,
        native_dataframe: SQLFrameDataFrame,
        *,
        version: Version,
        implementation: Implementation,
        validate_backend_version: bool = False,
    ) -> None:
        self._native_frame: SQLFrameDataFrame = native_dataframe
        self._implementation = implementation
        self._version = version
        self._cached_schema: dict[str, DType] | None = None
        self._cached_columns: list[str] | None = None
        if validate_backend_version:  # pragma: no cover
            self._validate_backend_version()

    @property
    def _backend_version(self) -> tuple[int, ...]:  # pragma: no cover
        return self._implementation._backend_version()

    @property
    def _F(self):  # type: ignore[no-untyped-def] # noqa: ANN202
        if TYPE_CHECKING:
            from sqlframe.base import functions

            return functions
        return import_functions(self._implementation)

    @property
    def _native_dtypes(self):  # type: ignore[no-untyped-def] # noqa: ANN202
        if TYPE_CHECKING:
            from sqlframe.base import types

            return types
        return import_native_dtypes(self._implementation)

    @property
    def _Window(self) -> type[Window]:
        if TYPE_CHECKING:
            from sqlframe.base.window import Window

            return Window
        return import_window(self._implementation)

    @staticmethod
    def _is_native(obj: SQLFrameDataFrame | Any) -> TypeIs[SQLFrameDataFrame]:
        return is_native_spark_like(obj)

    @classmethod
    def from_native(cls, data: SQLFrameDataFrame, /, *, context: _LimitedContext) -> Self:
        return cls(data, version=context._version, implementation=context._implementation)

    def to_narwhals(self) -> LazyFrame[SQLFrameDataFrame]:
        return self._version.lazyframe(self, level="lazy")

    def __native_namespace__(self) -> ModuleType:  # pragma: no cover
        return self._implementation.to_native_namespace()

    def __narwhals_namespace__(self) -> SparkLikeNamespace:
        from narwhals._spark_like.namespace import SparkLikeNamespace

        return SparkLikeNamespace(
            version=self._version, implementation=self._implementation
        )

    def __narwhals_lazyframe__(self) -> Self:
        return self

    def _with_version(self, version: Version) -> Self:
        return self.__class__(
            self.native, version=version, implementation=self._implementation
        )

    def _with_native(self, df: SQLFrameDataFrame) -> Self:
        return self.__class__(
            df, version=self._version, implementation=self._implementation
        )

    def _to_arrow_schema(self) -> pa.Schema:  # pragma: no cover
        import pyarrow as pa  # ignore-banned-import

        from narwhals._arrow.utils import narwhals_to_native_dtype

        schema: list[tuple[str, pa.DataType]] = []
        nw_schema = self.collect_schema()
        native_schema = self.native.schema
        for key, value in nw_schema.items():
            try:
                native_dtype = narwhals_to_native_dtype(value, self._version)
            except Exception as exc:  # noqa: BLE001
                native_spark_dtype = native_schema[key].dataType  # type: ignore[index]
                # If we can't convert the type, just set it to `pa.null`, and warn.
                # Avoid the warning if we're starting from PySpark's void type.
                # We can avoid the check when we introduce `nw.Null` dtype.
                null_type = self._native_dtypes.NullType  # pyright: ignore[reportAttributeAccessIssue]
                if not isinstance(native_spark_dtype, null_type):
                    issue_warning(
                        f"Could not convert dtype {native_spark_dtype} to PyArrow dtype, {exc!r}",
                        UserWarning,
                    )
                schema.append((key, pa.null()))
            else:
                schema.append((key, native_dtype))
        return pa.schema(schema)

    def _collect_to_arrow(self) -> pa.Table:
        if self._implementation.is_pyspark() and self._backend_version < (4,):
            import pyarrow as pa  # ignore-banned-import

            try:
                return pa.Table.from_batches(self.native._collect_as_arrow())
            except ValueError as exc:
                if "at least one RecordBatch" in str(exc):
                    # Empty dataframe

                    data: dict[str, list[Any]] = {k: [] for k in self.columns}
                    pa_schema = self._to_arrow_schema()
                    return pa.Table.from_pydict(data, schema=pa_schema)
                raise  # pragma: no cover
        elif self._implementation.is_pyspark_connect() and self._backend_version < (4,):
            import pyarrow as pa  # ignore-banned-import

            pa_schema = self._to_arrow_schema()
            return pa.Table.from_pandas(self.native.toPandas(), schema=pa_schema)
        else:
            return to_pyarrow_table(self.native.toArrow())

    def _iter_columns(self) -> Iterator[Column]:
        for col in self.columns:
            yield self._col(col)

    def _col(self, col_name: str, /) -> Column:
        return self._F.col(quote_if_needed(col_name))

    def _name_or_col(self, name: str, /) -> str | Column:
        # Keep plain names as strings: PySpark is slower with a `Column` per name.
        return self._col(name) if needs_quoting(name) else name

    @property
    def columns(self) -> list[str]:
        if self._cached_columns is None:
            self._cached_columns = (
                list(self.schema)
                if self._cached_schema is not None
                else self.native.columns
            )
        return self._cached_columns

    def _collect(
        self, backend: _EagerAllowedImpl | None, **kwargs: Any
    ) -> CompliantDataFrameAny:
        if backend is Implementation.PANDAS:
            from narwhals._pandas_like.dataframe import PandasLikeDataFrame

            return PandasLikeDataFrame(
                self.native.toPandas(),
                implementation=Implementation.PANDAS,
                validate_backend_version=True,
                version=self._version,
                validate_column_names=True,
            )

        if backend is None or backend is Implementation.PYARROW:
            from narwhals._arrow.dataframe import ArrowDataFrame

            return ArrowDataFrame(
                self._collect_to_arrow(),
                validate_backend_version=True,
                version=self._version,
                validate_column_names=True,
            )

        if backend is Implementation.POLARS:
            import polars as pl  # ignore-banned-import

            from narwhals._polars.dataframe import PolarsDataFrame

            return PolarsDataFrame(
                pl.from_arrow(self._collect_to_arrow()),  # type: ignore[arg-type]
                validate_backend_version=True,
                version=self._version,
            )

        msg = f"Unsupported `backend` value: {backend}"  # pragma: no cover
        raise ValueError(msg)  # pragma: no cover

    def collect(
        self, backend: _EagerAllowedImpl | None, **kwargs: Any
    ) -> CompliantDataFrameAny:
        if self._implementation.is_pyspark_connect():
            try:
                return self._collect(backend, **kwargs)
            except Exception as e:  # noqa: BLE001
                raise catch_pyspark_connect_exception(e) from None
        return self._collect(backend, **kwargs)

    def simple_select(self, *column_names: str) -> Self:
        return self._with_native(
            self.native.select(*map(self._name_or_col, column_names))
        )

    def aggregate(self, *exprs: SparkLikeExpr) -> Self:
        return self._select(*exprs, aggregate=True)

    def select(self, *exprs: SparkLikeExpr) -> Self:
        return self._select(*exprs, aggregate=False)

    def _select(self, *exprs: SparkLikeExpr, aggregate: bool) -> Self:
        selection = [col.alias(name) for name, col in evaluate_exprs(self, *exprs)]
        if error := self._check_empty_selection_supported(selection):
            raise error
        # PySpark's agg() raises with no arguments, so use select() to return zero columns.
        project = self.native.agg if aggregate and selection else self.native.select
        if self._implementation.is_pyspark():
            try:
                return self._with_native(project(*selection))
            except Exception as e:  # noqa: BLE001
                raise catch_pyspark_sql_exception(e, self) from None
        return self._with_native(project(*selection))

    def with_columns(self, *exprs: SparkLikeExpr) -> Self:
        new_columns = dict(evaluate_exprs(self, *exprs))
        if self._implementation.is_pyspark():  # pragma: no cover
            try:
                return self._with_native(self.native.withColumns(new_columns))
            except Exception as e:  # noqa: BLE001
                raise catch_pyspark_sql_exception(e, self) from None

        return self._with_native(self.native.withColumns(new_columns))

    def _filter(self, predicate: SparkLikeExpr) -> Self:
        # `[0]` is safe as the predicate's expression only returns a single column
        condition = predicate._call(self)[0]
        if self._implementation.is_pyspark():
            try:
                return self._with_native(self.native.where(condition))
            except Exception as e:  # noqa: BLE001
                raise catch_pyspark_sql_exception(e, self) from None
        return self._with_native(self.native.where(condition))

    @property
    def schema(self) -> dict[str, DType]:
        if self._cached_schema is None:
            self._cached_schema = {
                name: native_to_narwhals_dtype(
                    field.dataType,
                    self._version,
                    self._native_dtypes,
                    self.native.sparkSession,
                )
                for name, field in zip(self.columns, self.native.schema, strict=True)
            }
        return self._cached_schema

    def collect_schema(self) -> dict[str, DType]:
        return self.schema

    def drop(self, columns: Sequence[str], *, strict: bool) -> Self:
        columns_to_drop = parse_columns_to_drop(self, columns, strict=strict)
        return self._with_native(self.native.drop(*columns_to_drop))

    def head(self, n: int) -> Self:
        return self._with_native(self.native.limit(n))

    def group_by(
        self, keys: Sequence[str] | Sequence[SparkLikeExpr], *, drop_null_keys: bool
    ) -> SparkLikeLazyGroupBy:
        from narwhals._spark_like.group_by import SparkLikeLazyGroupBy

        return SparkLikeLazyGroupBy(self, keys, drop_null_keys=drop_null_keys)

    def sort(self, *by: str, descending: bool | Sequence[bool], nulls_last: bool) -> Self:
        descending = extend_bool(descending, len(by))
        if nulls_last:
            sort_funcs = (
                self._F.desc_nulls_last if d else self._F.asc_nulls_last
                for d in descending
            )
        else:
            sort_funcs = (
                self._F.desc_nulls_first if d else self._F.asc_nulls_first
                for d in descending
            )

        sort_cols = [
            sort_f(self._name_or_col(col))
            for col, sort_f in zip(by, sort_funcs, strict=True)
        ]
        return self._with_native(self.native.sort(*sort_cols))

    def top_k(self, k: int, *, by: Iterable[str], reverse: bool | Sequence[bool]) -> Self:
        by = tuple(by)
        reverse = extend_bool(reverse, len(by))
        sort_funcs = (
            self._F.desc_nulls_last if not d else self._F.asc_nulls_last for d in reverse
        )
        sort_cols = [
            sort_f(self._name_or_col(col))
            for col, sort_f in zip(by, sort_funcs, strict=True)
        ]
        return self._with_native(self.native.sort(*sort_cols).limit(k))

    def drop_nulls(self, subset: Sequence[str] | None) -> Self:
        subset_ = subset if subset is not None else self.columns
        # Not `dropna`, which also drops NaN on PySpark.
        not_null = [self._col(name).isNotNull() for name in subset_]
        return self._with_native(self.native.filter(all_of(self._F.lit(True), *not_null)))

    def rename(self, mapping: Mapping[str, str]) -> Self:
        rename_mapping = {
            colname: mapping.get(colname, colname) for colname in self.columns
        }
        check_column_names_are_unique(list(rename_mapping.values()))
        return self._with_native(
            self.native.select(
                [self._col(old).alias(new) for old, new in rename_mapping.items()]
            )
        )

    def unique(
        self,
        subset: Sequence[str] | None,
        *,
        keep: UniqueKeepStrategy,
        order_by: Sequence[str] | None,
    ) -> Self:
        subset_ = subset or self.columns
        if error := self._check_columns_exist(subset_):
            raise error
        tmp_name = generate_temporary_column_name(8, self.columns, prefix="row_index_")
        window = self._Window.partitionBy(*map(self._name_or_col, subset_))
        if keep == "none":
            expr = self._F.count("*").over(window)
        else:
            if order_by and keep == "last":
                window = window.orderBy(
                    *[self._F.desc_nulls_last(self._name_or_col(x)) for x in order_by]
                )
            elif order_by:
                window = window.orderBy(
                    *[self._F.asc_nulls_first(self._name_or_col(x)) for x in order_by]
                )
            else:
                window = window.orderBy(self._F.lit(1))
            expr = self._F.row_number().over(window)
        df = self.native.withColumn(tmp_name, expr).filter(
            self._col(tmp_name) == self._F.lit(1)
        )
        return self._with_native(df).drop([tmp_name], strict=False)

    def join(
        self,
        other: Self,
        *,
        how: JoinStrategy,
        left_on: Sequence[str] | None,
        right_on: Sequence[str] | None,
        suffix: str,
    ) -> Self:
        left_on, right_on = left_on or (), right_on or ()
        if error := (
            self._check_columns_exist(left_on) or other._check_columns_exist(right_on)
        ):
            raise error
        if how in {"semi", "anti"}:
            other = other.simple_select(*dict.fromkeys(right_on))
        left_columns, right_columns = self.columns, other.columns
        rename_mapping = {
            name: f"{name}{suffix}" if name in left_columns else name
            for name in right_columns
        }
        if how != "full":
            # The right keys are not part of the output: give them unique names, so that
            # the join condition is not ambiguous.
            reserved = [*left_columns, *rename_mapping.values()]
            for key in right_on:
                rename_mapping[key] = generate_temporary_column_name(8, reserved)

        right_output_names = (
            rename_mapping[name]
            for name in right_columns
            if how == "full" or name not in right_on
        )

        on = (
            None
            if how == "cross"
            else reduce(
                and_,
                (
                    self._col(left) == self._col(rename_mapping[right])
                    for left, right in zip(left_on, right_on, strict=True)
                ),
            )
        )
        how_native = "full_outer" if how == "full" else how
        joined = self.native.join(
            other.rename(rename_mapping).native, on=on, how=how_native
        )
        return self._with_native(joined).simple_select(*left_columns, *right_output_names)

    def explode(
        self,
        columns: Sequence[str],
        *,
        empty_as_null: bool = True,
        keep_nulls: bool = True,
    ) -> Self:
        explode_col = self._validate_explode_columns(columns)
        explode_col_expr = self._col(explode_col)
        column_names = self.columns

        # Empty and null lists both explode to a single null row below, so drop the
        # rows the flags exclude up front. `array_size` is null for null lists.
        native = self.native
        if not empty_as_null:
            native = native.filter(
                self._F.isnull(explode_col_expr)
                | (self._F.array_size(explode_col_expr) > 0)
            )
        if not keep_nulls:
            native = native.filter(~self._F.isnull(explode_col_expr))

        # Not every sqlframe dialect supports `explode_outer`
        # (see https://github.com/eakmanrq/sqlframe/blob/3cb899c515b101ff4c197d84b34fae490d0ed257/sqlframe/base/functions.py#L2288-L2289),
        # so sqlframe uses `explode`, which drops empty and null lists, and appends
        # their null rows afterwards.
        is_sqlframe = self._implementation.is_sqlframe()
        explode = self._F.explode if is_sqlframe else self._F.explode_outer
        exploded = native.select(
            *[
                self._col(col_name).alias(col_name)
                if col_name != explode_col
                else explode(explode_col_expr).alias(col_name)
                for col_name in column_names
            ]
        )
        if is_sqlframe and (empty_as_null or keep_nulls):
            null_rows = native.filter(
                self._F.isnull(explode_col_expr)
                | (self._F.array_size(explode_col_expr) == 0)
            ).select(
                *[
                    self._col(col_name).alias(col_name)
                    if col_name != explode_col
                    else self._F.lit(None).alias(col_name)
                    for col_name in column_names
                ]
            )
            exploded = exploded.union(null_rows)
        return self._with_native(exploded)

    def unpivot(
        self,
        on: Sequence[str] | None,
        index: Sequence[str] | None,
        variable_name: str,
        value_name: str,
    ) -> Self:
        if self._implementation.is_sqlframe():
            if variable_name == "":
                msg = "`variable_name` cannot be empty string for sqlframe backend."
                raise NotImplementedError(msg)

            if value_name == "":
                msg = "`value_name` cannot be empty string for sqlframe backend."
                raise NotImplementedError(msg)
        else:  # pragma: no cover
            pass

        ids = tuple(index) if index else ()
        values = (
            tuple(set(self.columns).difference(set(ids))) if on is None else tuple(on)
        )
        unpivoted = self.native.unpivot(
            ids=[self._name_or_col(name) for name in ids],
            values=[self._name_or_col(name) for name in values],
            variableColumnName=variable_name,
            valueColumnName=value_name,
        )
        return self._with_native(unpivoted)

    def with_row_index(self, name: str, order_by: Sequence[str]) -> Self:
        if not order_by:
            msg = "Must pass `order_by` to `with_row_index` for PySpark-like"
            raise TypeError(msg)
        check_column_names_are_unique([name, *self.columns])
        row_index_expr = (
            self._F.row_number().over(
                self._Window.partitionBy(self._F.lit(1)).orderBy(
                    *[self._F.asc_nulls_first(self._name_or_col(x)) for x in order_by]
                )
            )
            - 1
        ).alias(name)
        return self._with_native(
            self.native.select(row_index_expr, *map(self._name_or_col, self.columns))
        )

    def sink_parquet(self, file: str | Path | BytesIO) -> None:
        self.native.write.parquet(file)

    @classmethod
    def _from_compliant_dataframe(
        cls,
        frame: CompliantDataFrameAny,
        /,
        *,
        session: SparkSession,
        implementation: Implementation,
        version: Version,
    ) -> SparkLikeLazyFrame:
        from importlib.util import find_spec

        impl = implementation
        is_spark_v4 = (not impl.is_sqlframe()) and impl._backend_version() >= (4, 0, 0)
        if is_spark_v4:  # pragma: no cover
            # pyspark.sql requires pyarrow to be installed from v4.0.0
            # and since v4.0.0 the input to `createDataFrame` can be a PyArrow Table.
            data: Any = frame.to_arrow()
        elif find_spec("pandas"):
            data = frame.to_pandas()
        else:  # pragma: no cover
            data = tuple(frame.iter_rows(named=True, buffer_size=512))

        return cls(
            session.createDataFrame(data),
            version=version,
            implementation=implementation,
            validate_backend_version=True,
        )

    join_asof = not_implemented()
