from __future__ import annotations

import re
from typing import TYPE_CHECKING

from narwhals._constants import US_PER_SECOND
from narwhals._duration import PATTERN_INTERVAL_SQL, Interval
from narwhals._spark_like.utils import (
    UNITS_DICT,
    fetch_session_time_zone,
    strptime_to_pyspark_format,
)
from narwhals._sql.expr_dt import SQLExprDateTimeNamesSpace
from narwhals._utils import is_pyspark_pre_4, not_implemented

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlframe.base.column import Column

    from narwhals._spark_like.dataframe import SparkLikeLazyFrame
    from narwhals._spark_like.expr import SparkLikeExpr


# Splits a format into the segments that `_format_segment` handles. The text between
# matches is literal: Spark would read its letters as a pattern.
_FORMAT_SEGMENTS = re.compile(
    r"""
    (                         # capture, so that `split` keeps the directives
        %[GVuf%]              # computed by us, or an escaped `%`
      | %\.f                  # Polars' spelling of `.%f`
      | %-?[^\WGVuf]          # any other directive, such as `%Y`...
        (?:
            [-/:., ]*         # ...with the ones that follow it, if only characters that
            %-?[^\WGVuf]      # Spark prints unchanged separate them: `%Y-%m-%d`
        )*                    # needs a single `date_format` call
    )
    """,
    re.VERBOSE,
)


class SparkLikeExprDateTimeNamespace(SQLExprDateTimeNamesSpace["SparkLikeExpr"]):
    def _weekday(self, expr: Column) -> Column:
        # PySpark's dayofweek returns 1-7 for Sunday-Saturday; shift to 1-7 for
        # Monday-Sunday to match other backends
        return (self.compliant._F.dayofweek(expr) + 5) % 7 + 1

    def _microsecond_of_second(self, expr: Column) -> Column:
        # `%` keeps the sign of the dividend, and `unix_micros` is negative before 1970.
        micros = self.compliant._F.unix_micros(expr) % US_PER_SECOND
        return (micros + US_PER_SECOND) % US_PER_SECOND

    def to_string(self, format: str) -> SparkLikeExpr:
        F = self.compliant._F

        def _to_string(expr: Column) -> Column:
            segments = _FORMAT_SEGMENTS.split(format)
            result = F.concat(
                *(self._format_segment(expr, segment) for segment in segments)
            )
            # Literal text is never null, and `concat` skips nulls on older SQLFrame.
            return F.when(expr.isNotNull(), result)

        return self.compliant._with_elementwise(_to_string)

    def millisecond(self) -> SparkLikeExpr:
        def _millisecond(expr: Column) -> Column:
            return self.compliant._F.floor(self._microsecond_of_second(expr) / 1000)

        return self.compliant._with_elementwise(_millisecond)

    def microsecond(self) -> SparkLikeExpr:
        return self.compliant._with_elementwise(self._microsecond_of_second)

    def nanosecond(self) -> SparkLikeExpr:
        def _nanosecond(expr: Column) -> Column:
            return self._microsecond_of_second(expr) * 1000

        return self.compliant._with_elementwise(_nanosecond)

    def weekday(self) -> SparkLikeExpr:
        return self.compliant._with_elementwise(self._weekday)

    def truncate(self, every: str) -> SparkLikeExpr:
        interval = Interval.parse(every)
        multiple, unit = interval.multiple, interval.unit
        if multiple != 1:
            msg = f"Only multiple 1 is currently supported for Spark-like.\nGot {multiple!s}."
            raise ValueError(msg)
        if unit == "ns":
            msg = "Truncating to nanoseconds is not yet supported for Spark-like."
            raise NotImplementedError(msg)
        format = UNITS_DICT[unit]

        def _truncate(expr: Column) -> Column:
            return self.compliant._F.date_trunc(format, expr)

        return self.compliant._with_elementwise(_truncate)

    def offset_by(self, by: str | SparkLikeExpr) -> SparkLikeExpr:
        if not isinstance(by, str):
            return self._offset_by_expr(by)
        interval = Interval.parse_no_constraints(by)
        multiple, unit = interval.multiple, interval.unit
        if unit == "ns":  # pragma: no cover
            msg = "Offsetting by nanoseconds is not yet supported for Spark-like."
            raise NotImplementedError(msg)

        F = self.compliant._F

        def _offset_by(expr: Column) -> Column:
            if is_pyspark_pre_4(self.compliant._implementation):  # pragma: no cover
                # timestamp_add was added in PySpark 4.0
                if unit == "q":
                    return expr + F.expr(f"INTERVAL {multiple * 3} MONTHS")
                return expr + F.expr(f"INTERVAL {multiple} {UNITS_DICT[unit].upper()}")
            # https://github.com/eakmanrq/sqlframe/issues/441
            return F.timestamp_add(  # pyright: ignore[reportAttributeAccessIssue]
                UNITS_DICT[unit], F.lit(multiple), expr
            )

        return self.compliant._with_elementwise(_offset_by)

    def _offset_by_expr(self, by: SparkLikeExpr) -> SparkLikeExpr:
        if is_pyspark_pre_4(self.compliant._implementation):  # pragma: no cover
            msg = "`dt.offset_by` with an expression requires PySpark 4.0 or later."
            raise NotImplementedError(msg)
        F = self.compliant._F

        def _offset_by(expr: Column, by: Column) -> Column:
            multiple = F.nullif(
                F.regexp_extract(by, PATTERN_INTERVAL_SQL, 1), F.lit("")
            ).cast("bigint")
            unit = F.regexp_extract(by, PATTERN_INTERVAL_SQL, 2)

            def add(unit_: str) -> Column:
                return F.timestamp_add(UNITS_DICT[unit_], multiple, expr)  # pyright: ignore[reportAttributeAccessIssue]

            first, *rest = (u for u in UNITS_DICT if u != "ns")
            result = F.when(unit == first, add(first))
            for unit_ in rest:
                result = result.when(unit == unit_, add(unit_))
            return result

        return self.compliant._with_elementwise(_offset_by, expression_args={"by": by})

    def _no_op_time_zone(self, time_zone: str) -> SparkLikeExpr:  # pragma: no cover
        def func(df: SparkLikeLazyFrame) -> Sequence[Column]:
            native_series_list = self.compliant(df)
            conn_time_zone = fetch_session_time_zone(df.native.sparkSession)
            if conn_time_zone != time_zone:
                msg = (
                    "PySpark stores the time zone in the session, rather than in the "
                    f"data type, so changing the timezone to anything other than {conn_time_zone} "
                    " (the current session time zone) is not supported."
                )
                raise NotImplementedError(msg)
            return native_series_list

        return self.compliant.__class__(
            func,
            evaluate_output_names=self.compliant._evaluate_output_names,
            alias_output_names=self.compliant._alias_output_names,
            version=self.compliant._version,
            implementation=self.compliant._implementation,
        )

    def convert_time_zone(self, time_zone: str) -> SparkLikeExpr:  # pragma: no cover
        return self._no_op_time_zone(time_zone)

    def replace_time_zone(
        self, time_zone: str | None
    ) -> SparkLikeExpr:  # pragma: no cover
        if time_zone is None:
            return self.compliant._with_elementwise(
                lambda expr: expr.cast("timestamp_ntz")
            )
        return self._no_op_time_zone(time_zone)

    def _iso_year(self, expr: Column) -> Column:
        # Move week 1 forward 25 days and week 53 back 27 days, so that every date lands in
        # the calendar year equal to its ISO year. `date_trunc("week")` is not an option: on
        # Snowflake it depends on the session's first day of the week.
        F = self.compliant._F
        return F.date_format(F.date_add(expr, 26 - F.weekofyear(expr)), "yyyy")

    def _format_segment(self, expr: Column, segment: str) -> Column:  # noqa: PLR0911
        """Format one segment of a format string split by `_FORMAT_SEGMENTS`."""
        F = self.compliant._F

        if segment == "%G":
            return self._iso_year(expr)
        if segment == "%V":
            return F.lpad(F.weekofyear(expr).cast("string"), 2, "0")
        if segment == "%u":
            return self._weekday(expr).cast("string")
        if segment == "%f":
            return F.lpad(self._microsecond_of_second(expr).cast("string"), 6, "0")
        if segment == "%.f":
            return F.concat(F.lit("."), self._format_segment(expr, "%f"))
        if segment == "%%":
            return F.lit("%")
        if segment.startswith("%"):
            return F.date_format(expr, strptime_to_pyspark_format(segment))
        return F.lit(segment)

    timestamp = not_implemented()
    total_seconds = not_implemented()
    total_minutes = not_implemented()
    total_milliseconds = not_implemented()
    total_microseconds = not_implemented()
    total_nanoseconds = not_implemented()
