from __future__ import annotations

import re
from typing import TYPE_CHECKING

from narwhals._constants import US_PER_SECOND
from narwhals._duration import Interval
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


# Matches an ISO directive, an escaped `%`, or a run of other directives joined by
# characters that Spark prints unchanged. Letters outside a match are plain text, which
# Spark would read as pattern letters.
_FORMAT_DIRECTIVES = re.compile(r"(%[GVu%]|%[-.]?[^\WGVu](?:[-/:., ]*%[-.]?[^\WGVu])*)")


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
            base_format, fraction = self._format_microseconds(expr, format)
            segments = _FORMAT_DIRECTIVES.split(base_format)
            result = F.concat(
                *(self._format_segment(expr, s) for s in segments), *fraction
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

    def offset_by(self, by: str) -> SparkLikeExpr:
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
        # Week 1 moves 25 days forward and week 53 moves 27 days back, so dates near
        # 1 January land inside their ISO year. `date_trunc("week")` would depend on the
        # session's first day of the week in Snowflake.
        F = self.compliant._F
        return F.date_format(F.date_add(expr, 26 - F.weekofyear(expr)), "yyyy")

    def _format_segment(self, expr: Column, segment: str) -> Column:
        """Format one segment of a format string split by `_FORMAT_DIRECTIVES`."""
        F = self.compliant._F

        if segment == "%G":
            return self._iso_year(expr)
        if segment == "%V":
            return F.lpad(F.weekofyear(expr).cast("string"), 2, "0")
        if segment == "%u":
            return self._weekday(expr).cast("string")
        if segment == "%%":
            return F.lit("%")
        if segment.startswith("%"):
            return F.date_format(expr, strptime_to_pyspark_format(segment))
        return F.lit(segment)

    def _format_microseconds(
        self, expr: Column, format: str
    ) -> tuple[str, tuple[Column, ...]]:
        """Format microseconds if present in format, else it's a no-op."""
        F = self.compliant._F

        suffix: tuple[Column, ...]
        if format.endswith((".%f", "%.f")):
            micros = self._microsecond_of_second(expr)
            micros_str = F.lpad(micros.cast("string"), 6, "0")
            suffix = (F.lit("."), micros_str)
            format_ = re.sub(r"(.%|%.)f$", "", format)
            return format_, suffix

        return format, ()

    timestamp = not_implemented()
    total_seconds = not_implemented()
    total_minutes = not_implemented()
    total_milliseconds = not_implemented()
    total_microseconds = not_implemented()
    total_nanoseconds = not_implemented()
