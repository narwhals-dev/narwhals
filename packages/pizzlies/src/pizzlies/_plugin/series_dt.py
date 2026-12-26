from __future__ import annotations

import re
from calendar import monthrange
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any

from narwhals.compliant import DateTimeNamespace
from pizzlies._plugin._vendored import Interval, SeriesNamespace
from pizzlies._plugin.series import apply_dtype_rules
from pizzlies._plugin.utils import (
    EPOCH_NAIVE,
    MICROSECONDS_PER_UNIT,
    datetime_to_us,
    duration_to_ns,
    first_non_null,
    timedelta_to_us,
    trunc_div,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from narwhals.typing import TimeUnit
    from pizzlies._plugin.series import DictSeries

_NS_PER_MINUTE = 60_000_000_000
_US_PER_DAY = 86_400_000_000
_EPOCH_ORDINAL = EPOCH_NAIVE.toordinal()
_EPOCH_OR_ESCAPE = re.compile("%[%s]")


def _add_months(value: datetime | date, months: int) -> datetime | date:
    month0 = value.month - 1 + months
    year = value.year + month0 // 12
    month = month0 % 12 + 1
    day = min(value.day, monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def _floor_time_of_day(
    every_us: int, *, fallback: Callable[[Any], Any]
) -> Callable[[Any], Any]:
    """`truncate` for an `every` that divides a day, `fallback` for plain dates.

    The epoch is a midnight, so flooring the time of day (in local wall time) gives the
    same result as flooring the time since the epoch, without its arithmetic.
    """

    def fn(value: Any) -> Any:
        if not isinstance(value, datetime):
            return fallback(value)
        us = value.microsecond + 1_000_000 * (
            value.second + 60 * (value.minute + 60 * value.hour)
        )
        # Arithmetic resets `fold`: keep it so both occurrences of an ambiguous
        # wall time stay in distinct buckets.
        return (value - timedelta(microseconds=us % every_us)).replace(fold=value.fold)

    return fn


class DictSeriesDateTimeNamespace(
    SeriesNamespace["DictSeries"], DateTimeNamespace["DictSeries"]
):
    def _unary(self, fn: Callable[[Any], Any]) -> DictSeries:
        return self.with_native(
            [None if value is None else fn(value) for value in self.native]
        )

    def to_string(self, format: str) -> DictSeries:
        if format == "%Y-%m-%d" and isinstance(first_non_null(self.native), date):
            # The (date part's) ISO form, in C and ~5x faster than `strftime`.
            return self._unary(date.isoformat)
        # Polars' parser treats `'%.f'` as `strftime` does `'.%f'`.
        fmt = format.replace("%S%.f", "%S.%f")
        if "%s" not in fmt.replace("%%", ""):
            return self._unary(lambda value: value.strftime(fmt))

        # `strftime`'s `%s` reads the wall clock as local time; Polars counts from the instant.
        def fn(value: date) -> str:
            if isinstance(value, datetime):
                seconds = str(datetime_to_us(value) // 1_000_000)
            else:
                seconds = str((value.toordinal() - _EPOCH_ORDINAL) * 86_400)
            return value.strftime(
                _EPOCH_OR_ESCAPE.sub(lambda m: seconds if m[0] == "%s" else "%%", fmt)
            )

        return self._unary(fn)

    def replace_time_zone(self, time_zone: str | None) -> DictSeries:
        from zoneinfo import ZoneInfo

        tzinfo = ZoneInfo(time_zone) if time_zone is not None else None
        return self._unary(lambda value: value.replace(tzinfo=tzinfo))

    def convert_time_zone(self, time_zone: str) -> DictSeries:
        from zoneinfo import ZoneInfo

        tzinfo = ZoneInfo(time_zone)

        def fn(value: datetime) -> datetime:
            if value.tzinfo is None:
                value = value.replace(tzinfo=UTC)
            return value.astimezone(tzinfo)

        return self._unary(fn)

    def timestamp(self, time_unit: TimeUnit) -> DictSeries:
        dtypes = self.version.dtypes
        dtype = self.compliant.dtype
        # `Unknown`: no non-null values to infer the dtype from, so nothing to convert.
        if not isinstance(dtype, (dtypes.Datetime, dtypes.Date, dtypes.Unknown)):
            msg = "Input should be either of Date or Datetime type."
            raise TypeError(msg)

        def fn(value: Any) -> int:
            us = (
                datetime_to_us(value)
                if isinstance(value, datetime)
                else (value - date(1970, 1, 1)).days * 86_400_000_000
            )
            if time_unit == "ns":
                return us * 1_000
            return trunc_div(us, MICROSECONDS_PER_UNIT[time_unit])

        return self._unary(fn)

    def date(self) -> DictSeries:
        return self._unary(lambda value: value.date())

    def year(self) -> DictSeries:
        return self._unary(lambda value: value.year)

    def month(self) -> DictSeries:
        return self._unary(lambda value: value.month)

    def day(self) -> DictSeries:
        return self._unary(lambda value: value.day)

    def hour(self) -> DictSeries:
        return self._unary(lambda value: value.hour)

    def minute(self) -> DictSeries:
        return self._unary(lambda value: value.minute)

    def second(self) -> DictSeries:
        return self._unary(lambda value: value.second)

    def millisecond(self) -> DictSeries:
        return self._unary(lambda value: value.microsecond // 1_000)

    def microsecond(self) -> DictSeries:
        return self._unary(lambda value: value.microsecond)

    def nanosecond(self) -> DictSeries:
        return self._unary(lambda value: value.microsecond * 1_000)

    def ordinal_day(self) -> DictSeries:
        return self._unary(lambda value: value.timetuple().tm_yday)

    def weekday(self) -> DictSeries:
        return self._unary(lambda value: value.isoweekday())

    def _total(self, ns_per_unit: int) -> DictSeries:
        # Nanoseconds is the base unit so sub-microsecond (`timedelta64[ns]`)
        # inputs survive; `NaT` maps to `None` via `duration_to_ns`.
        def fn(value: Any) -> int | None:
            ns = duration_to_ns(value)
            return None if ns is None else trunc_div(ns, ns_per_unit)

        return self._unary(fn)

    def total_minutes(self) -> DictSeries:
        return self._total(_NS_PER_MINUTE)

    def total_seconds(self) -> DictSeries:
        return self._total(1_000_000_000)

    def total_milliseconds(self) -> DictSeries:
        return self._total(1_000_000)

    def total_microseconds(self) -> DictSeries:
        return self._total(1_000)

    def total_nanoseconds(self) -> DictSeries:
        return self._unary(duration_to_ns)

    def truncate(self, every: str) -> DictSeries:
        interval = Interval.parse(every)
        multiple, unit = interval.multiple, interval.unit

        if unit in {"mo", "q", "y"}:
            months = multiple * {"mo": 1, "q": 3, "y": 12}[unit]

            def fn(value: datetime | date) -> datetime | date:
                total_months = (value.year - 1970) * 12 + value.month - 1
                floored = total_months - total_months % months
                start = value.replace(
                    year=1970 + floored // 12, month=floored % 12 + 1, day=1
                )
                if isinstance(start, datetime):
                    # NOTE: The input's `fold` says nothing about the period start, so reset it.
                    start = start.replace(
                        hour=0, minute=0, second=0, microsecond=0, fold=0
                    )
                    if start.tzinfo is not None:
                        # A local midnight in a DST gap moves to the next valid wall time.
                        return start.astimezone(UTC).astimezone(start.tzinfo)
                return start

            return self._unary(fn)

        if unit == "ns":
            if multiple % 1_000 == 0:
                multiple, unit = multiple // 1_000, "us"
            elif 1_000 % multiple == 0:
                # Microsecond-precision values are already aligned: no-op.
                return self._unary(lambda value: value)
            else:  # pragma: no cover
                msg = "Truncating to 'ns' is not supported for the dict backend."
                raise NotImplementedError(msg)

        every_us = timedelta_to_us(Interval(multiple, unit).to_timedelta())

        def fn_time(value: datetime | date) -> datetime | date:
            if not isinstance(value, datetime):
                us = datetime_to_us(datetime(value.year, value.month, value.day))
                truncated = EPOCH_NAIVE + timedelta(microseconds=us - us % every_us)
                return truncated.date()
            # Truncate in local wall time, like Polars.
            us = datetime_to_us(value.replace(tzinfo=None))
            truncated = EPOCH_NAIVE + timedelta(microseconds=us - us % every_us)
            return truncated.replace(tzinfo=value.tzinfo, fold=value.fold)

        return self._unary(
            fn_time
            if _US_PER_DAY % every_us
            else _floor_time_of_day(every_us, fallback=fn_time)
        )

    def offset_by(self, by: str) -> DictSeries:
        interval = Interval.parse_no_constraints(by)
        multiple, unit = interval.multiple, interval.unit

        if unit in {"mo", "q", "y"}:
            months = multiple * {"mo": 1, "q": 3, "y": 12}[unit]
            return self._unary(lambda value: _add_months(value, months))

        if unit == "ns":
            if multiple % 1_000:  # pragma: no cover
                msg = "Sub-microsecond offsets are not supported for the dict backend."
                raise NotImplementedError(msg)
            delta = timedelta(microseconds=multiple // 1_000)
        else:
            delta = Interval(multiple, unit).to_timedelta()

        return self._unary(lambda value: value + delta)


apply_dtype_rules(DictSeriesDateTimeNamespace, "dt")
