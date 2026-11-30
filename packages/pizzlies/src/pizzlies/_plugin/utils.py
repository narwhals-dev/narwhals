from __future__ import annotations

import decimal
import enum
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta, timezone
from functools import cache, lru_cache, partial
from itertools import islice, repeat
from operator import itemgetter
from typing import TYPE_CHECKING, Any, cast

from narwhals.dependencies import get_numpy
from narwhals.exceptions import ComputeError, InvalidOperationError, ShapeError
from narwhals.utils import Version
from pizzlies._plugin._vendored import (
    DATE_FORMATS,
    FULL_RE,
    TIME_FORMATS,
    check_column_names_are_unique,
    isinstance_or_issubclass,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from narwhals.dtypes import DType
    from narwhals.typing import IntoDType, TimeUnit
    from pizzlies._plugin.typing import DictFrame, NativeSeries

__all__ = [
    "asof_excluded_right",
    "binary_op",
    "cast_values",
    "csv_to_native",
    "dtypes_compatible",
    "first_non_null",
    "floats_if_mixed",
    "infer_dtype",
    "is_native_column",
    "is_native_frame",
    "key_originals",
    "narwhals_to_native_dtype",
    "native_to_narwhals_dtype",
    "non_null",
    "parse_datetime_format",
    "parse_time_format",
    "promote_decimal_mix",
    "sort_with_nulls",
    "to_str",
    "trunc_div",
]

INFER_SAMPLE_SIZE = 5
"""How many non-null values are inspected when inferring a column's dtype."""

INFER_SCHEMA_LENGTH = 100
"""How many rows are inspected when inferring a frame's schema, as in Polars."""

EPOCH_DATE = date(1970, 1, 1)
EPOCH_NAIVE = datetime(1970, 1, 1)
EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)

MICROSECONDS_PER_UNIT: Mapping[str, int] = {"s": 1_000_000, "ms": 1_000, "us": 1}


def is_native_column(obj: Any) -> bool:
    """A native column is any non-string sequence, `None` marks a null."""
    return isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))


def dtypes_compatible(left: DType, right: DType, version: Version) -> bool:
    """Whether columns of these (inferred) dtypes may be combined, e.g. concatenated.

    Inferred from values, an empty or all-null column's dtype is `Unknown`, which
    is compatible with anything, as are e.g. `List(Unknown)` and `List(Int64)`.
    """
    dtypes = version.dtypes
    if left == right or dtypes.Unknown in {left.base_type(), right.base_type()}:
        return True
    if isinstance(left, (dtypes.List, dtypes.Array)) and isinstance(right, type(left)):
        return dtypes_compatible(left.inner, right.inner, version)  # type: ignore[arg-type]
    if isinstance(left, dtypes.Struct) and isinstance(right, dtypes.Struct):
        return [f.name for f in left.fields] == [f.name for f in right.fields] and all(
            dtypes_compatible(a.dtype, b.dtype, version)  # type: ignore[arg-type]
            for a, b in zip(left.fields, right.fields, strict=True)
        )
    return False


def asof_excluded_right(
    left_on: str, right_on: str, by_right: Sequence[str] | None
) -> set[str]:
    """The right columns `join_asof` leaves out, as Polars does."""
    return {*(by_right or ()), *((right_on,) if right_on == left_on else ())}


def is_native_frame(obj: Any) -> bool:
    return isinstance(obj, dict) and all(
        isinstance(name, str) and is_native_column(column) for name, column in obj.items()
    )


def trunc_div(numerator: int, denominator: int) -> int:
    """Integer division truncating toward zero (like Polars temporal downscaling)."""
    quotient, remainder = divmod(numerator, denominator)
    if quotient < 0 and remainder:
        return quotient + 1
    return quotient


# NOTE: `bool` before `int`, `datetime` before `date` (subclass relationships).
_PY_TYPE_TO_DTYPE_NAME: tuple[tuple[type[Any], str], ...] = (
    (bool, "Boolean"),
    (int, "Int64"),
    (float, "Float64"),
    (str, "String"),
    (datetime, "Datetime"),
    (date, "Date"),
    (time, "Time"),
    (timedelta, "Duration"),
    (bytes, "Binary"),
)


def native_to_narwhals_dtype(native_dtype: type[Any], version: Version) -> DType:
    """Map a native (Python) type to a Narwhals dtype.

    Parametric information that only exists on *values* (`Struct` fields, `List`
    inner type, `Datetime` time zone) is handled by `infer_dtype`; this mapping
    covers everything recoverable from the type object alone.
    """
    dtypes = version.dtypes
    if issubclass(native_dtype, enum.Enum):
        # NOTE: before everything else: e.g. `enum.IntEnum` is a subclass of `int`.
        if version is Version.V1:
            return dtypes.Enum()  # type: ignore[call-arg]
        return dtypes.Enum(native_dtype)
    if issubclass(native_dtype, decimal.Decimal):
        # Casting creates a dynamic subclass carrying precision/scale (see
        # `_decimal_caster`); a plain `decimal.Decimal` gets the defaults.
        return dtypes.Decimal(
            getattr(native_dtype, "_nw_precision", None),
            getattr(native_dtype, "_nw_scale", 0),
        )
    for py_type, dtype_name in _PY_TYPE_TO_DTYPE_NAME:
        if issubclass(native_dtype, py_type):
            return getattr(dtypes, dtype_name)()
    # Unrecognized Python types are still valid *values* (e.g. arbitrary user
    # classes), which every backend reports as Object. `Unknown` is reserved
    # for columns where no type information exists at all (empty/all-null) or
    # where the sampled values disagree (`infer_dtype`).
    return dtypes.Object()


def _dtype_of_value(value: Any, version: Version) -> DType:
    dtypes = version.dtypes
    if isinstance(value, datetime):
        time_zone = str(value.tzinfo) if value.tzinfo is not None else None
        return dtypes.Datetime("us", time_zone)
    if isinstance(value, decimal.Decimal):
        if hasattr(type(value), "_nw_scale"):
            # Cast-created subclass: precision/scale live on the type.
            return native_to_narwhals_dtype(type(value), version)
        # A plain `decimal.Decimal` only carries its scale on the value (the
        # exponent).
        exponent = value.as_tuple().exponent
        scale = -exponent if isinstance(exponent, int) and exponent < 0 else 0
        return dtypes.Decimal(None, scale)
    if isinstance(value, Mapping):
        return dtypes.Struct(
            {
                name: dtypes.Unknown()
                if field is None
                else _dtype_of_value(field, version)
                for name, field in value.items()
            }
        )
    if is_native_column(value):
        return dtypes.List(infer_dtype(value, version))
    return native_to_narwhals_dtype(type(value), version)


def infer_dtype(
    values: Iterable[Any], version: Version, *, max_rows: int | None = None
) -> DType:
    """Infer the Narwhals dtype from the first `INFER_SAMPLE_SIZE` non-null values.

    Only the first `max_rows` values are inspected, if given: without non-null values
    among them, the dtype is `Unknown`. Mixed `Int64`/`Float64` samples promote to
    `Float64`; any other mixture is reported as `Unknown`.
    """
    dtypes = version.dtypes
    if max_rows is not None:
        values = islice(values, max_rows)
    non_null = (value for value in values if value is not None)
    first = next(non_null, None)
    if first is None:
        return dtypes.Unknown()
    if isinstance(first, Mapping) or is_native_column(first):
        # TODO(FBruzzesi): Mixed types in nested types are not parsed properly,
        # so infer nested dtypes from the first non-null element only.
        return _dtype_of_value(first, version)

    found: list[DType] = [_dtype_of_value(first, version)]
    for value in islice(non_null, INFER_SAMPLE_SIZE - 1):
        if (dtype := _dtype_of_value(value, version)) not in found:
            found.append(dtype)

    if len(found) == 1:
        return found[0]
    if all(dtype == dtypes.Int64() or dtype == dtypes.Float64() for dtype in found):
        return dtypes.Float64()
    decimals = [dtype for dtype in found if isinstance(dtype, dtypes.Decimal)]
    if len(decimals) == len(found):
        # Mixed scales (e.g. plain `Decimal("1.5")` and `Decimal("2.25")`)
        # promote to the widest, like Polars.
        return dtypes.Decimal(
            max(dtype.precision for dtype in decimals),
            max(dtype.scale for dtype in decimals),
        )
    return dtypes.Unknown()


def _as_instance(dtype: IntoDType) -> DType:
    return dtype() if isinstance(dtype, type) else dtype


@lru_cache(maxsize=4)
def _nw_to_py_types(version: Version) -> Mapping[type[DType], type[Any]]:
    dtypes = version.dtypes
    return {
        dtypes.String: str,
        dtypes.Categorical: str,
        dtypes.Boolean: bool,
        dtypes.Datetime: datetime,
        dtypes.Date: date,
        dtypes.Time: time,
        dtypes.Duration: timedelta,
        dtypes.Binary: bytes,
        dtypes.Struct: dict,
        dtypes.List: list,
        dtypes.Decimal: decimal.Decimal,
    }


def _enum_categories(dtype: Any, version: Version) -> tuple[str, ...]:
    """Validate an `Enum` cast target (instance or bare class) and return its categories.

    Mirrors the checks every narwhals backend performs before touching the
    dtype: `stable.v1` has no parametrized `Enum`, and the bare `Enum` class
    carries no categories to cast to.
    """
    if version is Version.V1:
        msg = "Converting to Enum is not supported in narwhals.stable.v1"
        raise NotImplementedError(msg)
    if isinstance(dtype, type):
        # ValueError (not TypeError) to match the message every other backend
        # raises for a bare `Enum` cast target.
        msg = "Can not cast / initialize Enum without categories present"
        raise ValueError(msg)  # noqa: TRY004
    return dtype.categories


def narwhals_to_native_dtype(dtype: IntoDType, version: Version) -> type[Any]:
    """Map a Narwhals dtype to the native (Python) type used to represent it."""
    dtypes = version.dtypes
    if isinstance_or_issubclass(dtype, dtypes.Enum):
        return _enum_class(_enum_categories(dtype, version))
    dtype = _as_instance(dtype)
    if py_type := _nw_to_py_types(version).get(dtype.base_type()):
        return py_type
    if dtype.is_integer():
        return int
    if dtype.is_float():
        return float
    msg = f"Converting to {dtype} dtype is not supported for the dict backend."
    raise NotImplementedError(msg)


def datetime_to_us(value: datetime, /) -> int:
    """Exact microseconds since epoch (no float round-tripping)."""
    delta = value - (EPOCH_UTC if value.tzinfo is not None else EPOCH_NAIVE)
    return timedelta_to_us(delta)


def timedelta_to_us(value: timedelta, /) -> int:
    return (value.days * 86_400 + value.seconds) * 1_000_000 + value.microseconds


def duration_to_ns(value: Any, /) -> int | None:
    """Whole nanoseconds for a duration value, or `None` for a missing value.

    Handles both Python `datetime.timedelta` (microsecond resolution) and
    `numpy.timedelta64`: sub-microsecond durations reach this backend as the
    latter, since `list(np.array(..., "timedelta64[ns]"))` yields
    `numpy.timedelta64` scalars that a `timedelta` cannot represent. `NaT`
    (numpy's missing-value marker) maps to `None`.
    """
    if isinstance(value, timedelta):
        return timedelta_to_us(value) * 1_000
    if (np := get_numpy()) is not None:
        return (
            None
            if np.isnat(value)
            else int(value.astype("timedelta64[ns]").astype("int64"))
        )
    return None


def _to_int(value: Any) -> int:
    if isinstance(value, (date, time, timedelta)):
        msg = "Casting temporal values to numeric dtypes is not supported for the dict backend."
        raise InvalidOperationError(msg)
    try:
        return int(value)
    except (ValueError, OverflowError) as exc:  # e.g. NaN, inf, or "x"
        msg = f"Conversion of {value!r} to an integer failed."
        raise InvalidOperationError(msg) from exc


def _bounded_int_caster(bits: int, *, signed: bool) -> Callable[[Any], int]:
    low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1)) if signed else (0, 2**bits)

    def caster(value: Any) -> int:
        if not low <= (result := _to_int(value)) < high:
            name = f"{'Int' if signed else 'UInt'}{bits}"
            msg = f"Conversion of {value!r} to {name} failed: it's out of range."
            raise InvalidOperationError(msg)
        return result

    return caster


def _int_caster(dtype: DType) -> Callable[[Any], int]:
    bits = int(re.sub(r"\D", "", type(dtype).__name__))
    return _bounded_int_caster(bits, signed=dtype.is_signed_integer())


def _to_bool(value: Any) -> bool:
    if isinstance(value, (str, bytes, list, tuple, dict)):
        msg = f"Casting {type(value).__name__!r} values to Boolean is not supported."
        raise InvalidOperationError(msg)
    return bool(value)


def to_str(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, dict)):
        msg = f"Casting {type(value).__name__!r} values to String is not supported."
        raise InvalidOperationError(msg)
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, enum.Enum):
        return str(value.value)
    return str(value)


def _int_to_us(value: int, time_unit: TimeUnit) -> int:
    """Whole microseconds for an integer timestamp/duration expressed in `time_unit`.

    Nanoseconds truncate toward zero, like Polars' temporal downscaling.
    """
    if time_unit == "ns":
        return trunc_div(value, 1_000)
    return value * MICROSECONDS_PER_UNIT[time_unit]


def _coerce_to_datetime(value: Any, time_unit: TimeUnit, dtype: DType) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, int):
        return EPOCH_NAIVE + timedelta(microseconds=_int_to_us(value, time_unit))
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError as exc:
            msg = f"Conversion from `str` value {value!r} to `datetime` failed."
            raise InvalidOperationError(msg) from exc
    msg = f"Casting {type(value).__name__!r} values to {dtype} is not supported."
    raise InvalidOperationError(msg)


def _truncate_to_unit(value: datetime, time_unit: TimeUnit) -> datetime:
    if time_unit == "s":
        return value.replace(microsecond=0)
    if time_unit == "ms":
        factor = MICROSECONDS_PER_UNIT["ms"]
        return value.replace(microsecond=value.microsecond // factor * factor)
    return value


def _datetime_caster(
    time_unit: TimeUnit, time_zone: str | None, dtype: DType
) -> Callable[[Any], datetime]:
    from zoneinfo import ZoneInfo

    target_tz = ZoneInfo(time_zone) if time_zone is not None else None

    def caster(value: Any) -> datetime:
        result = _coerce_to_datetime(value, time_unit, dtype)
        # Physical values are UTC-based: attaching/removing a time zone converts.
        if target_tz is not None:
            result = (
                result.replace(tzinfo=timezone.utc).astimezone(target_tz)
                if result.tzinfo is None
                else result.astimezone(target_tz)
            )
        elif result.tzinfo is not None:
            result = result.astimezone(timezone.utc).replace(tzinfo=None)
        return _truncate_to_unit(result, time_unit)

    return caster


def _duration_caster(time_unit: TimeUnit, dtype: DType) -> Callable[[Any], timedelta]:
    # `ns` is finer than the stored microseconds: nothing to truncate.
    us_per_unit = MICROSECONDS_PER_UNIT.get(time_unit, 1)

    def caster(value: Any) -> timedelta:
        if isinstance(value, timedelta):
            us = trunc_div(timedelta_to_us(value), us_per_unit) * us_per_unit
            return timedelta(microseconds=us)
        if isinstance(value, int):
            return timedelta(microseconds=_int_to_us(value, time_unit))
        msg = f"Casting {type(value).__name__!r} values to {dtype} is not supported."
        raise InvalidOperationError(msg)

    return caster


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, int):
        return EPOCH_DATE + timedelta(days=value)
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            msg = f"Conversion from `str` value {value!r} to `date` failed."
            raise InvalidOperationError(msg) from exc
    msg = f"Casting {type(value).__name__!r} values to Date is not supported."
    raise InvalidOperationError(msg)


def _to_time(value: Any) -> time:
    if isinstance(value, datetime):
        return value.time()
    if isinstance(value, time):
        return value
    if isinstance(value, int):  # nanoseconds since midnight
        microseconds, _ = divmod(value, 1_000)
        return (EPOCH_NAIVE + timedelta(microseconds=microseconds)).time()
    msg = f"Casting {type(value).__name__!r} values to Time is not supported."
    raise InvalidOperationError(msg)


def _to_binary(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode()
    msg = f"Casting {type(value).__name__!r} values to Binary is not supported."
    raise InvalidOperationError(msg)


@cache
def _enum_class(categories: tuple[str, ...]) -> type[enum.Enum]:
    """Build (and memoize) the dynamic Enum class backing a set of categories.

    Memoization is load-bearing: `enum.Enum` members compare by identity within
    a single class, so two independent `cast(Enum([...]))` calls must resolve to
    the *same* class or their members would never compare equal. Polars treats
    equal-category Enums as equal, and caching reproduces that. The cache is
    unbounded so that evicting a class can't split equal values across two classes.
    """
    msg = (
        f"pizzlies can't represent the Enum categories {list(categories)}: some "
        "aren't valid member names for Python's `enum`."
    )
    try:
        enum_class = cast(
            "type[enum.Enum]",
            enum.Enum("Enum", {category: category for category in categories}),
        )
    except (ValueError, TypeError) as exc:
        raise InvalidOperationError(msg) from exc
    if len(enum_class) != len(categories):
        raise InvalidOperationError(msg)
    return enum_class


def _enum_caster(categories: tuple[str, ...]) -> Callable[[Any], enum.Enum]:
    member_by_value = _enum_class(categories)

    def caster(value: Any) -> enum.Enum:
        raw = value.value if isinstance(value, enum.Enum) else value
        try:
            return member_by_value(raw)
        except ValueError as exc:
            msg = f"Value {raw!r} is not in the Enum categories: {list(categories)}."
            raise InvalidOperationError(msg) from exc

    return caster


def _decimal_caster(precision: int, scale: int) -> Callable[[Any], decimal.Decimal]:
    """Build a caster producing native values for `Decimal(precision, scale)`.

    A plain `decimal.Decimal` exposes its scale (the negated exponent) but
    nothing resembling the column's declared precision, so `cast(Decimal(10, 2))`
    could never round-trip back out of `collect_schema`.

    The caster therefore mints a dynamic `decimal.Decimal` subclass with
    `_nw_precision`/`_nw_scale` class attributes.

    Instances behave like any `decimal.Decimal`: arithmetic returns plain `Decimal`.

    Casting rules:

    - Floats go through `str()` first: `Decimal(1.1)` would materialize the full
        binary expansion (`1.100000000000000088...`), not the literal the user sees.
    - Values are quantized to `scale` fractional digits in a context capped at `precision`
        significant digits, so a value that does not fit the requested type raises
        `InvalidOperationError` instead of silently keeping extra digits.
    """
    decimal_cls: type[decimal.Decimal] = type(
        "Decimal", (decimal.Decimal,), {"_nw_precision": precision, "_nw_scale": scale}
    )
    quantum = decimal.Decimal(1).scaleb(-scale)
    context = decimal.Context(prec=precision)

    def caster(value: Any) -> decimal.Decimal:
        try:
            result = decimal.Decimal(str(value) if isinstance(value, float) else value)
            return decimal_cls(result.quantize(quantum, context=context))
        except (decimal.InvalidOperation, ValueError, TypeError) as exc:
            msg = f"Casting {value!r} to Decimal(precision={precision}, scale={scale}) failed."
            raise InvalidOperationError(msg) from exc

    return caster


def _struct_caster(
    fields: Mapping[str, IntoDType], version: Version
) -> Callable[[Any], dict[str, Any]]:
    casters = {name: _caster_for(dtype, version) for name, dtype in fields.items()}

    def caster(value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            msg = f"Casting {type(value).__name__!r} values to Struct is not supported."
            raise InvalidOperationError(msg)
        return {
            name: None if (field := value.get(name)) is None else field_caster(field)
            for name, field_caster in casters.items()
        }

    return caster


def _sequence_caster(dtype: DType, version: Version) -> Callable[[Any], list[Any]]:
    """Build a caster for `List` or (fixed-size) `Array`.

    Both are stored as plain lists (indistinguishable from each other once
    inference runs). `Array` additionally validates the declared size on cast,
    matching Polars; `List` accepts any length.
    """
    inner_caster = _caster_for(dtype.inner, version)  # type: ignore[attr-defined]

    def cast_inner(value: Any) -> list[Any]:
        return [None if element is None else inner_caster(element) for element in value]

    if not isinstance(dtype, version.dtypes.Array):
        return cast_inner
    size = dtype.size

    def caster(value: Any) -> list[Any]:
        result = cast_inner(value)
        if len(result) != size:
            msg = f"Cannot cast value of length {len(result)} to {dtype}."
            raise ShapeError(msg)
        return result

    return caster


@lru_cache(maxsize=4)
def _simple_casters(version: Version) -> Mapping[type[DType], Callable[[Any], Any]]:
    dtypes = version.dtypes
    # NOTE: Categorical is represented as plain strings; the dtype itself
    # cannot round-trip since inference is value-based.
    return {
        dtypes.String: to_str,
        dtypes.Categorical: to_str,
        dtypes.Boolean: _to_bool,
        dtypes.Date: _to_date,
        dtypes.Time: _to_time,
        dtypes.Binary: _to_binary,
    }


def _caster_for(dtype: IntoDType, version: Version) -> Callable[[Any], Any]:
    dtypes = version.dtypes
    if isinstance_or_issubclass(dtype, dtypes.Enum):
        # Before `_as_instance`: the bare `Enum` class cannot be instantiated
        # without categories, and must raise the shared narwhals messages.
        return _enum_caster(_enum_categories(dtype, version))
    dtype = _as_instance(dtype)
    if caster := _simple_casters(version).get(dtype.base_type()):
        return caster
    if dtype.is_integer():
        return _int_caster(dtype)
    if dtype.is_float():
        return float
    if isinstance(dtype, dtypes.Decimal):
        return _decimal_caster(dtype.precision, dtype.scale)
    if isinstance(dtype, dtypes.Datetime):
        return _datetime_caster(dtype.time_unit, dtype.time_zone, dtype)
    if isinstance(dtype, dtypes.Duration):
        return _duration_caster(dtype.time_unit, dtype)
    if isinstance(dtype, dtypes.Struct):
        return _struct_caster(dict(iter(dtype)), version)
    if isinstance(dtype, (dtypes.List, dtypes.Array)):
        return _sequence_caster(dtype, version)
    msg = f"`cast` to {dtype} is not supported for the dict backend."
    raise NotImplementedError(msg)


# Casters that leave values already of this exact type unchanged.
_NO_OP_TYPE: Mapping[Callable[[Any], Any], type] = {
    to_str: str,
    _to_int: int,
    float: float,
    _to_bool: bool,
}
_PLAIN_STR_TYPES = frozenset({int, float, str})


def cast_values(values: Sequence[Any], dtype: IntoDType, version: Version) -> list[Any]:
    """Cast values elementwise to `dtype`'s native representation, propagating nulls."""
    caster = _caster_for(dtype, version)
    target = _NO_OP_TYPE.get(caster)
    first = type(first_non_null(values))
    # The full type scan pays off only if the first value hints at a shortcut.
    if target is first or (caster is to_str and first in _PLAIN_STR_TYPES):
        types = set(map(type, values)) - {type(None)}
        if types <= {target}:
            # Nothing to convert: share the column, as no operation mutates it in place.
            return values if isinstance(values, list) else list(values)
        if caster is to_str and types <= _PLAIN_STR_TYPES:
            # `to_str` reduces to `str` for these types: skip its checks per value.
            caster = str
    if None not in values:
        return list(map(caster, values))
    return [None if value is None else caster(value) for value in values]


def non_null(values: Iterable[Any]) -> list[Any]:
    return [value for value in values if value is not None]


def sort_with_nulls(
    values: Sequence[Any], *, descending: bool, nulls_last: bool
) -> list[Any]:
    """Sort the non-null values, keeping the nulls together at one end."""
    result = non_null(values)
    result.sort(key=nan_last_key(result), reverse=descending)
    if n_nulls := len(values) - len(result):
        nulls = [None] * n_nulls
        if not nulls_last:
            nulls += result
            return nulls
        result += nulls
    return result


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def nan_last(value: Any) -> tuple[bool, Any]:
    """Sort key placing NaN after every other value, as Polars does.

    Python's sort order is undefined with NaN, as every comparison with it is False.
    """
    return (_is_nan(value), value)


def has_nan(values: Iterable[Any]) -> bool:
    # All in C: only floats reach `math.isnan`, with no Python call per value.
    return any(map(math.isnan, filter(float.__instancecheck__, values)))


def _field_order(value: Any) -> Any:
    """The struct field names in `value`, nested, as dtype inference finds them.

    A struct's fields are ordered as in the first non-null record (see
    `infer_dtype`), so records whose keys are in another order compare by them.
    """
    if isinstance(value, dict):
        return {name: _field_order(field) for name, field in value.items()}
    if isinstance(value, list):
        return [_field_order(first_non_null(value))]
    return None


def _nested_sort_key(value: Any, order: Any) -> tuple[Any, ...]:
    """Sort key for lists and structs, which may hold nulls: nulls first, NaN last."""
    if value is None:
        return (0,)
    if isinstance(value, list):
        inner = order[0] if isinstance(order, list) else None
        return (1, tuple(_nested_sort_key(item, inner) for item in value))
    if isinstance(value, dict):
        fields = order if isinstance(order, dict) else dict.fromkeys(value)
        return (
            1,
            tuple(_nested_sort_key(value.get(name), sub) for name, sub in fields.items()),
        )
    return (2,) if _is_nan(value) else (1, value)


def nan_last_key(values: Sequence[Any]) -> Callable[[Any], Any] | None:
    """A sort key for non-null `values`, ordering them as Polars does.

    `nan_last` if they hold a NaN, one for lists and structs, else no key at all (a
    faster, plain sort).
    """
    if isinstance(first := first_non_null(values), (list, dict)):
        return partial(_nested_sort_key, order=_field_order(first))
    return nan_last if has_nan(values) else None


NAN = float("nan")


def _hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(map(_hashable, value))
    if isinstance(value, dict):
        # Sorted by name: structs with the same fields in another order are equal.
        items = sorted(value.items(), key=itemgetter(0))
        return tuple((key, _hashable(item)) for key, item in items)
    return NAN if _is_nan(value) else value


def canonical_nans(values: Sequence[Any]) -> Sequence[Any]:
    """`values` with every NaN replaced by the same `NAN` object, for use as hash keys.

    NaN hashes by identity, and dicts and sets only find a NaN key by identity, so
    separate NaN objects are distinct keys. Polars treats all NaNs as equal. Lists
    and structs, which can't be hashed, become tuples: callers which output keys
    must map them back to the original values (see `key_originals`).
    """
    if isinstance(first_non_null(values), (list, dict)):
        return [None if value is None else _hashable(value) for value in values]
    if not has_nan(values):
        return values
    return [NAN if _is_nan(value) else value for value in values]


def key_originals(values: Sequence[Any], keys: Sequence[Any]) -> dict[Any, Any]:
    """Each of `canonical_nans(values)`' keys, mapped to its first original value."""
    originals: dict[Any, Any] = {}
    for key, value in zip(keys, values, strict=True):
        originals.setdefault(key, value)
    return originals


def skip_nan(values: list[Any]) -> list[Any]:
    """`values` without NaN, unless they're all NaN: Polars' `min`/`max` skip NaN."""
    if not has_nan(values):
        return values
    return [value for value in values if not _is_nan(value)] or values[:1]


def nan_last_column(values: Sequence[Any]) -> Sequence[Any]:
    """A column's sort keys: `values` mapped through `nan_last_key`, if they need one."""
    if (key := nan_last_key(values)) is None:
        return values
    return [None if value is None else key(value) for value in values]


def first_non_null(values: Iterable[Any]) -> Any:
    return next((value for value in values if value is not None), None)


def floats_if_mixed(
    values: list[Any], dtypes: Iterable[DType], version: Version
) -> list[Any]:
    """`values`, with ints as floats if `dtypes` (the operands') mix Int64 and Float64.

    The result's dtype is then `Float64` (see `pizzlies._plugin.schema.supertype`), so
    its values must be floats, even those taken from the integer operand.
    """
    found = set(dtypes)
    if version.dtypes.Int64() not in found or version.dtypes.Float64() not in found:
        return values
    return [float(value) if type(value) is int else value for value in values]


def _to_float_column(values: Iterable[Any]) -> list[Any]:
    return [None if value is None else float(value) for value in values]


def promote_decimal_mix(
    left: NativeSeries, right: Any, *, is_scalar: bool
) -> tuple[NativeSeries, Any]:
    """Promote the `Decimal` side of a `Decimal`/`float` operand mix to float.

    Python raises TypeError on `Decimal + float` arithmetic, whereas dataframe
    backends type-promote mixed decimal/float operations to a float supertype
    (Polars resolves `Decimal`/`Float64` to `Float64`).

    Promoting comparisons too is deliberate and also matches the supertype
    behavior: natively `Decimal("0.1") == 0.1` is `False` in Python, while
    both operands as floats compare equal.

    Since values carry the schema in this backend, the column's dtype is read
    off its first non-null value, and the conversion happens once per column
    up front, keeping the elementwise loop in `binary_op` promotion-free.
    """
    left_sample = first_non_null(left)
    right_sample = right if is_scalar else first_non_null(right)
    if isinstance(left_sample, decimal.Decimal) and isinstance(right_sample, float):
        left = _to_float_column(left)
    elif isinstance(right_sample, decimal.Decimal) and isinstance(left_sample, float):
        right = float(right) if is_scalar else _to_float_column(right)
    return left, right


def kleene_and(lhs: Any, rhs: Any) -> bool | None:
    """Three-valued logical AND, treating `None` as the unknown truth value."""
    if lhs is False or rhs is False:
        return False
    if lhs is None or rhs is None:
        return None
    return True


def kleene_or(lhs: Any, rhs: Any) -> bool | None:
    """Three-valued logical OR, treating `None` as the unknown truth value."""
    if lhs is True or rhs is True:
        return True
    if lhs is None or rhs is None:
        return None
    return False


def binary_op(
    op: Callable[[Any, Any], Any],
    left: NativeSeries,
    right: Any,
    *,
    is_scalar: bool,
    propagate_null: bool = True,
    reflected: bool = False,
) -> list[Any]:
    """Elementwise binary operation, `op(left, right)`, or `op(right, left)` if `reflected`.

    By default any `None` (null) operand yields `None` without calling `op`.
    Pass `propagate_null=False` for operators that define their own null
    semantics (e.g. the Kleene `&`/`|` above), so `op` receives `None` operands
    and decides the result.
    """
    if is_scalar:
        if right is None and propagate_null:
            return [None] * len(left)
    elif len(left) != len(right):
        msg = f"Expected object of length {len(left)}, got: {len(right)}."
        raise ShapeError(msg)
    left, right = promote_decimal_mix(left, right, is_scalar=is_scalar)
    if propagate_null and None not in left and (is_scalar or None not in right):
        # No nulls to skip: apply `op` directly, at C speed for builtin operators.
        others = repeat(right) if is_scalar else right
        return list(map(op, others, left) if reflected else map(op, left, others))
    if reflected:
        op = partial(_swapped, op)
    if is_scalar:
        if not propagate_null:
            return [op(lhs, right) for lhs in left]
        return [None if lhs is None else op(lhs, right) for lhs in left]
    if not propagate_null:
        return [op(lhs, rhs) for lhs, rhs in zip(left, right, strict=True)]
    return [
        None if (lhs is None or rhs is None) else op(lhs, rhs)
        for lhs, rhs in zip(left, right, strict=True)
    ]


def _swapped(op: Callable[[Any, Any], Any], lhs: Any, rhs: Any) -> Any:
    return op(rhs, lhs)


_FULL_DATETIME_RE = re.compile(FULL_RE)
_DATE_FORMATS = tuple((re.compile(pattern), fmt) for pattern, fmt in DATE_FORMATS)
_TIME_FORMATS = tuple((re.compile(pattern), fmt) for pattern, fmt in TIME_FORMATS)


def _sample_strings(values: Iterable[Any]) -> list[str]:
    return list(islice((value for value in values if value is not None), 10))


def parse_datetime_format(values: Iterable[Any]) -> str:
    """Try to infer a datetime `strptime` format from string values."""
    sample = _sample_strings(values)
    if not sample:  # nothing to parse, so any format will do
        return "%Y-%m-%d"
    matches = [_FULL_DATETIME_RE.match(value) for value in sample]
    if not all(matches):
        msg = "Unable to infer datetime format, provided format is not supported."
        raise NotImplementedError(msg)
    if len({match["sep"] for match in matches if match}) > 1:
        msg = "Found multiple separator values while inferring datetime format."
        raise ValueError(msg)
    if len({match["tz"] for match in matches if match}) > 1:
        msg = "Found multiple timezone values while inferring datetime format."
        raise ValueError(msg)
    first = matches[0]
    assert first is not None  # noqa: S101
    date_format = _parse_date_format([match["date"] for match in matches if match])
    time_format = parse_time_format(match["time"] for match in matches if match)
    separator = first["sep"] or ""
    tz_format = "%z" if first["tz"] else ""
    return f"{date_format}{separator}{time_format}{tz_format}"


def _parse_date_format(values: list[str]) -> str:
    for pattern, date_format in _DATE_FORMATS:
        matches = [pattern.match(value) for value in values]
        if not all(matches):
            continue
        if date_format == "%Y%m%d":
            return date_format
        separators = {(match["sep1"], match["sep2"]) for match in matches if match}
        if len(separators) == 1:
            sep1, sep2 = separators.pop()
            if sep1 == sep2:
                return date_format.replace("-", sep1)
    msg = "Unable to infer date format."
    raise ValueError(msg)


def parse_time_format(values: Iterable[Any]) -> str:
    """Try to infer a time `strptime` format from string values."""
    sample = _sample_strings(values)
    for pattern, time_format in _TIME_FORMATS:
        if sample and all(pattern.match(value) for value in sample):
            return time_format
    return ""


# Polars' CSV type-inference patterns, so `read_csv` infers the same dtypes.
_CSV_INT = re.compile(r"-?[0-9]+")
_CSV_FLOAT = re.compile(
    r"[-+]?(?:[0-9]*\.[0-9]+(?:[eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+|[0-9]+\.|inf|NaN)"
)
_CSV_BOOL = re.compile(r"true|false", re.IGNORECASE)


def csv_to_native(rows: Iterator[list[str]], /) -> DictFrame:
    """Build a native frame from `csv.reader` rows, the first one being the header.

    Ragged rows follow Polars: a short (or blank) row is padded with nulls, a long one
    raises, as it can't be aligned with the header.
    """
    if (header := next(rows, None)) is None:
        msg = "empty CSV: no header row found."
        raise ComputeError(msg)
    check_column_names_are_unique(header)
    width = len(header)
    fitted = [row if len(row) == width else _fit_csv_row(row, width) for row in rows]
    columns = zip(*fitted, strict=True) if fitted else ([] for _ in header)
    return {
        name: _parse_csv_column(cells)
        for name, cells in zip(header, columns, strict=True)
    }


def _fit_csv_row(row: list[str], width: int) -> list[str]:
    if len(row) > width:
        msg = f"found a CSV row with {len(row)} fields, but the header defines {width}."
        raise ShapeError(msg)
    return row + [""] * (width - len(row))


def _parse_csv_column(cells: Iterable[str]) -> list[Any]:
    """Parse a column of raw CSV fields, inferring its type like Polars does.

    An empty field is a null. The column becomes `int` if every value is an integer,
    `float` if every value is a number, `bool` if every value is true/false (any case),
    and stays `str` otherwise.
    """
    # shortcut: a quoted empty field (`""`) is also a null, while Polars keeps it as an
    # empty string. Use `quoting=csv.QUOTE_NOTNULL` once Python>=3.13 is the floor
    # (earlier `csv.reader`s cannot tell the two apart).
    values = [cell or None for cell in cells]
    present = [value for value in values if value is not None]
    if all(map(_CSV_INT.fullmatch, present)):
        return [None if value is None else int(value) for value in values]
    if all(_CSV_INT.fullmatch(v) or _CSV_FLOAT.fullmatch(v) for v in present):
        return [None if value is None else float(value) for value in values]
    if all(map(_CSV_BOOL.fullmatch, present)):
        return [None if value is None else value.lower() == "true" for value in values]
    return values


def gatherer(indices: Sequence[int]) -> Callable[[Sequence[Any]], list[Any]]:
    """Gather values at `indices` from any column, with one `itemgetter` shared by all."""
    if len(indices) > 1:
        getter = itemgetter(*indices)
        return lambda column: list(getter(column))
    return lambda column: [column[i] for i in indices]


# --- Columns read by expressions ----------------------------------------------------


def _nodes_input_columns(nodes: Iterable[Any]) -> set[str] | None:
    """The columns read by an expression with these (Narwhals) `nodes`, if known."""
    columns: set[str] = set()
    for node in nodes:
        if node.name == "col":
            columns.update(node.kwargs["names"])
        elif node.kind.name in {"ALL", "EXCLUDE", "NTH", "SELECTOR"}:
            # These depend on which columns the input has, and in which order.
            return None
        for key in ("partition_by", "order_by"):
            columns.update(node.kwargs.get(key) or ())
        for arg in node.exprs:
            if isinstance(arg, str):
                if not node.str_as_lit:
                    columns.add(arg)
            elif (sub_nodes := getattr(arg, "_nodes", None)) is not None:
                if (sub_columns := _nodes_input_columns(sub_nodes)) is None:
                    return None
                columns |= sub_columns
    return columns


def exprs_input_columns(exprs: Iterable[Any]) -> frozenset[str] | None:
    """The columns read by `exprs` (expressions or names), or `None` if unknown."""
    columns: set[str] = set()
    for expr in exprs:
        if isinstance(expr, str):
            columns.add(expr)
            continue
        if (metadata := getattr(expr, "_opt_metadata", None)) is None:
            return None  # e.g. built by Narwhals internally
        if (expr_columns := _nodes_input_columns(metadata.iter_nodes_reversed())) is None:
            return None
        columns |= expr_columns
    return frozenset(columns)
