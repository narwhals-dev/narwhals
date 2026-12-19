from __future__ import annotations

from datetime import UTC, date, datetime, time
from typing import Any

import pytest

import narwhals as nw
from tests.utils import (
    Constructor,
    ConstructorEager,
    assert_equal_data,
    constructor_with_tz,
    is_windows,
    uses_pyarrow_backend,
)

data = {
    "a": [datetime(2021, 3, 1, 12, 34, 56, 49000), datetime(2020, 1, 2, 2, 4, 14, 715000)]
}


@pytest.mark.parametrize(
    "fmt", ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%G-W%V-%u", "%G-W%V"]
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_series(constructor_eager: ConstructorEager, fmt: str) -> None:
    input_frame = nw.from_native(constructor_eager(data), eager_only=True)
    input_series = input_frame["a"]

    expected_col = [datetime.strftime(d, fmt) for d in data["a"]]

    result = {"a": input_series.dt.to_string(fmt)}
    assert_equal_data(result, {"a": expected_col})


@pytest.mark.parametrize(
    "fmt", ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%G-W%V-%u", "%G-W%V"]
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_expr(constructor: Constructor, fmt: str) -> None:
    input_frame = nw.from_native(constructor(data))

    expected_col = [datetime.strftime(d, fmt) for d in data["a"]]

    result = input_frame.select(nw.col("a").dt.to_string(fmt).alias("b"))
    assert_equal_data(result, {"b": expected_col})


def _clean_string(result: str) -> str:
    # rstrip '0' to remove trailing zeros, as different libraries handle this differently
    # if there's then a trailing `.`, remove that too.
    if "." in result:
        result = result.rstrip("0").rstrip(".")
    return result


def _clean_string_expr(e: Any) -> Any:
    # Same as `_clean_string` but for Expr
    return e.str.replace_all(r"0+$", "").str.replace_all(r"\.$", "")


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (datetime(2020, 1, 9), "2020-01-09T00:00:00.000000"),
        (datetime(2020, 1, 9, 12, 34, 56), "2020-01-09T12:34:56.000000"),
        (datetime(2020, 1, 9, 12, 34, 56, 123), "2020-01-09T12:34:56.000123"),
        (datetime(2020, 1, 9, 12, 34, 56, 123456), "2020-01-09T12:34:56.123456"),
    ],
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_iso_local_datetime_series(
    constructor_eager: ConstructorEager, data: datetime, expected: str
) -> None:
    df = constructor_eager({"a": [data]})
    result = (
        nw.from_native(df, eager_only=True)["a"]
        .dt.to_string("%Y-%m-%dT%H:%M:%S.%f")
        .item(0)
    )
    assert _clean_string(str(result)) == _clean_string(expected)

    result = (
        nw.from_native(df, eager_only=True)["a"]
        .dt.to_string("%Y-%m-%dT%H:%M:%S%.f")
        .item(0)
    )
    assert _clean_string(str(result)) == _clean_string(expected)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (datetime(2020, 1, 9, 12, 34, 56), "2020-01-09T12:34:56.000000"),
        (datetime(2020, 1, 9, 12, 34, 56, 123), "2020-01-09T12:34:56.000123"),
        (datetime(2020, 1, 9, 12, 34, 56, 123456), "2020-01-09T12:34:56.123456"),
    ],
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_iso_local_datetime_expr(
    constructor: Constructor,
    data: datetime,
    expected: str,
    request: pytest.FixtureRequest,
) -> None:
    if "duckdb" in str(constructor) or "ibis" in str(constructor):
        request.applymarker(pytest.mark.xfail)
    df = constructor({"a": [data]})

    result = nw.from_native(df).select(
        b=_clean_string_expr(nw.col("a").dt.to_string("%Y-%m-%dT%H:%M:%S.%f"))
    )
    assert_equal_data(result, {"b": [_clean_string(expected)]})

    result = nw.from_native(df).select(
        b=_clean_string_expr(nw.col("a").dt.to_string("%Y-%m-%dT%H:%M:%S%.f"))
    )
    assert_equal_data(result, {"b": [_clean_string(expected)]})


@pytest.mark.parametrize(("data", "expected"), [(datetime(2020, 1, 9), "2020-01-09")])
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_iso_local_date_series(
    constructor_eager: ConstructorEager, data: datetime, expected: str
) -> None:
    df = constructor_eager({"a": [data]})
    result = nw.from_native(df, eager_only=True)["a"].dt.to_string("%Y-%m-%d").item(0)
    assert str(result) == expected


@pytest.mark.parametrize(("data", "expected"), [(datetime(2020, 1, 9), "2020-01-09")])
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_iso_local_date_expr(
    constructor: Constructor, data: datetime, expected: str
) -> None:
    df = constructor({"a": [data]})
    result = nw.from_native(df).select(b=nw.col("a").dt.to_string("%Y-%m-%d"))
    assert_equal_data(result, {"b": [expected]})


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_iso_week_sunday(constructor: Constructor) -> None:
    # Sunday is day 7 of the ISO week
    sunday = {"a": [datetime(2024, 1, 7)]}
    result = nw.from_native(constructor(sunday)).select(
        nw.col("a").dt.to_string("%G-W%V-%u")
    )
    assert_equal_data(result, {"a": ["2024-W01-7"]})


EPOCH_DATA = {
    "a": [
        datetime(2026, 3, 14, 1, 2, 3),
        datetime(1969, 12, 31, 23, 59, 59, 500000),
        None,
    ]
}
EPOCH_CASES = [
    ("%s", ["1773450123", "-1", None]),
    ("%s|%s", ["1773450123|1773450123", "-1|-1", None]),
    ("epoch=%s", ["epoch=1773450123", "epoch=-1", None]),
    ("%Y-%m-%d %s", ["2026-03-14 1773450123", "1969-12-31 -1", None]),
    ("%%s", ["%s", "%s", None]),
    ("%%%s", ["%1773450123", "%-1", None]),
    ("%s%%", ["1773450123%", "-1%", None]),
]


@pytest.mark.parametrize(("fmt", "expected"), EPOCH_CASES)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_epoch_seconds_series(
    constructor_eager: ConstructorEager, fmt: str, expected: list[str | None]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3983
    df = nw.from_native(constructor_eager(EPOCH_DATA), eager_only=True)
    assert_equal_data({"a": df["a"].dt.to_string(fmt)}, {"a": expected})


@pytest.mark.parametrize(("fmt", "expected"), EPOCH_CASES)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_epoch_seconds_expr(
    constructor: Constructor,
    fmt: str,
    expected: list[str | None],
    request: pytest.FixtureRequest,
) -> None:
    if fmt != "%%s" and any(x in str(constructor) for x in ("duckdb", "ibis")):
        reason = "DuckDB's `strftime` (also behind Ibis here) doesn't support `%s`"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if any(x in str(constructor) for x in ("sqlframe", "pyspark")):
        reason = (
            "`strptime_to_pyspark_format` maps `%s` to Spark's zone-offset letter `X`"
        )
        request.applymarker(pytest.mark.xfail(reason=reason))
    df = nw.from_native(constructor(EPOCH_DATA))
    result = df.select(b=nw.col("a").dt.to_string(fmt))
    assert_equal_data(result, {"b": expected})


def test_dt_to_string_epoch_seconds_tz_aware(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "duckdb" in str(constructor):
        reason = "DuckDB's `strftime` doesn't support `%s`"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if any(
        x in str(constructor) for x in ("pandas", "modin", "dask")
    ) and not uses_pyarrow_backend(constructor):
        reason = (
            "pandas' `strftime` computes `%s` from the local wall clock, not the instant"
        )
        request.applymarker(pytest.mark.xfail(reason=reason))
    data = {"a": [datetime(2026, 3, 14, 1, 2, 3, tzinfo=UTC), None]}
    df = nw.from_native(
        constructor_with_tz(constructor, data, time_zone="Asia/Kathmandu")
    )
    result = df.select(nw.col("a").dt.to_string("%s"))
    assert_equal_data(result, {"a": ["1773450123", None]})


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_epoch_seconds_date(constructor: Constructor) -> None:
    if "pyarrow" not in str(constructor):
        pytest.skip("`%s` on `Date` only works on PyArrow-backed data (Polars raises)")
    df = nw.from_native(constructor(EPOCH_DATA))
    result = df.select(nw.col("a").dt.date().dt.to_string("%s"))
    assert_equal_data(result, {"a": ["1773446400", "-86400", None]})


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_epoch_seconds_date64() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    # `date64` stores milliseconds, unlike `date32`'s days.
    native = pa.table(
        {"a": pa.array([date(2026, 3, 14), date(1969, 12, 31), None], type=pa.date64())}
    )
    result = nw.from_native(native, eager_only=True).select(
        nw.col("a").dt.to_string("%s")
    )
    assert_equal_data(result, {"a": ["1773446400", "-86400", None]})


def test_dt_to_string_epoch_seconds_time_raises() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    native = pa.table({"a": pa.array([time(1, 2, 3)], type=pa.time32("s"))})
    df = nw.from_native(native, eager_only=True)
    with pytest.raises(pa.ArrowNotImplementedError):
        df.select(nw.col("a").dt.to_string("%s"))


BARE_SECONDS_CASES = [
    ("%H:%M:%S", ["01:02:03", "23:59:59", None]),
    ("%S", ["03", "59", None]),
    ("%%S %S", ["%S 03", "%S 59", None]),
    ("%S %S", ["03 03", "59 59", None]),
]


@pytest.mark.parametrize(("fmt", "expected"), BARE_SECONDS_CASES)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_bare_seconds_series(
    constructor_eager: ConstructorEager, fmt: str, expected: list[str | None]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4357
    data = {
        "a": [
            datetime(2026, 3, 14, 1, 2, 3, 123456),
            datetime(1969, 12, 31, 23, 59, 59, 500000),
            None,
        ]
    }
    df = nw.from_native(constructor_eager(data), eager_only=True)
    assert_equal_data({"a": df["a"].dt.to_string(fmt)}, {"a": expected})


@pytest.mark.parametrize(("fmt", "expected"), BARE_SECONDS_CASES)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_bare_seconds_expr(
    constructor: Constructor, fmt: str, expected: list[str | None]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4357
    data = {
        "a": [
            datetime(2026, 3, 14, 1, 2, 3, 123456),
            datetime(1969, 12, 31, 23, 59, 59, 500000),
            None,
        ]
    }
    df = nw.from_native(constructor(data))
    result = df.select(b=nw.col("a").dt.to_string(fmt))
    assert_equal_data(result, {"b": expected})


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_epoch_and_bare_seconds(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4357
    if any(x in str(constructor) for x in ("duckdb", "ibis")):
        reason = "DuckDB's `strftime` (also behind Ibis here) doesn't support `%s`"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if any(x in str(constructor) for x in ("sqlframe", "pyspark")):
        reason = (
            "`strptime_to_pyspark_format` maps `%s` to Spark's zone-offset letter `X`"
        )
        request.applymarker(pytest.mark.xfail(reason=reason))
    data = {
        "a": [
            datetime(2026, 3, 14, 1, 2, 3, 123456),
            datetime(1969, 12, 31, 23, 59, 59, 500000),
            None,
        ]
    }
    df = nw.from_native(constructor(data))
    result = df.select(b=nw.col("a").dt.to_string("%s %H:%M:%S"))
    assert_equal_data(result, {"b": ["1773450123 01:02:03", "-1 23:59:59", None]})


def test_dt_to_string_bare_seconds_time() -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4357
    pytest.importorskip("pyarrow")
    pytest.importorskip("polars")
    import polars as pl
    import pyarrow as pa

    times = {"t": [time(1, 2, 3, 123456), None]}
    for native in (pl.DataFrame(times), pa.table(times)):
        result = nw.from_native(native, eager_only=True)["t"].dt.to_string("%H:%M:%S")
        assert result.to_list() == ["01:02:03", None]


def test_dt_to_string_bare_and_fractional_seconds_pyarrow() -> None:
    # `%S.%f` keeps fractional seconds, a bare `%S` in the same format doesn't.
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    native = pa.table({"a": [datetime(2026, 3, 14, 1, 2, 3, 123456), None]})
    df = nw.from_native(native, eager_only=True)
    assert df["a"].dt.to_string("%S.%f|%S").to_list() == ["03.123456|03", None]
    assert df["a"].dt.to_string("%S%.f|%S").to_list() == ["03.123456|03", None]
