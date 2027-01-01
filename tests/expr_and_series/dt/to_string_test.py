from __future__ import annotations

from datetime import UTC, date, datetime, time
from importlib.util import find_spec
from typing import Any

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    PANDAS_VERSION,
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
        (datetime(1969, 12, 31, 23, 59, 59, 500000), "1969-12-31T23:59:59.500000"),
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


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ("%G", ["2025", "2022", "2020", None]),
        ("%V", ["01", "52", "53", None]),
        ("%u", ["1", "7", "5", None]),
        ("%G-%V", ["2025-01", "2022-52", "2020-53", None]),
        ("%G%V", ["202501", "202252", "202053", None]),
        ("%G-W%V", ["2025-W01", "2022-W52", "2020-W53", None]),
        ("%G-W%V-%u", ["2025-W01-1", "2022-W52-7", "2020-W53-5", None]),
        (
            "%Y-%m-%d (%G-W%V)",
            [
                "2024-12-30 (2025-W01)",
                "2023-01-01 (2022-W52)",
                "2021-01-01 (2020-W53)",
                None,
            ],
        ),
        ("%%G=%G", ["%G=2025", "%G=2022", "%G=2020", None]),
    ],
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_iso_directives_year_boundary(
    constructor: Constructor, fmt: str, expected: list[str | None]
) -> None:
    # The ISO year differs from the calendar year around 1 January
    dates = {
        "a": [datetime(2024, 12, 30), datetime(2023, 1, 1), datetime(2021, 1, 1), None]
    }
    result = nw.from_native(constructor(dates)).select(nw.col("a").dt.to_string(fmt))
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ("Week %V of %Y", ["Week 10 of 2021", None]),
        ("%Y-%m-%dT%H:%M:%S (%G)", ["2021-03-08T12:34:56 (2021)", None]),
        ("%Y-%m-%d T%H", ["2021-03-08 T12", None]),
        ("100%% of %Y", ["100% of 2021", None]),
        ("%%Y", ["%Y", None]),
        ("%%.f", ["%.f", None]),
        ("Week", ["Week", None]),
    ],
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_literal_text(
    constructor: Constructor,
    fmt: str,
    expected: list[str | None],
    request: pytest.FixtureRequest,
) -> None:
    if (
        fmt == "%%.f"
        and "dask" in str(constructor)
        and find_spec("narwhals_dask") is None
    ):
        reason = "Built-in Dask rewrites `%.f` to `.%f` even after an escaped `%`"
        request.applymarker(pytest.mark.xfail(reason=reason))
    df = nw.from_native(constructor({"a": [datetime(2021, 3, 8, 12, 34, 56), None]}))
    result = df.select(nw.col("a").dt.to_string(fmt))
    assert_equal_data(result, {"a": expected})


SUBSECOND_DATA = {
    "a": [
        datetime(2026, 3, 14, 1, 2, 3, 123456),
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
    ("%s %H:%M:%S", ["1773450123 01:02:03", "-1 23:59:59", None]),
]


@pytest.mark.parametrize(("fmt", "expected"), EPOCH_CASES)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_epoch_seconds_series(
    constructor_eager: ConstructorEager, fmt: str, expected: list[str | None]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/3983
    df = nw.from_native(constructor_eager(SUBSECOND_DATA), eager_only=True)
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
    if fmt != "%%s" and any(x in str(constructor) for x in ("sqlframe", "pyspark")):
        reason = (
            "`strptime_to_pyspark_format` maps `%s` to Spark's zone-offset letter `X`"
        )
        request.applymarker(pytest.mark.xfail(reason=reason))
    df = nw.from_native(constructor(SUBSECOND_DATA))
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
    df = nw.from_native(constructor(SUBSECOND_DATA))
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


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ("%S", ["03", "59", None]),
        ("%T", ["01:02:03", "23:59:59", None]),
        ("%%S %S", ["%S 03", "%S 59", None]),
    ],
)
@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_whole_seconds(
    constructor_eager: ConstructorEager, fmt: str, expected: list[str | None]
) -> None:
    # https://github.com/narwhals-dev/narwhals/issues/4357
    df = nw.from_native(constructor_eager(SUBSECOND_DATA), eager_only=True)
    assert_equal_data({"a": df["a"].dt.to_string(fmt)}, {"a": expected})


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_whole_seconds_sub_minute_offset(
    constructor_eager: ConstructorEager,
) -> None:
    if "pyarrow" not in str(constructor_eager):
        pytest.skip("pytz (pandas<3) rounds historical offsets to the minute")
    # Kathmandu was at UTC+05:41:16 until 1920.
    data = {"a": [datetime(1900, 1, 1, tzinfo=UTC)]}
    df = nw.from_native(
        constructor_with_tz(constructor_eager, data, time_zone="Asia/Kathmandu"),
        eager_only=True,
    )
    assert_equal_data({"a": df["a"].dt.to_string("%H:%M:%S")}, {"a": ["05:41:16"]})


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
def test_dt_to_string_whole_seconds_time(constructor_eager: ConstructorEager) -> None:
    if not any(x in str(constructor_eager) for x in ("polars", "pyarrow")):
        pytest.skip("only Polars and PyArrow-backed data format `Time` columns")
    if "pandas" in str(constructor_eager) and PANDAS_VERSION < PkgVersion("2.2"):
        pytest.skip("pandas<2.2 can't cast to `Time`")
    df = nw.from_native(
        constructor_eager({"a": [time(1, 2, 3, 123456), None]}), eager_only=True
    )
    result = df["a"].cast(nw.Time()).dt.to_string("%H:%M:%S")
    assert_equal_data({"a": result}, {"a": ["01:02:03", None]})


@pytest.mark.parametrize("fmt", ["%Y", "%S", "%T"])
def test_dt_to_string_non_temporal_raises(fmt: str) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    df = nw.from_native(pa.table({"a": [1, None]}), eager_only=True)
    with pytest.raises(pa.ArrowNotImplementedError):
        df["a"].dt.to_string(fmt)


@pytest.mark.skipif(is_windows(), reason="pyarrow breaking on windows")
@pytest.mark.parametrize("fractional", ["%S.%f", "%S%.f"])
def test_dt_to_string_whole_and_fractional_seconds(fractional: str) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    df = nw.from_native(pa.table(SUBSECOND_DATA), eager_only=True)
    result = df["a"].dt.to_string(f"{fractional}|%S")
    assert_equal_data({"a": result}, {"a": ["03.123456|03", "59.500000|59", None]})
