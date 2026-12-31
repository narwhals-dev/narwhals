from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    PANDAS_VERSION,
    POLARS_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    constructor_with_ns,
    constructor_with_tz,
    maybe_collect,
)

data = {
    "a": [datetime(2021, 3, 1, 12, 34, 56, 49012), datetime(2020, 1, 2, 2, 4, 14, 715123)]
}


@pytest.mark.parametrize(
    ("every", "expected"),
    [
        (
            "1ns",
            [
                datetime(2021, 3, 1, 12, 34, 56, 49012),
                datetime(2020, 1, 2, 2, 4, 14, 715123),
            ],
        ),
        (
            "1us",
            [
                datetime(2021, 3, 1, 12, 34, 56, 49012),
                datetime(2020, 1, 2, 2, 4, 14, 715123),
            ],
        ),
        (
            "1ms",
            [
                datetime(2021, 3, 1, 12, 34, 56, 49000),
                datetime(2020, 1, 2, 2, 4, 14, 715000),
            ],
        ),
        ("1s", [datetime(2021, 3, 1, 12, 34, 56), datetime(2020, 1, 2, 2, 4, 14)]),
        ("1m", [datetime(2021, 3, 1, 12, 34), datetime(2020, 1, 2, 2, 4)]),
        ("1h", [datetime(2021, 3, 1, 12, 0, 0, 0), datetime(2020, 1, 2, 2, 0, 0, 0)]),
        ("1d", [datetime(2021, 3, 1), datetime(2020, 1, 2)]),
        ("1mo", [datetime(2021, 3, 1), datetime(2020, 1, 1)]),
        ("1q", [datetime(2021, 1, 1), datetime(2020, 1, 1)]),
        ("1y", [datetime(2021, 1, 1), datetime(2020, 1, 1)]),
    ],
)
def test_truncate(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    every: str,
    expected: list[datetime],
) -> None:
    if every.endswith("ns") and any(
        x in str(constructor) for x in ("duckdb", "pyspark", "ibis")
    ):
        reason = "DuckDB, Spark-like and Ibis cannot truncate to nanoseconds"
        request.applymarker(pytest.mark.xfail(reason=reason))

    if (
        every.endswith("ns")
        and "polars" in str(constructor)
        and POLARS_VERSION < PkgVersion("1.35")
    ):
        request.applymarker(pytest.mark.xfail(reason="Polars<1.35 panics on ns truncate"))

    if any(every.endswith(x) for x in ("mo", "q", "y")) and any(
        x in str(constructor) for x in ("dask", "cudf")
    ):
        request.applymarker(pytest.mark.xfail(reason="Not implemented"))
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").dt.truncate(every))
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("every", "expected"),
    [
        (
            "2ns",
            [
                datetime(2021, 3, 1, 12, 34, 56, 49012),
                datetime(2020, 1, 2, 2, 4, 14, 715123),
            ],
        ),
        (
            "2us",
            [
                datetime(2021, 3, 1, 12, 34, 56, 49012),
                datetime(2020, 1, 2, 2, 4, 14, 715122),
            ],
        ),
        (
            "2ms",
            [
                datetime(2021, 3, 1, 12, 34, 56, 48000),
                datetime(2020, 1, 2, 2, 4, 14, 714000),
            ],
        ),
        ("10s", [datetime(2021, 3, 1, 12, 34, 50), datetime(2020, 1, 2, 2, 4, 10)]),
        ("7m", [datetime(2021, 3, 1, 12, 30), datetime(2020, 1, 2, 1, 59)]),
        ("7h", [datetime(2021, 3, 1, 9, 0, 0, 0), datetime(2020, 1, 2, 0, 0, 0, 0)]),
        ("13d", [datetime(2021, 2, 23), datetime(2019, 12, 22)]),
        ("3mo", [datetime(2021, 1, 1), datetime(2020, 1, 1)]),
        ("2q", [datetime(2021, 1, 1), datetime(2020, 1, 1)]),
    ],
)
def test_truncate_multiples(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    every: str,
    expected: list[datetime],
) -> None:
    if "cudf" in str(constructor):
        reason = "https://github.com/rapidsai/cudf/issues/18654"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if any(x in str(constructor) for x in ("pyspark", "duckdb")):
        reason = "DuckDB and Spark-like only support multiple 1"
        request.applymarker(pytest.mark.xfail(reason=reason))

    if every.endswith("ns") and any(x in str(constructor) for x in ("duckdb", "ibis")):
        reason = "DuckDB and Ibis cannot truncate to nanoseconds"
        request.applymarker(pytest.mark.xfail(reason=reason))

    if (
        every.endswith("ns")
        and "polars" in str(constructor)
        and POLARS_VERSION < PkgVersion("1.35")
    ):
        request.applymarker(pytest.mark.xfail(reason="Polars<1.35 panics on ns truncate"))

    if any(every.endswith(x) for x in ("mo", "q", "y")) and "dask" in str(constructor):
        request.applymarker(pytest.mark.xfail(reason="Not implemented"))

    df = nw.from_native(constructor(data))
    result = df.select(nw.col("a").dt.truncate(every))
    assert_equal_data(result, {"a": expected})


@pytest.mark.parametrize(
    ("every", "expected"),
    [
        ("1ns", [1614602096049012000, 1577930654715123000]),
        ("7ns", [1614602096049012000, 1577930654715122995]),
    ],
)
def test_truncate_ns(
    request: pytest.FixtureRequest,
    constructor: Constructor,
    every: str,
    expected: list[int],
) -> None:
    if any(x in str(constructor) for x in ("duckdb", "ibis")):
        reason = "DuckDB and Ibis cannot truncate to nanoseconds"
        request.applymarker(pytest.mark.xfail(reason=reason))
    if "cudf" in str(constructor) and every == "7ns":
        request.applymarker(
            pytest.mark.xfail(reason="https://github.com/rapidsai/cudf/issues/18654")
        )

    data_ns = {"a": [1614602096049012000, 1577930654715123000]}
    df = nw.from_native(constructor_with_ns(constructor, data_ns, columns=("a",)))
    result = maybe_collect(df.select(nw.col("a").dt.truncate(every)))
    assert result.schema["a"] == nw.Datetime("ns")
    assert result["a"].cast(nw.Int64).to_list() == expected


def test_truncate_series(constructor_eager: ConstructorEager) -> None:
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.select(df["a"].dt.truncate("1h"))
    expected = {
        "a": [datetime(2021, 3, 1, 12, 0, 0, 0), datetime(2020, 1, 2, 2, 0, 0, 0)]
    }
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("every", "expected"),
    [
        ("1mo", [datetime(2024, 7, 1), None, datetime(2024, 1, 1)]),
        ("2mo", [datetime(2024, 7, 1), None, datetime(2024, 1, 1)]),
        ("1q", [datetime(2024, 7, 1), None, datetime(2024, 1, 1)]),
        ("1y", [datetime(2024, 1, 1), None, datetime(2024, 1, 1)]),
    ],
)
def test_truncate_tz_aware_local_clock_4220(
    constructor_eager: ConstructorEager,
    request: pytest.FixtureRequest,
    every: str,
    expected: list[datetime | None],
) -> None:
    if "cudf" in str(constructor_eager):
        request.applymarker(pytest.mark.xfail(reason="Not implemented"))
    time_zone = "Europe/Oslo"
    tz = ZoneInfo(time_zone)
    data = {
        "a": [
            datetime(2024, 7, 1, tzinfo=tz),
            None,
            datetime(2024, 1, 1, 0, 30, tzinfo=tz),
        ]
    }
    df = nw.from_native(constructor_with_tz(constructor_eager, data, time_zone=time_zone))
    result = df.select(nw.col("a").dt.truncate(every))
    result_dtype = result.collect_schema()["a"]
    assert isinstance(result_dtype, nw.Datetime)
    assert result_dtype.time_zone == time_zone
    assert_equal_data(
        result, {"a": [None if d is None else d.replace(tzinfo=tz) for d in expected]}
    )


@pytest.mark.parametrize(
    ("time_zone", "value", "expected"),
    [
        # 2023-10-01 00:00 does not exist locally, clocks jump to 01:00.
        ("America/Asuncion", datetime(2023, 10, 15, 12), datetime(2023, 10, 1, 1)),
        # 2020-11-01 00:00 happens twice locally, clocks fall back from 01:00.
        ("America/Havana", datetime(2020, 11, 15, 12), datetime(2020, 11, 1)),
    ],
)
def test_truncate_tz_aware_dst_midnight_4220(
    constructor_eager: ConstructorEager,
    request: pytest.FixtureRequest,
    time_zone: str,
    value: datetime,
    expected: datetime,
) -> None:
    id_ = str(constructor_eager)
    if "cudf" in id_:
        request.applymarker(pytest.mark.xfail(reason="Not implemented"))
    elif "pyarrow" in id_ or (
        time_zone == "America/Havana" and any(x in id_ for x in ("pandas", "modin"))
    ):
        request.applymarker(pytest.mark.xfail(reason="raises on DST midnight"))
    elif (
        "polars" in id_
        and time_zone == "America/Asuncion"
        and POLARS_VERSION < PkgVersion("1.39")
    ):
        request.applymarker(pytest.mark.xfail(reason="raises on nonexistent time"))
    data = {"a": [value.replace(tzinfo=ZoneInfo(time_zone))]}
    df = nw.from_native(constructor_with_tz(constructor_eager, data, time_zone=time_zone))
    result = df.select(nw.col("a").dt.truncate("1mo"))
    assert_equal_data(result, {"a": [expected.replace(tzinfo=ZoneInfo(time_zone))]})


def test_truncate_invalid_interval(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    msg = "Invalid `every` string"
    with pytest.raises(ValueError, match=msg):
        df.select(nw.col("a").dt.truncate("1r"))


def test_truncate_invalid_multiple(constructor: Constructor) -> None:
    df = nw.from_native(constructor(data))
    msg = "Only the following multiples are supported"
    msg_year = "Only multiple 1 is currently supported for 'y' unit"
    with pytest.raises(ValueError, match=msg):
        df.select(nw.col("a").dt.truncate("5mo"))
    with pytest.raises(ValueError, match=msg):
        df.select(nw.col("a").dt.truncate("5q"))
    with pytest.raises(ValueError, match=msg_year):
        df.select(nw.col("a").dt.truncate("5y"))


def test_pandas_numpy_nat() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    # The pandas implementation goes via NumPy, so check NaT are preserved.
    df = nw.from_native(
        pd.DataFrame({"a": [datetime(2020, 1, 1), None, datetime(2020, 1, 2)]})
    )
    result: nw.DataFrame[pd.DataFrame] = df.select(nw.col("a").dt.truncate("1mo"))
    expected = {"a": [datetime(2020, 1, 1), None, datetime(2020, 1, 1)]}
    assert_equal_data(result, expected)
    assert result.item(1, 0) is pd.NaT


def test_truncate_tz_aware_duckdb() -> None:
    pytest.importorskip("duckdb")

    import duckdb

    conn = duckdb.connect()
    conn.sql("""set timezone = 'Europe/Amsterdam'""")
    rel = conn.sql("""select * from values (timestamptz '2020-10-25') df(a)""")
    result = nw.from_native(rel).with_columns(a_truncated=nw.col("a").dt.truncate("1mo"))
    expected = {
        "a": [datetime(2020, 10, 25, tzinfo=ZoneInfo("Europe/Amsterdam"))],
        "a_truncated": [datetime(2020, 10, 1, tzinfo=ZoneInfo("Europe/Amsterdam"))],
    }
    assert_equal_data(result, expected)


def test_truncate_keeps_date_dtype(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if any(x in str(constructor) for x in ("pyspark", "sqlframe", "dask", "cudf")):
        request.applymarker(pytest.mark.xfail(reason="not supported yet"))
    if any(x in str(constructor) for x in ("pandas", "modin")):
        if PANDAS_VERSION < PkgVersion("2.2"):
            pytest.skip()
        pytest.importorskip("pyarrow")
    df = nw.from_native(constructor({"a": [date(2024, 2, 29)]}))
    result = df.select(nw.col("a").cast(nw.Date).dt.truncate("1mo"))
    assert result.collect_schema()["a"] == nw.Date
    assert_equal_data(result, {"a": [date(2024, 2, 1)]})
