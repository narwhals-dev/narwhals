from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pizzlies as pz
import pytest
from pizzlies._plugin import lazy

from narwhals.exceptions import ComputeError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

DATA = {
    "i": [1, -2, 3],
    "f": [1.5, 2.0, -3.25],
    "s": ["a,b", "c", "d"],
    "b": [True, False, True],
    "dt": [datetime(2020, 1, 1), datetime(2021, 2, 3), datetime(2022, 3, 4)],
    "tz": [datetime(2020, 1, 1, tzinfo=timezone.utc)] * 3,
    "d": [date(2020, 1, 1), date(2021, 2, 3), date(2022, 3, 4)],
    "td": [timedelta(seconds=1), timedelta(days=2), timedelta(minutes=3)],
    "l": [[1, 2], [3], [4, 5, 6]],
    "st": [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}, {"x": 3, "y": "c"}],
}

EXPRS: list[Any] = [
    pz.col("i") + 1,
    pz.col("i") + pz.col("f"),
    pz.col("i") / 2,
    pz.col("i") // 2,
    2 - pz.col("i"),
    pz.col("i") ** 2,
    pz.col("i") % 2,
    -pz.col("b"),
    ~pz.col("b"),
    pz.col("i") ^ 3,
    pz.col("b") & pz.col("b"),
    pz.col("s") + "x",
    pz.col("i") > pz.col("f"),
    pz.col("i").abs(),
    pz.col("f").floor(),
    pz.col("f").round(1),
    pz.col("f").sqrt(),
    pz.col("i").cast(pz.Int8),
    pz.col("i").cast(pz.Float32),
    pz.col("i").cast(pz.String),
    pz.col("dt").cast(pz.Datetime("ms")),
    pz.col("l").cast(pz.List(pz.Int16)),
    pz.col("i").sum(),
    pz.col("b").sum(),
    pz.col("i").mean(),
    pz.col("i").std(),
    pz.col("i").min(),
    pz.col("i").n_unique(),
    pz.col("b").any(),
    pz.col("i").cum_sum().over(order_by="f"),
    pz.col("i").diff().over(order_by="f"),
    pz.col("dt").diff().over(order_by="f"),
    pz.col("i").shift(1).over(order_by="f"),
    pz.col("i").rank(),
    pz.col("i").rank("dense"),
    pz.col("i").bin_intervals([0], labels=False),
    pz.col("f").bin_intervals([0], labels=["lo", "hi"]),
    pz.col("i").is_in([1, 2]),
    pz.col("i").is_between(0, 2),
    pz.col("i").clip(0, 2),
    pz.col("f").clip(0, 2),
    pz.col("i").fill_null(0),
    pz.col("i").fill_null(strategy="forward").over(order_by="f"),
    pz.col("i").replace_strict([1, -2, 3], ["a", "b", "c"]),
    pz.col("i").replace_strict([1, -2, 3], [1, 2, 3], return_dtype=pz.Int8),
    pz.col("i").rolling_sum(2).over(order_by="f"),
    pz.col("i").rolling_mean(2).over(order_by="f"),
    pz.col("i").cum_max().over("b", order_by="f"),
    pz.col("s").str.len_chars(),
    pz.col("s").str.to_uppercase(),
    pz.col("s").str.split(","),
    pz.col("s").str.contains("a"),
    pz.lit("2020-01-02").str.to_datetime("%Y-%m-%d"),
    pz.lit("2020-01-02 +0100").str.to_datetime("%Y-%m-%d %z"),
    pz.lit("2020-01-02").str.to_date("%Y-%m-%d"),
    pz.col("dt").dt.year(),
    pz.col("dt").dt.date(),
    pz.col("dt").dt.replace_time_zone("Europe/Paris"),
    pz.col("tz").dt.convert_time_zone("Asia/Tokyo"),
    pz.col("dt").dt.truncate("1mo"),
    pz.col("dt").dt.to_string("%Y"),
    pz.col("dt") - pz.col("dt"),
    pz.col("dt") + pz.col("td"),
    pz.col("d") - pz.col("d"),
    pz.col("td") * 2,
    pz.col("td") / pz.col("td"),
    pz.col("td").dt.total_seconds(),
    pz.col("l").list.len(),
    pz.col("l").list.get(0),
    pz.col("l").list.sum(),
    pz.col("l").list.mean(),
    pz.col("st").struct.field("y"),
    pz.lit(1),
    pz.lit(1, pz.Float64),
    pz.lit(date(2020, 1, 1)),
    pz.len(),
    pz.when(pz.col("b")).then(pz.col("i")).otherwise(pz.col("f")),
    pz.when(pz.col("b")).then(pz.lit("x")),
    pz.sum_horizontal("i", "b"),
    pz.mean_horizontal("i", "f"),
    pz.max_horizontal("i", "f"),
    pz.all_horizontal("b", "b", ignore_nulls=True),
    pz.coalesce("i", pz.lit(0)),
    pz.concat_str("s", "s"),
    pz.struct("i", pz.col("s").alias("t")),
    pz.corr("i", "f"),
    pz.selectors.numeric() * 2,
    (pz.selectors.numeric() | pz.selectors.boolean()).max(),
    pz.exclude("l", "st").max(),
    pz.nth(0, 1).sum(),
]


@pytest.mark.parametrize("expr", EXPRS)
def test_expression_dtypes(expr: Any) -> None:
    df = pz.from_dict(DATA).select(expr)
    # The rules agree with the values...
    assert df.schema == pz.from_dict(df.to_native()).schema
    # ...and eager and lazy frames follow the same rules.
    assert pz.from_dict(DATA).lazy().select(expr).collect_schema() == df.schema


@pytest.mark.parametrize(
    "query",
    [
        lambda lf: lf.select("i", "s").unique(),
        lambda lf: lf.with_columns(i=pz.col("i") / 2, new=pz.col("s") + "x"),
        lambda lf: lf.rename({"i": "j"}).drop("s").head(2),
        lambda lf: lf.cast({"i": pz.Float32, "dt": pz.Date}),
        lambda lf: lf.select("i", "l").explode("l"),
        lambda lf: lf.with_row_index("idx", order_by="i"),
        lambda lf: lf.select("i", "f").unpivot(index="i"),
        lambda lf: lf.group_by("s", pz.col("i") > 0).agg(pz.col("f").mean(), pz.len()),
        lambda lf: lf.group_by("s").agg(pz.exclude("l", "st").max()),
        lambda lf: lf.join(lf.select("i", "f", x="s"), on="i", suffix="_r"),
        lambda lf: lf.join(lf.select("i"), on="i", how="semi"),
        lambda lf: lf.join(lf.select("i", "s"), how="cross"),
        lambda lf: lf.sort("i").join_asof(lf.select("i", "td").sort("i"), on="i"),
        lambda lf: pz.concat([lf.select("i"), lf.select(pz.col("i") * 2)]),
        lambda lf: pz.concat([lf.select("i"), lf.select("f")], how="diagonal"),
    ],
)
def test_operation_dtypes(query: Callable[[Any], Any]) -> None:
    df = query(pz.from_dict(DATA))
    assert df.schema == pz.from_dict(df.to_native()).schema
    lf = query(pz.from_dict(DATA).lazy())
    assert lf.collect_schema() == lf.collect().schema == df.schema


def test_dtypes_follow_rules_not_values() -> None:
    df = pz.from_dict({"a": [1, 2], "b": [[], [1]]})
    # Floats, even though there are no nulls to fill.
    assert df.with_columns(pz.col("a").fill_null(1.5)).schema["a"] == pz.Float64()
    # No rows left to infer anything from.
    assert df.filter(pz.col("a") > 5).schema == {
        "a": pz.Int64(),
        "b": pz.List(pz.Unknown()),
    }
    assert df.lazy().collect_schema() == df.schema
    assert df.get_column("a").dtype == pz.Int64()


@pytest.mark.parametrize(
    "expr",
    [
        pz.col("i").fill_null(1.5),
        pz.col("i").fill_null(pz.col("f")),
        ((pz.col("i") - pz.col("i")) / 0).fill_nan(0),
        pz.col("i").clip(0.5, 2.5),
        pz.col("i").clip(upper_bound=pz.col("f")),
        pz.when(pz.col("b")).then(pz.col("i")).otherwise(pz.col("f")),
        pz.when(pz.col("b")).then(pz.col("f")).otherwise(0),
        pz.coalesce(pz.col("i"), pz.col("f")),
        pz.min_horizontal("i", "f"),
        pz.max_horizontal("i", "f"),
        pz.sum_horizontal("i", pz.lit(None, pz.Float64)),
        pz.col("i").replace_strict([1, -2, 3], [1, 2.5, 3]),
        pz.col("i").replace_strict([1], [1], default=2.5),
    ],
)
def test_float_results_hold_floats(expr: Any) -> None:
    # The rules make these `Float64`, so values taken from an `Int64` input must be
    # floats too, else e.g. `cast(pz.String)` would give `"1"`, not `"1.0"`.
    for frame in (pz.from_dict(DATA), pz.from_dict(DATA).lazy()):
        result = frame.select(expr.alias("x")).lazy().collect()
        assert result.schema["x"] == pz.Float64()
        assert {type(value) for value in result["x"].to_list()} <= {float, type(None)}


@pytest.mark.parametrize(
    "expr",
    [
        pz.col("i").fill_null(pz.col("n")),
        pz.coalesce(pz.col("n"), pz.col("i")),
        pz.coalesce(pz.col("n").alias("m"), pz.col("i")),
        pz.when(pz.col("i") > 1).then(pz.col("i")).otherwise(pz.col("n")),
        pz.max_horizontal("i", "n"),
    ],
)
def test_float_results_hold_floats_with_null_float_input(expr: Any) -> None:
    # `n` is `Float64` without any values, so only its dtype says it's a float column.
    df = pz.from_dict(
        {"i": [1, 2, 3], "n": [None] * 3}, schema={"i": pz.Int64, "n": pz.Float64}
    )
    for frame in (df, df.lazy()):
        result = frame.select(expr.cast(pz.String).alias("x")).lazy().collect()
        assert set(result["x"].to_list()) <= {"1.0", "2.0", "3.0", None}


def test_from_dict_schema_without_values() -> None:
    schema = {"a": pz.Float64(), "b": pz.Int32(), "c": None}
    df = pz.from_dict({"a": [None], "b": [None], "c": [None]}, schema=schema)
    expected = {"a": pz.Float64(), "b": pz.Int64(), "c": pz.Unknown()}
    assert df.schema == expected
    assert (
        pz.from_dicts([{"a": None, "b": None, "c": None}], schema=schema).schema
        == expected
    )


def test_only_int_and_float_promote() -> None:
    df = pz.from_dict({"b": [True, None]})
    assert df.select(pz.col("b").fill_null(1.5))["b"].to_list() == [True, 1.5]


def test_series_dtypes_follow_rules() -> None:
    empty = pz.from_dict({"a": [1, 2], "s": ["x", "y"]}).filter(pz.col("a") > 5)
    assert (empty["a"] + 1).dtype == pz.Int64()
    assert (empty["a"] / 2).dtype == pz.Float64()
    assert empty["a"].fill_null(1.5).dtype == pz.Float64()
    assert empty["s"].str.len_chars().dtype == pz.Int64()
    assert empty["a"].is_null().dtype == pz.Boolean()
    assert empty["a"].cast(pz.Int8).dtype == pz.Int64()
    assert pz.new_series("x", [], pz.Int64).dtype == pz.Int64()
    assert pz.new_series("x", [None], pz.String).dtype == pz.String()
    # Without a known input dtype, results are inferred from their values.
    assert (pz.new_series("x", []) + 1).dtype == pz.Unknown()


def test_schema_inference_reads_a_bounded_number_of_rows() -> None:
    df = pz.from_dict({"a": [None] * 100 + [1.5], "b": [None] * 99 + [1.5, 2.5]})
    assert df.schema == {"a": pz.Unknown(), "b": pz.Float64()}
    assert df.lazy().collect_schema() == df.schema


def test_unknowable_dtypes_are_unknown() -> None:
    lf = pz.from_dict(DATA).lazy()
    schema = lf.select(pz.lit(None), pz.col("i") * pz.lit(None)).collect_schema()
    assert schema == {"literal": pz.Unknown(), "i": pz.Unknown()}


def test_nested_supertypes() -> None:
    # An empty list, or a struct with a null field, says less about the dtype.
    left = pz.from_dict({"a": [[]], "b": [{"x": None}]}).lazy()
    right = pz.from_dict({"a": [[1]], "b": [{"x": "y"}]}).lazy()
    assert pz.concat([left, right]).collect_schema() == {
        "a": pz.List(pz.Int64()),
        "b": pz.Struct({"x": pz.String()}),
    }


def test_to_datetime_without_format_rejects_time_zones() -> None:
    df = pz.from_dict({"a": ["2020-01-01T01:02:03+0100"]})
    with pytest.raises(ComputeError, match="no format"):
        df.select(pz.col("a").str.to_datetime())
    naive = pz.from_dict({"a": ["2020-01-01T01:02:03"]}).lazy()
    result = naive.select(pz.col("a").str.to_datetime())
    assert result.collect_schema() == result.collect().schema == {"a": pz.Datetime()}


def test_parquet_schema_is_read_from_the_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table(
        {
            "int8": pa.array([1, None], pa.int8()),
            "uint32": pa.array([1, 2], pa.uint32()),
            "float32": pa.array([1.5, None], pa.float32()),
            "bool": [True, None],
            "string": ["a", None],
            "dict": pa.array(["a", "b"]).dictionary_encode(),
            "binary": [b"a", b"b"],
            "date": [date(2020, 1, 1), None],
            "time": [time(1, 2), time(3, 4)],
            "ts_ms": pa.array([datetime(2020, 1, 1), None], pa.timestamp("ms")),
            "ts_utc": pa.array([datetime(2020, 1, 1), None], pa.timestamp("ns", "UTC")),
            "decimal": pa.array([Decimal("1.25"), None], pa.decimal128(5, 2)),
            "list": [[1, 2], None],
            "struct": [{"x": 1, "y": "a"}, None],
            "map": pa.array([[("k", 1)], None], pa.map_(pa.string(), pa.int64())),
        }
    )
    path = str(tmp_path / "data.parquet")
    pq.write_table(table, path)

    def fail(*_: Any) -> Any:  # pragma: no cover
        raise AssertionError

    with monkeypatch.context() as patched:
        patched.setattr(lazy, "read_parquet", fail)
        schema = pz.scan_parquet(path).collect_schema()
    df = pz.read_parquet(path)
    assert schema == df.schema == pz.from_dict(df.to_native()).schema
    assert schema["int8"] == pz.Int64()
    assert schema["ts_utc"] == pz.Datetime("us", "UTC")


def test_scanned_columns_with_unsupported_dtypes_raise_on_collect_schema(
    tmp_path: Path,
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = str(tmp_path / "data.parquet")
    pq.write_table(pa.table({"a": [1]}), path, compression="brotli")
    lf = pz.scan_parquet(path)
    assert lf.collect_schema() == {"a": pz.Int64()}
    with pytest.raises(NotImplementedError, match="BROTLI"):
        lf.collect()


def test_from_arrow_dtypes_come_from_the_arrow_schema() -> None:
    pa = pytest.importorskip("pyarrow")
    table = pa.table(
        {
            "uint8": pa.array([None] * 100 + [1], pa.uint8()),
            "decimal": pa.array([Decimal("1.25")] * 101, pa.decimal128(5, 2)),
            "dict": pa.array(["a"] * 101).dictionary_encode(),
            "fixed": pa.array([[1, 2]] * 101, pa.list_(pa.int32(), 2)),
            "map": pa.array([[("k", 1)]] * 101, pa.map_(pa.string(), pa.int64())),
            "nested": pa.array(
                [{"m": [("k", 1)]}] * 101,
                pa.struct([("m", pa.map_(pa.string(), pa.int64()))]),
            ),
        }
    )
    df = pz.from_arrow(table)
    entry = pz.Struct({"key": pz.String(), "value": pz.Int64()})
    assert df.schema == {
        "uint8": pz.Int64(),
        "decimal": pz.Decimal(None, 2),
        "dict": pz.String(),
        "fixed": pz.List(pz.Int64()),
        "map": pz.List(entry),
        "nested": pz.Struct({"m": pz.List(entry)}),
    }
    # The values are those the dtypes describe.
    assert df.to_native()["map"][0] == [{"key": "k", "value": 1}]
    values = pz.from_dict(df.to_native()).schema
    assert {name: values[name] for name in values if name != "uint8"} == {
        name: dtype for name, dtype in df.schema.items() if name != "uint8"
    }


def test_pivot_infers_from_the_first_rows() -> None:
    df = pz.from_dict(
        {"k": [*range(101), 100], "on": ["x"] * 101 + ["y"], "v": [None] * 101 + [1]}
    )
    result = df.pivot(on="on", index="k", values="v")
    assert result.schema == {"k": pz.Int64(), "x": pz.Unknown(), "y": pz.Unknown()}
