from __future__ import annotations

import re
from importlib.util import find_spec
from typing import Any, Literal

import pytest

import narwhals as nw
from tests.utils import Constructor, ConstructorEager, assert_equal_data

data = {"s": ["foo bar", "foo_bar", "foo_bar_baz", "foo,bar"]}


@pytest.mark.parametrize(
    ("by", "expected"),
    [
        ("_", {"s": [["foo bar"], ["foo", "bar"], ["foo", "bar", "baz"], ["foo,bar"]]}),
        (",", {"s": [["foo bar"], ["foo_bar"], ["foo_bar_baz"], ["foo", "bar"]]}),
    ],
)
def test_str_split(constructor: Constructor, by: str, expected: Any) -> None:
    if "cudf" not in str(constructor) and (
        constructor.__name__.startswith("pandas")
        and "pyarrow" not in constructor.__name__
    ):
        df = nw.from_native(constructor(data))
        msg = re.escape("This operation requires a pyarrow-backed series. ")
        with pytest.raises(TypeError, match=msg):
            df.select(nw.col("s").str.split(by=by))
        return
    df = nw.from_native(constructor(data))
    result_frame = df.select(nw.col("s").str.split(by=by))
    assert_equal_data(result_frame, expected)


@pytest.mark.parametrize(
    ("by", "expected"),
    [
        ("_", {"s": [["foo bar"], ["foo", "bar"], ["foo", "bar", "baz"], ["foo,bar"]]}),
        (",", {"s": [["foo bar"], ["foo_bar"], ["foo_bar_baz"], ["foo", "bar"]]}),
    ],
)
def test_str_split_series(
    constructor_eager: ConstructorEager, by: str, expected: Any
) -> None:
    if "cudf" not in str(constructor_eager) and (
        constructor_eager.__name__.startswith("pandas")
        and "pyarrow" not in constructor_eager.__name__
    ):
        df = nw.from_native(constructor_eager(data), eager_only=True)
        msg = re.escape("This operation requires a pyarrow-backed series. ")
        with pytest.raises(TypeError, match=msg):
            df["s"].str.split(by=by)
        return
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result_series = df["s"].str.split(by=by)
    assert_equal_data({"s": result_series}, expected)


@pytest.mark.parametrize(
    "by",
    [
        pytest.param("||", id="double-pipe"),
        pytest.param("..", id="double-dot"),
        pytest.param("[.]", id="brackets"),
        pytest.param("\\", id="backslash"),
        pytest.param(".", id="dot"),
    ],
)
def test_str_split_literal(
    constructor: Constructor, by: str, request: pytest.FixtureRequest
) -> None:
    if (
        constructor.__name__.startswith("pandas")
        and "pyarrow" not in constructor.__name__
    ):
        pytest.skip("String splitting requires pyarrow-backed pandas columns")
    data = {
        "s": [
            f"left{by}right",
            f"{by}left{by}",
            f"left{by}{by}right",
            f"左{by}右",
            "unchanged",
            "",
            None,
        ]
    }
    expected = {
        "s": [
            ["left", "right"],
            ["", "left", ""],
            ["left", "", "right"],
            ["左", "右"],
            ["unchanged"],
            [""],
            None,
        ]
    }
    if (
        "dask" in str(constructor)
        and find_spec("narwhals_dask") is None
        and by in {"||", "..", "[.]"}
    ):
        request.applymarker(
            pytest.mark.xfail(
                reason="Built-in Dask splits multi-character delimiters as regex",
                raises=AssertionError,
                strict=True,
            )
        )
    df = nw.from_native(constructor(data))
    result = df.select(nw.col("s").str.split(by))
    assert_equal_data(result, expected)
    if isinstance(df, nw.DataFrame):
        series = df["s"].str.split(by)
        assert_equal_data({"s": series}, expected)


@pytest.mark.parametrize("dialect", ["bigquery", "snowflake"])
@pytest.mark.parametrize("by", ["||", "[.]", "\\", " ", "-"])
def test_str_split_sqlframe_literal_dialects(
    dialect: Literal["bigquery", "snowflake"], by: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("sqlframe")
    from sqlframe.base.session import _BaseSession
    from sqlframe.bigquery import BigQuerySession
    from sqlframe.snowflake import SnowflakeSession
    from sqlglot import exp, parse_one

    session_type = BigQuerySession if dialect == "bigquery" else SnowflakeSession
    # Compile SQL without opening cloud connections or loading credentials.
    monkeypatch.setattr(_BaseSession, "_instance", None)
    monkeypatch.setattr(session_type, "__init__", _BaseSession.__init__)
    session = session_type.Builder().getOrCreate()
    native = session.createDataFrame([(f"left{by}right",)], schema=["s"])
    result = nw.from_native(native).select(nw.col("s").str.split(by))
    query = result.to_native().sql(dialect=dialect, pretty=False)
    split_node = parse_one(query, read=dialect).find(exp.Split)
    assert split_node is not None
    assert split_node.expression == exp.Literal.string(by)


def test_str_split_empty_separator(constructor_eager: ConstructorEager) -> None:
    if "cudf" in str(constructor_eager):
        pytest.skip("cuDF empty-separator split is not tested here")
    if (
        constructor_eager.__name__.startswith("pandas")
        and "pyarrow" not in constructor_eager.__name__
    ):
        pytest.skip("String splitting requires pyarrow-backed pandas columns")
    data = {"s": ["ab", "a", "", None, "左\n右"]}
    expected = {"s": [["a", "b"], ["a"], [], None, ["左", "\n", "右"]]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    assert_equal_data(df.select(nw.col("s").str.split("")), expected)
    assert_equal_data({"s": df["s"].str.split("")}, expected)


def test_str_split_empty_separator_arrow_edge_cases() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    str_types = [pa.string(), pa.large_string()]
    if hasattr(pa, "string_view"):
        str_types.append(pa.string_view())
    for str_type in str_types:
        arr = pa.array(["x", "ab", "", None, "左\n右"], type=str_type)
        # Slice to exercise non-zero array offsets and keep an empty chunk.
        chunked = pa.chunked_array(
            [arr.slice(1, 4), pa.array([], type=str_type)], type=str_type
        )
        result = nw.from_native(chunked, series_only=True).str.split("")
        assert result.to_list() == [["a", "b"], [], None, ["左", "\n", "右"]]

        all_empty = pa.chunked_array([pa.array(["", None], type=str_type)], type=str_type)
        assert nw.from_native(all_empty, series_only=True).str.split("").to_list() == [
            [],
            None,
        ]


def test_str_split_empty_separator_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    from narwhals._arrow import series_str

    monkeypatch.setattr(series_str, "_MAX_LIST_OFFSETS", 2)
    arr = pa.chunked_array([pa.array(["abc"], type=pa.large_string())])
    with pytest.raises(OverflowError, match="32-bit offset PyArrow list array"):
        nw.from_native(arr, series_only=True).str.split("")
