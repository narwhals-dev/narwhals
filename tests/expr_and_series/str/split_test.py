from __future__ import annotations

import re
from typing import Any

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


def test_str_split_literal_separator(constructor: Constructor) -> None:
    # `by` must be matched literally, not interpreted as a regex.
    data_meta = {"s": ["xa|by", "a|b"]}
    if "cudf" not in str(constructor) and (
        constructor.__name__.startswith("pandas")
        and "pyarrow" not in constructor.__name__
    ):
        pytest.skip("requires a pyarrow-backed series")
    df = nw.from_native(constructor(data_meta))
    result = df.select(nw.col("s").str.split(by="a|b"))
    assert_equal_data(result, {"s": [["x", "y"], ["", ""]]})


def test_str_split_literal_separator_arrow_dtype_dask() -> None:
    pytest.importorskip("dask")
    pytest.importorskip("pyarrow")
    import dask.dataframe as dd
    import pandas as pd

    pdf = pd.DataFrame({"s": ["foo bar", "xa|by"]}).convert_dtypes(
        dtype_backend="pyarrow"
    )
    df = nw.from_native(dd.from_pandas(pdf, npartitions=1))
    assert_equal_data(
        df.select(nw.col("s").str.split(by=" ")), {"s": [["foo", "bar"], ["xa|by"]]}
    )
    assert_equal_data(
        df.select(nw.col("s").str.split(by="a|b")), {"s": [["foo bar"], ["x", "y"]]}
    )
