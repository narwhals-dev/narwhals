from __future__ import annotations

import re
from datetime import datetime
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import (
    DUCKDB_VERSION,
    PANDAS_VERSION,
    POLARS_VERSION,
    Constructor,
    assert_equal_data,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from narwhals.typing import IntoDataFrame, IntoLazyFrameT, JoinStrategy


def from_native_lazy(
    native: IntoLazyFrameT | IntoDataFrame,
) -> nw.LazyFrame[IntoLazyFrameT] | nw.LazyFrame[Any]:
    """Every join test [needs to use `.lazy()` for typing]*.

    *Unless both left/right frames are of the same concrete type.

    [needs to use `.lazy()` for typing]: https://github.com/narwhals-dev/narwhals/pull/2944#discussion_r2286264815
    """
    return nw.from_native(native).lazy()


@pytest.mark.parametrize(
    ("df1", "df2", "expected", "on", "left_on", "right_on"),
    [
        (
            {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]},
            {
                "id": [2, 3, 4],
                "department": ["HR", "Engineering", "Marketing"],
                "salary": [50000, 60000, 70000],
            },
            {
                "id": [1, 2, 3, None],
                "name": ["Alice", "Bob", "Charlie", None],
                "age": [25, 30, 35, None],
                "id_right": [None, 2, 3, 4],
                "department": [None, "HR", "Engineering", "Marketing"],
                "salary": [None, 50000, 60000, 70000],
            },
            None,
            ["id"],
            ["id"],
        ),
        (
            {"id": [1, 2, 3], "name": ["Alice", "Bob", "Charlie"], "age": [25, 30, 35]},
            {
                "id": [2, 3, 4],
                "department": ["HR", "Engineering", "Marketing"],
                "salary": [50000, 60000, 70000],
            },
            {
                "id": [1, 2, 3, None],
                "name": ["Alice", "Bob", "Charlie", None],
                "age": [25, 30, 35, None],
                "id_right": [None, 2, 3, 4],
                "department": [None, "HR", "Engineering", "Marketing"],
                "salary": [None, 50000, 60000, 70000],
            },
            "id",
            None,
            None,
        ),
        (
            {
                "id": [1, 2, 3, 4],
                "year": [2020, 2021, 2022, 2023],
                "value1": [100, 200, 300, 400],
            },
            {
                "id": [2, 3, 4, 5],
                "year_foo": [2021, 2022, 2023, 2024],
                "value2": [500, 600, 700, 800],
            },
            {
                "id": [1, 2, 3, 4, None],
                "year": [2020, 2021, 2022, 2023, None],
                "value1": [100, 200, 300, 400, None],
                "id_right": [None, 2, 3, 4, 5],
                # since year is different, don't apply suffix
                "year_foo": [None, 2021, 2022, 2023, 2024],
                "value2": [None, 500, 600, 700, 800],
            },
            None,
            ["id", "year"],
            ["id", "year_foo"],
        ),
    ],
)
def test_full_join(
    df1: dict[str, list[Any]],
    df2: dict[str, list[Any]],
    expected: dict[str, list[Any]],
    on: str | list[str] | None,
    left_on: str | list[str] | None,
    right_on: str | list[str] | None,
    constructor: Constructor,
) -> None:
    df_left = from_native_lazy(constructor(df1))
    df_right = from_native_lazy(constructor(df2))
    result = df_left.join(
        df_right, on=on, left_on=left_on, right_on=right_on, how="full"
    ).sort("id", nulls_last=True)
    assert_equal_data(result, expected)


def test_full_join_duplicate(constructor: Constructor) -> None:
    df1 = {"foo": [1, 2, 3], "val1": [1, 2, 3]}
    df2 = {"foo": [1, 2, 3], "foo_right": [1, 2, 3]}
    df_left = from_native_lazy(constructor(df1))
    df_right = from_native_lazy(constructor(df2))

    with pytest.raises(nw.exceptions.DuplicateError):
        df_left.join(df_right, on="foo", how="full").collect()


def test_inner_join_two_keys(constructor: Constructor) -> None:
    data = {
        "antananarivo": [1, 3, 2],
        "bob": [4, 4, 6],
        "zor ro": [7.0, 8.0, 9.0],
        "idx": [0, 1, 2],
    }
    df = from_native_lazy(constructor(data))
    df_right = df
    result = df.join(
        df_right,
        left_on=["antananarivo", "bob"],
        right_on=["antananarivo", "bob"],
        how="inner",
    )
    result_on = df.join(df_right, on=["antananarivo", "bob"], how="inner")
    result = result.sort("idx").drop("idx_right")
    result_on = result_on.sort("idx").drop("idx_right")
    expected = {
        "antananarivo": [1, 3, 2],
        "bob": [4, 4, 6],
        "zor ro": [7.0, 8.0, 9.0],
        "idx": [0, 1, 2],
        "zor ro_right": [7.0, 8.0, 9.0],
    }
    assert_equal_data(result, expected)
    assert_equal_data(result_on, expected)


def test_inner_join_single_key(constructor: Constructor) -> None:
    data = {
        "antananarivo": [1, 3, 2],
        "bob": [4, 4, 6],
        "zor ro": [7.0, 8.0, 9.0],
        "idx": [0, 1, 2],
    }
    df = from_native_lazy(constructor(data))
    df_right = df
    result = df.join(
        df_right, left_on="antananarivo", right_on="antananarivo", how="inner"
    ).sort("idx")
    result_on = df.join(df_right, on="antananarivo", how="inner").sort("idx")
    result = result.drop("idx_right")
    result_on = result_on.drop("idx_right")
    expected = {
        "antananarivo": [1, 3, 2],
        "bob": [4, 4, 6],
        "zor ro": [7.0, 8.0, 9.0],
        "idx": [0, 1, 2],
        "bob_right": [4, 4, 6],
        "zor ro_right": [7.0, 8.0, 9.0],
    }
    assert_equal_data(result, expected)
    assert_equal_data(result_on, expected)


def test_cross_join(constructor: Constructor) -> None:
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.1.4"):
        pytest.skip()
    data = {"antananarivo": [1, 3, 2]}
    df = from_native_lazy(constructor(data))
    result = df.join(df, how="cross").sort("antananarivo", "antananarivo_right")
    expected = {
        "antananarivo": [1, 1, 1, 2, 2, 2, 3, 3, 3],
        "antananarivo_right": [1, 2, 3, 1, 2, 3, 1, 2, 3],
    }
    assert_equal_data(result, expected)

    with pytest.raises(
        ValueError, match="Can not pass `left_on`, `right_on` or `on` keys for cross join"
    ):
        df.join(df, how="cross", left_on="antananarivo")


@pytest.mark.parametrize("how", ["inner", "left"])
@pytest.mark.parametrize("suffix", ["_right", "_custom_suffix"])
def test_suffix(
    constructor: Constructor, how: Literal["inner", "left"], suffix: str
) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))
    df_right = df
    result = df.join(
        df_right,
        left_on=["antananarivo", "bob"],
        right_on=["antananarivo", "bob"],
        how=how,
        suffix=suffix,
    )
    result_cols = result.collect_schema().names()
    assert result_cols == ["antananarivo", "bob", "zor ro", f"zor ro{suffix}"]


@pytest.mark.parametrize("suffix", ["_right", "_custom_suffix"])
def test_cross_join_suffix(constructor: Constructor, suffix: str) -> None:
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.1.4"):
        pytest.skip()
    data = {"antananarivo": [1, 3, 2]}
    df = from_native_lazy(constructor(data))
    result = df.join(df, how="cross", suffix=suffix).sort(
        "antananarivo", f"antananarivo{suffix}"
    )
    expected = {
        "antananarivo": [1, 1, 1, 2, 2, 2, 3, 3, 3],
        f"antananarivo{suffix}": [1, 2, 3, 1, 2, 3, 1, 2, 3],
    }
    assert_equal_data(result, expected)


def test_cross_join_non_pandas() -> None:  # pragma: no cover
    _ = pytest.importorskip("modin")
    import modin.pandas as mpd
    import pandas as pd

    data = {"antananarivo": [1, 3, 2]}
    df1 = nw.from_native(mpd.DataFrame(pd.DataFrame(data)), eager_only=True)
    df2 = nw.from_native(mpd.DataFrame(pd.DataFrame(data)), eager_only=True)
    result = df1.join(df2, how="cross")
    expected = {
        "antananarivo": [1, 1, 1, 3, 3, 3, 2, 2, 2],
        "antananarivo_right": [1, 3, 2, 1, 3, 2, 1, 3, 2],
    }
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("join_key", "filter_expr", "expected"),
    [
        (
            ["antananarivo", "bob"],
            (nw.col("bob") < 5),
            {"antananarivo": [2], "bob": [6], "zor ro": [9]},
        ),
        (["bob"], (nw.col("bob") < 5), {"antananarivo": [2], "bob": [6], "zor ro": [9]}),
        (
            ["bob"],
            (nw.col("bob") > 5),
            {"antananarivo": [1, 3], "bob": [4, 4], "zor ro": [7.0, 8.0]},
        ),
    ],
)
def test_anti_join(
    constructor: Constructor,
    join_key: list[str],
    filter_expr: nw.Expr,
    expected: dict[str, list[Any]],
) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))
    other = df.filter(filter_expr)
    result = df.join(other, how="anti", left_on=join_key, right_on=join_key)
    assert_equal_data(result, expected)


@pytest.mark.parametrize(
    ("join_key", "filter_expr", "expected"),
    [
        (
            "antananarivo",
            (nw.col("bob") > 5),
            {"antananarivo": [2], "bob": [6], "zor ro": [9]},
        ),
        (
            ["antananarivo"],
            (nw.col("bob") > 5),
            {"antananarivo": [2], "bob": [6], "zor ro": [9]},
        ),
        (
            ["bob"],
            (nw.col("bob") < 5),
            {"antananarivo": [1, 3], "bob": [4, 4], "zor ro": [7, 8]},
        ),
        (
            ["antananarivo", "bob"],
            (nw.col("bob") < 5),
            {"antananarivo": [1, 3], "bob": [4, 4], "zor ro": [7, 8]},
        ),
    ],
)
def test_semi_join(
    constructor: Constructor,
    join_key: list[str],
    filter_expr: nw.Expr,
    expected: dict[str, list[Any]],
) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))
    other = df.filter(filter_expr)
    result = df.join(other, how="semi", left_on=join_key, right_on=join_key).sort(
        "antananarivo"
    )
    assert_equal_data(result, expected)


@pytest.mark.parametrize("how", ["right"])
def test_join_not_implemented(constructor: Constructor, how: str) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))

    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            f"Only the following join strategies are supported: ('inner', 'left', 'full', 'cross', 'anti', 'semi'); found '{how}'."
        ),
    ):
        df.join(
            df,
            left_on="antananarivo",
            right_on="antananarivo",
            how=how,  # type: ignore[arg-type]
        )


def test_left_join(constructor: Constructor) -> None:
    data_left = {
        "antananarivo": [1.0, 2.0, 3.0],
        "bob": [4.0, 5.0, 6.0],
        "idx": [0.0, 1.0, 2.0],
    }
    data_right = {
        "antananarivo": [1.0, 2.0, 3.0],
        "co": [4.0, 5.0, 7.0],
        "idx": [0.0, 1.0, 2.0],
    }
    df_left = from_native_lazy(constructor(data_left))
    df_right = from_native_lazy(constructor(data_right))
    result = df_left.join(df_right, left_on="bob", right_on="co", how="left")
    result = result.sort("idx")
    result = result.drop("idx_right")
    expected = {
        "antananarivo": [1, 2, 3],
        "bob": [4, 5, 6],
        "idx": [0, 1, 2],
        "antananarivo_right": [1, 2, None],
    }
    result_on_list = df_left.join(df_right, on=["antananarivo", "idx"], how="left")
    result_on_list = result_on_list.sort("idx")
    expected_on_list = {
        "antananarivo": [1, 2, 3],
        "bob": [4, 5, 6],
        "idx": [0, 1, 2],
        "co": [4, 5, 7],
    }
    assert_equal_data(result, expected)
    assert_equal_data(result_on_list, expected_on_list)


def test_left_join_multiple_column(constructor: Constructor) -> None:
    data_left = {"antananarivo": [1, 2, 3], "bob": [4, 5, 6], "idx": [0, 1, 2]}
    data_right = {"antananarivo": [1, 2, 3], "c": [4, 5, 6], "idx": [0, 1, 2]}
    df_left = from_native_lazy(constructor(data_left))
    df_right = from_native_lazy(constructor(data_right))
    result = df_left.join(
        df_right,
        left_on=["antananarivo", "bob"],
        right_on=["antananarivo", "c"],
        how="left",
    )
    result = result.sort("idx")
    result = result.drop("idx_right")
    expected = {"antananarivo": [1, 2, 3], "bob": [4, 5, 6], "idx": [0, 1, 2]}
    assert_equal_data(result, expected)


def test_left_join_overlapping_column(constructor: Constructor) -> None:
    data_left = {
        "antananarivo": [1.0, 2.0, 3.0],
        "bob": [4.0, 5.0, 6.0],
        "d": [1.0, 4.0, 2.0],
        "idx": [0.0, 1.0, 2.0],
    }
    data_right = {
        "antananarivo": [1.0, 2.0, 3.0],
        "c": [4.0, 5.0, 6.0],
        "d": [1.0, 4.0, 2.0],
        "idx": [0.0, 1.0, 2.0],
    }
    df_left = from_native_lazy(constructor(data_left))
    df_right = from_native_lazy(constructor(data_right))
    result = df_left.join(df_right, left_on="bob", right_on="c", how="left").sort("idx")
    result = result.drop("idx_right")
    expected: dict[str, list[Any]] = {
        "antananarivo": [1, 2, 3],
        "bob": [4, 5, 6],
        "d": [1, 4, 2],
        "idx": [0, 1, 2],
        "antananarivo_right": [1, 2, 3],
        "d_right": [1, 4, 2],
    }
    assert_equal_data(result, expected)
    result = df_left.join(df_right, left_on="antananarivo", right_on="d", how="left")
    result = result.sort("idx")
    result = result.drop("idx_right")
    expected = {
        "antananarivo": [1, 2, 3],
        "bob": [4, 5, 6],
        "d": [1, 4, 2],
        "idx": [0, 1, 2],
        "antananarivo_right": [1.0, 3.0, None],
        "c": [4.0, 6.0, None],
    }
    assert_equal_data(result, expected)


@pytest.mark.parametrize("how", ["inner", "left", "semi", "anti"])
def test_join_keys_exceptions(constructor: Constructor, how: JoinStrategy) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))

    with pytest.raises(
        ValueError,
        match=rf"Either \(`left_on` and `right_on`\) or `on` keys should be specified for {how}.",
    ):
        df.join(df, how=how)
    with pytest.raises(
        ValueError,
        match=rf"Either \(`left_on` and `right_on`\) or `on` keys should be specified for {how}.",
    ):
        df.join(df, how=how, left_on="antananarivo")
    with pytest.raises(
        ValueError,
        match=rf"Either \(`left_on` and `right_on`\) or `on` keys should be specified for {how}.",
    ):
        df.join(df, how=how, right_on="antananarivo")
    with pytest.raises(
        ValueError,
        match=f"If `on` is specified, `left_on` and `right_on` should be None for {how}.",
    ):
        df.join(df, how=how, on="antananarivo", right_on="antananarivo")

    with pytest.raises(
        ValueError, match=re.escape("`left_on` and `right_on` must have the same length.")
    ):
        df.join(df, how=how, left_on=["antananarivo", "bob"], right_on="antananarivo")


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (
            "backward",
            {"antananarivo": [1, 5, 10], "val": ["a", "b", "c"], "val_right": [1, 3, 7]},
        ),
        (
            "forward",
            {
                "antananarivo": [1, 5, 10],
                "val": ["a", "b", "c"],
                "val_right": [1, 6, None],
            },
        ),
        (
            "nearest",
            {"antananarivo": [1, 5, 10], "val": ["a", "b", "c"], "val_right": [1, 6, 7]},
        ),
    ],
)
def test_joinasof_numeric(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    strategy: Literal["backward", "forward", "nearest"],
    expected: dict[str, list[Any]],
) -> None:
    if any(x in str(constructor) for x in ("pyarrow_table", "cudf", "pyspark")):
        request.applymarker(pytest.mark.xfail)
    if (
        "duckdb" in str(constructor) or "ibis" in str(constructor)
    ) and strategy == "nearest":
        request.applymarker(pytest.mark.xfail)
    if PANDAS_VERSION < PkgVersion("2.1") and (
        ("pandas_pyarrow" in str(constructor)) or ("pandas_nullable" in str(constructor))
    ):
        request.applymarker(pytest.mark.xfail)
    df = from_native_lazy(
        constructor({"antananarivo": [1, 5, 10], "val": ["a", "b", "c"]})
    ).sort("antananarivo")
    df_right = from_native_lazy(
        constructor({"antananarivo": [1, 2, 3, 6, 7], "val": [1, 2, 3, 6, 7]})
    ).sort("antananarivo")
    result = df.join_asof(
        df_right, left_on="antananarivo", right_on="antananarivo", strategy=strategy
    )
    result_on = df.join_asof(df_right, on="antananarivo", strategy=strategy)
    assert_equal_data(result.sort(by="antananarivo"), expected)
    assert_equal_data(result_on.sort(by="antananarivo"), expected)


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        (
            "backward",
            {
                "datetime": [
                    datetime(2016, 3, 1),
                    datetime(2018, 8, 1),
                    datetime(2019, 1, 1),
                ],
                "population": [82.19, 82.66, 83.12],
                "gdp": [4164, 4566, 4696],
            },
        ),
        (
            "forward",
            {
                "datetime": [
                    datetime(2016, 3, 1),
                    datetime(2018, 8, 1),
                    datetime(2019, 1, 1),
                ],
                "population": [82.19, 82.66, 83.12],
                "gdp": [4411, 4696, 4696],
            },
        ),
        (
            "nearest",
            {
                "datetime": [
                    datetime(2016, 3, 1),
                    datetime(2018, 8, 1),
                    datetime(2019, 1, 1),
                ],
                "population": [82.19, 82.66, 83.12],
                "gdp": [4164, 4696, 4696],
            },
        ),
    ],
)
def test_joinasof_time(
    constructor: Constructor,
    request: pytest.FixtureRequest,
    strategy: Literal["backward", "forward", "nearest"],
    expected: dict[str, list[Any]],
) -> None:
    if any(x in str(constructor) for x in ("pyarrow_table", "cudf", "pyspark")):
        request.applymarker(pytest.mark.xfail)
    if (
        "duckdb" in str(constructor) or "ibis" in str(constructor)
    ) and strategy == "nearest":
        request.applymarker(pytest.mark.xfail)
    if PANDAS_VERSION < PkgVersion("2.1") and ("pandas_pyarrow" in str(constructor)):
        request.applymarker(pytest.mark.xfail)
    df = from_native_lazy(
        constructor(
            {
                "datetime": [
                    datetime(2016, 3, 1),
                    datetime(2018, 8, 1),
                    datetime(2019, 1, 1),
                ],
                "population": [82.19, 82.66, 83.12],
            }
        )
    ).sort("datetime")
    df_right = from_native_lazy(
        constructor(
            {
                "datetime": [
                    datetime(2016, 1, 1),
                    datetime(2017, 1, 1),
                    datetime(2018, 1, 1),
                    datetime(2019, 1, 1),
                    datetime(2020, 1, 1),
                ],
                "gdp": [4164, 4411, 4566, 4696, 4827],
            }
        )
    ).sort("datetime")
    result = df.join_asof(
        df_right, left_on="datetime", right_on="datetime", strategy=strategy
    )
    result_on = df.join_asof(df_right, on="datetime", strategy=strategy)
    assert_equal_data(result.sort(by="datetime"), expected)
    assert_equal_data(result_on.sort(by="datetime"), expected)


def test_joinasof_by(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    if any(x in str(constructor) for x in ("pyarrow_table", "cudf", "pyspark")):
        request.applymarker(pytest.mark.xfail)
    if PANDAS_VERSION < PkgVersion("2.1") and (
        ("pandas_pyarrow" in str(constructor)) or ("pandas_nullable" in str(constructor))
    ):
        request.applymarker(pytest.mark.xfail)
    df = from_native_lazy(
        constructor(
            {
                "antananarivo": [1, 5, 7, 10],
                "bob": ["D", "D", "C", "A"],
                "c": [9, 2, 1, 1],
            }
        )
    ).sort("antananarivo")
    df_right = from_native_lazy(
        constructor(
            {"antananarivo": [1, 4, 5, 8], "bob": ["D", "D", "A", "F"], "d": [1, 3, 4, 1]}
        )
    ).sort("antananarivo")
    result = df.join_asof(df_right, on="antananarivo", by_left="bob", by_right="bob")
    result_by = df.join_asof(df_right, on="antananarivo", by="bob")
    expected = {
        "antananarivo": [1, 5, 7, 10],
        "bob": ["D", "D", "C", "A"],
        "c": [9, 2, 1, 1],
        "d": [1, 3, None, 4],
    }
    assert_equal_data(result.sort(by="antananarivo"), expected)
    assert_equal_data(result_by.sort(by="antananarivo"), expected)


def test_joinasof_duckdb_own_connection() -> None:
    pytest.importorskip("duckdb")
    import duckdb

    con = duckdb.connect()
    lhs = nw.from_native(con.sql("select * from (values (1, 'x'), (5, 'y')) v(a, b)"))
    rhs = nw.from_native(con.sql("select * from (values (0, 10), (4, 40)) v(a, c)"))
    result = lhs.join_asof(rhs, on="a").sort("a")
    assert_equal_data(result, {"a": [1, 5], "b": ["x", "y"], "c": [10, 40]})


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize(
    "method",
    [lambda lf: lf.join_asof(lf, on="a"), lambda lf: lf.unpivot(index="a")],
    ids=["join_asof", "unpivot"],
)
def test_duckdb_file_backed_keeps_no_view(
    tmp_path: Path,
    method: Callable[[nw.LazyFrame[Any]], nw.LazyFrame[Any]],
    *,
    read_only: bool,
) -> None:
    # Both run through a temporary view, which must never be written to the database.
    pytest.importorskip("duckdb")
    import duckdb

    path = str(tmp_path / "file.db")
    with duckdb.connect(path) as con:
        con.sql("create table t as select 1 as a, 2 as b")
    with duckdb.connect(path, read_only=read_only) as con:
        lf = nw.from_native(con.table("t"))
        if DUCKDB_VERSION < PkgVersion("1.5.4"):  # pragma: no cover
            with pytest.raises(NotImplementedError, match=r"'duckdb>=1\.5\.4'"):
                method(lf)
        else:
            assert method(lf).collect().shape == (1, 3)
    with duckdb.connect(path) as con:
        assert con.sql("select * from duckdb_views() where not internal").fetchall() == []


@pytest.mark.parametrize(
    "method",
    [lambda lf: lf.join_asof(lf, on="a"), lambda lf: lf.unpivot(index="a")],
    ids=["join_asof", "unpivot"],
)
@pytest.mark.thread_unsafe(
    reason="counts views on the process-global duckdb default connection"
)
def test_duckdb_default_connection_keeps_no_view(
    method: Callable[[nw.LazyFrame[Any]], nw.LazyFrame[Any]],
) -> None:
    # Views from `rel.query` live until the connection closes on duckdb<2.0, so frames
    # on the default connection must keep going through `duckdb.sql`.
    pytest.importorskip("duckdb")
    import duckdb

    def n_views() -> int:
        rel = duckdb.sql("select count(*) from duckdb_views() where not internal")
        assert rel is not None
        return int(rel.fetchall()[0][0])

    before = n_views()
    rel = duckdb.sql("select 1 as a, 2 as b")
    assert rel is not None
    assert method(nw.from_native(rel)).collect().shape == (1, 3)
    assert n_views() == before


def test_joinasof_duckdb_table_named_rhs() -> None:
    # The right frame is found by replacement scan, which a same-named table would shadow.
    pytest.importorskip("duckdb")
    import duckdb

    con = duckdb.connect()
    con.sql("create table rhs as select 1 as a, -1 as c")
    lhs = nw.from_native(con.sql("select * from (values (1, 'x'), (5, 'y')) v(a, b)"))
    rhs = nw.from_native(con.sql("select * from (values (1, 10), (4, 40)) v(a, c)"))
    result = lhs.join_asof(rhs, on="a").sort("a")
    assert_equal_data(result, {"a": [1, 5], "b": ["x", "y"], "c": [10, 40]})


def test_joinasof_suffix(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if any(x in str(constructor) for x in ("pyarrow_table", "cudf", "pyspark")):
        request.applymarker(pytest.mark.xfail)
    if PANDAS_VERSION < PkgVersion("2.1") and (
        ("pandas_pyarrow" in str(constructor)) or ("pandas_nullable" in str(constructor))
    ):
        request.applymarker(pytest.mark.xfail)
    df = from_native_lazy(
        constructor({"antananarivo": [1, 5, 10], "val": ["a", "b", "c"]})
    ).sort("antananarivo")
    df_right = from_native_lazy(
        constructor({"antananarivo": [1, 2, 3, 6, 7], "val": [1, 2, 3, 6, 7]})
    ).sort("antananarivo")
    result = df.join_asof(
        df_right, left_on="antananarivo", right_on="antananarivo", suffix="_y"
    )
    expected = {"antananarivo": [1, 5, 10], "val": ["a", "b", "c"], "val_y": [1, 3, 7]}
    assert_equal_data(result.sort(by="antananarivo"), expected)


@pytest.mark.parametrize("strategy", ["back", "furthest"])
def test_joinasof_not_implemented(
    constructor: Constructor, strategy: Literal["backward", "forward"]
) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))

    with pytest.raises(
        NotImplementedError,
        match=rf"Only the following strategies are supported: \('backward', 'forward', 'nearest'\); found '{strategy}'.",
    ):
        df.join_asof(
            df, left_on="antananarivo", right_on="antananarivo", strategy=strategy
        )


def test_joinasof_keys_exceptions(constructor: Constructor) -> None:
    data = {"antananarivo": [1, 3, 2], "bob": [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = from_native_lazy(constructor(data))

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Either (`left_on` and `right_on`) or `on` keys should be specified."
        ),
    ):
        df.join_asof(df, left_on="antananarivo")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Either (`left_on` and `right_on`) or `on` keys should be specified."
        ),
    ):
        df.join_asof(df, right_on="antananarivo")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Either (`left_on` and `right_on`) or `on` keys should be specified."
        ),
    ):
        df.join_asof(df)
    with pytest.raises(
        ValueError,
        match=re.escape("If `on` is specified, `left_on` and `right_on` should be None."),
    ):
        df.join_asof(
            df, left_on="antananarivo", right_on="antananarivo", on="antananarivo"
        )
    with pytest.raises(
        ValueError,
        match=re.escape("If `on` is specified, `left_on` and `right_on` should be None."),
    ):
        df.join_asof(df, left_on="antananarivo", on="antananarivo")
    with pytest.raises(
        ValueError,
        match=re.escape("If `on` is specified, `left_on` and `right_on` should be None."),
    ):
        df.join_asof(df, right_on="antananarivo", on="antananarivo")


ON = "antananarivo"
BY = "bob"


@pytest.mark.parametrize(
    ("on", "by_left", "by_right", "by", "message"),
    [
        (ON, BY, BY, BY, r"If.+by.+by_left.+by_right.+should be None"),
        (ON, BY, None, None, r"not.+by_left.+or.+by_right.+need.+both"),
        (ON, None, BY, None, r"not.+by_left.+or.+by_right.+need.+both"),
        (ON, BY, None, BY, r"If.+by.+by_left.+by_right.+should be None"),
        (ON, None, BY, BY, r"If.+by.+by_left.+by_right.+should be None"),
        (ON, [ON, BY], [ON], None, r"by_left.+by_right.+same.+length"),
    ],
)
def test_joinasof_by_exceptions(
    constructor: Constructor,
    on: str | None,
    by_left: str | list[str] | None,
    by_right: str | list[str] | None,
    by: str | list[str] | None,
    message: str,
) -> None:
    data = {ON: [1, 3, 2], BY: [4, 4, 6], "zor ro": [7.0, 8.0, 9.0]}
    df = nw.from_native(constructor(data))
    if isinstance(df, nw.LazyFrame):
        with pytest.raises(ValueError, match=message):
            df.join_asof(df, on=on, by_left=by_left, by_right=by_right, by=by)
    else:
        with pytest.raises(ValueError, match=message):
            df.join_asof(df, on=on, by_left=by_left, by_right=by_right, by=by)


def test_join_duplicate_column_names(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.26"):
        pytest.skip()
    if "dask" in str(constructor) and find_spec("narwhals_dask") is None:
        request.applymarker(
            pytest.mark.xfail(reason="Built-in Dask is frozen; fixed in narwhals-dask")
        )
    data = {"a": [1, 2, 3, 4, 5], "b": [6, 6, 6, 6, 6]}
    df = nw.from_native(constructor(data))
    if isinstance(df, nw.LazyFrame):
        with pytest.raises(nw.exceptions.DuplicateError):
            df.join(df, on=["a"]).join(df, on=["a"]).collect()
    else:
        with pytest.raises(nw.exceptions.DuplicateError):
            df.join(df, on=["a"]).join(df, on=["a"])


@pytest.mark.parametrize("how", ["inner", "left", "full", "cross"])
def test_join_duplicate_column_names_strategies(
    constructor: Constructor, request: pytest.FixtureRequest, how: JoinStrategy
) -> None:
    if "polars" in str(constructor) and POLARS_VERSION < PkgVersion("1.26"):
        pytest.skip(
            reason="Polars<1.26 does not raise DuplicateError on join duplicate columns"
        )
    if (
        "duckdb" in str(constructor)
        and DUCKDB_VERSION < PkgVersion("1.1.4")
        and how == "cross"
    ):
        pytest.skip(reason="DuckDB<1.1.4 does not support cross join")
    if "dask" in str(constructor) and find_spec("narwhals_dask") is None:
        request.applymarker(
            pytest.mark.xfail(reason="Built-in Dask is frozen; fixed in narwhals-dask")
        )
    left = nw.from_native(constructor({"a": [1, 2], "b": [3, 4], "b_right": [5, 6]}))
    right = nw.from_native(constructor({"a": [1, 2], "b": [7, 8]}))
    on = None if how == "cross" else "a"
    if isinstance(left, nw.LazyFrame):
        assert isinstance(right, nw.LazyFrame)
        with pytest.raises(nw.exceptions.DuplicateError):
            left.join(right, on=on, how=how).collect()
    else:
        assert isinstance(right, nw.DataFrame)
        with pytest.raises(nw.exceptions.DuplicateError):
            left.join(right, on=on, how=how)


def test_join_asof_duplicate_column_names(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if any(x in str(constructor) for x in ("pyarrow_table", "pyspark", "sqlframe")):
        pytest.skip(reason="join_asof not supported or unavailable")
    if "dask" in str(constructor) and find_spec("narwhals_dask") is None:
        request.applymarker(
            pytest.mark.xfail(reason="Built-in Dask is frozen; fixed in narwhals-dask")
        )
    left = nw.from_native(
        constructor({"a": [1, 2], "b": [3, 4], "b_right": [5, 6]})
    ).sort("a")
    right = nw.from_native(constructor({"a": [1, 2], "b": [7, 8]})).sort("a")
    if isinstance(left, nw.LazyFrame):
        assert isinstance(right, nw.LazyFrame)
        with pytest.raises(nw.exceptions.DuplicateError):
            left.join_asof(right, on="a").collect()
        with pytest.raises(nw.exceptions.DuplicateError):
            left.join_asof(right, on="a").sort("a").collect()
    else:
        assert isinstance(right, nw.DataFrame)
        with pytest.raises(nw.exceptions.DuplicateError):
            left.join_asof(right, on="a")


def test_join_asof_duckdb_duplicate_keeps_no_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("duckdb")
    import duckdb

    import narwhals._duckdb.dataframe as duckdb_df

    calls: list[Any] = []
    monkeypatch.setattr(duckdb_df, "temporary_view_name", calls.append)
    with duckdb.connect() as con:
        lhs = nw.from_native(con.sql("select 1 as a, 2 as b, 3 as b_right"))
        rhs = nw.from_native(con.sql("select 1 as a, 4 as b"))
        with pytest.raises(nw.exceptions.DuplicateError):
            lhs.join_asof(rhs, on="a")
        assert con.sql("select * from duckdb_views() where not internal").fetchall() == []
    assert not calls


@pytest.mark.parametrize("how", ["inner", "left"])
def test_join_key_suffix_in_left(constructor: Constructor, how: JoinStrategy) -> None:
    left = from_native_lazy(constructor({"a": [1, 2], "a_right": [10, 20]}))
    right = from_native_lazy(constructor({"a": [1, 2], "c": [30, 40]}))
    result = left.join(right, on="a", how=how).sort("a")
    assert_equal_data(result, {"a": [1, 2], "a_right": [10, 20], "c": [30, 40]})


def test_left_join_key_suffix_in_right(constructor: Constructor) -> None:
    left = from_native_lazy(constructor({"a": [1, 2], "c": [10, 20]}))
    right = from_native_lazy(constructor({"a": [1, 2], "a_right": [30, 40]}))
    result = left.join(right, on="a", how="left").sort("a")
    assert_equal_data(result, {"a": [1, 2], "c": [10, 20], "a_right": [30, 40]})


def test_left_join_different_keys_with_suffix_collision(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "dask" in str(constructor) and find_spec("narwhals_dask") is None:
        request.applymarker(
            pytest.mark.xfail(reason="Built-in Dask is frozen; fixed in narwhals-dask")
        )
    left = from_native_lazy(
        constructor({"a": [1, 2], "b": [10, 20], "b_right": [100, 200]})
    )
    right = from_native_lazy(constructor({"b": [1, 2], "x": [30, 40]}))
    result = left.join(right, left_on="a", right_on="b", how="left").sort("a")
    assert_equal_data(
        result, {"a": [1, 2], "b": [10, 20], "b_right": [100, 200], "x": [30, 40]}
    )


@pytest.mark.parametrize("how", ["inner", "left"])
def test_join_empty_suffix_no_overlap(
    constructor: Constructor, how: JoinStrategy
) -> None:
    left = from_native_lazy(constructor({"a": [1, 2], "x": [3, 4]}))
    right = from_native_lazy(constructor({"a": [1, 2], "y": [5, 6]}))
    result = left.join(right, on="a", how=how, suffix="").sort("a")
    assert_equal_data(result, {"a": [1, 2], "x": [3, 4], "y": [5, 6]})


@pytest.mark.parametrize("how", ["inner", "left"])
def test_join_repeated_left_keys(
    constructor: Constructor, request: pytest.FixtureRequest, how: JoinStrategy
) -> None:
    if "pyspark" in str(constructor) and "sqlframe" not in str(constructor):
        pytest.skip(reason="PySpark raises AnalysisException on repeated left keys")
    if "sqlframe" in str(constructor):
        request.applymarker(
            pytest.mark.xfail(
                raises=AssertionError,
                strict=True,
                reason="pre-existing sqlframe duplicate-alias join result on HEAD",
            )
        )
    left = from_native_lazy(constructor({"a": [1, 2]}))
    right = from_native_lazy(constructor({"b": [1, 2], "c": [1, 3], "x": [10, 20]}))
    result_df = (
        left.join(right, left_on=["a", "a"], right_on=["b", "c"], how=how)
        .sort("a")
        .collect()
    )
    if how == "inner" and any(
        x in str(constructor) for x in ("pandas", "modin", "cudf", "dask", "ibis")
    ):
        expected: dict[str, list[Any]] = {"a": [1], "b": [1], "c": [1], "x": [10]}
    elif how == "inner":
        expected = {"a": [1], "x": [10]}
    else:
        expected = {"a": [1, 2], "x": [10, None]}
    assert len(result_df) == len(expected["a"])
    assert_equal_data(result_df, expected)


def test_join_asof_by_different_keys_colliding_with_left(
    constructor: Constructor,
) -> None:
    if not any(x in str(constructor) for x in ("polars", "duckdb", "ibis")):
        pytest.skip(reason="pandas/dask retain by_right on by_left != by_right")
    left = from_native_lazy(
        constructor({"a": [1, 2], "g": [1, 1], "h": [10, 20], "v": [100, 200]})
    ).sort("a")
    right = from_native_lazy(constructor({"a": [1, 2], "h": [1, 1], "w": [30, 40]})).sort(
        "a"
    )
    assert_equal_data(
        left.join_asof(right, on="a", by_left="g", by_right="h").sort("a"),
        {"a": [1, 2], "g": [1, 1], "h": [10, 20], "v": [100, 200], "w": [30, 40]},
    )

    left_swapped = from_native_lazy(
        constructor({"a": [1, 2], "g": [1, 1], "k": [2, 2], "v": [100, 200]})
    ).sort("a")
    right_swapped = from_native_lazy(
        constructor({"a": [1, 2], "k": [1, 1], "g": [2, 2], "w": [30, 40]})
    ).sort("a")
    assert_equal_data(
        left_swapped.join_asof(
            right_swapped, on="a", by_left=["g", "k"], by_right=["k", "g"]
        ).sort("a"),
        {"a": [1, 2], "g": [1, 1], "k": [2, 2], "v": [100, 200], "w": [30, 40]},
    )


def test_join_asof_key_suffix_and_empty_suffix(constructor: Constructor) -> None:
    if any(
        x in str(constructor) for x in ("pyarrow_table", "cudf", "pyspark", "sqlframe")
    ):
        pytest.skip(reason="join_asof not supported or unavailable")
    if PANDAS_VERSION < PkgVersion("2.1") and (
        ("pandas_pyarrow" in str(constructor)) or ("pandas_nullable" in str(constructor))
    ):
        pytest.skip(
            reason="pandas<2.1 merge_asof does not support nullable or pyarrow dtypes"
        )
    left_a = from_native_lazy(constructor({"a": [1, 2], "a_right": [10, 20]})).sort("a")
    right_a = from_native_lazy(constructor({"a": [1, 2], "c": [30, 40]})).sort("a")
    assert_equal_data(
        left_a.join_asof(right_a, on="a").sort("a"),
        {"a": [1, 2], "a_right": [10, 20], "c": [30, 40]},
    )

    left_by = from_native_lazy(
        constructor({"a": [1, 2], "g": [1, 1], "g_right": [10, 20]})
    ).sort("a")
    right_by = from_native_lazy(
        constructor({"a": [1, 2], "g": [1, 1], "c": [30, 40]})
    ).sort("a")
    assert_equal_data(
        left_by.join_asof(right_by, on="a", by="g").sort("a"),
        {"a": [1, 2], "g": [1, 1], "g_right": [10, 20], "c": [30, 40]},
    )

    left_empty = from_native_lazy(constructor({"a": [1, 2], "x": [3, 4]})).sort("a")
    right_empty = from_native_lazy(constructor({"a": [1, 2], "y": [5, 6]})).sort("a")
    assert_equal_data(
        left_empty.join_asof(right_empty, on="a", suffix="").sort("a"),
        {"a": [1, 2], "x": [3, 4], "y": [5, 6]},
    )


def test_join_same_laziness(constructor: Constructor) -> None:
    pytest.importorskip("polars")
    import polars as pl

    data_left = {"id": [1, 2, 3], "age": [25, 30, 35]}
    data_right = {"id": [2, 3, 4], "active": [False, True, True]}
    frame = nw.from_native(constructor(data_left))
    df_pl = pl.DataFrame(data_right)
    frame_pl: pl.DataFrame | pl.LazyFrame
    if isinstance(frame, nw.DataFrame):
        msg = r"Expected.+\.DataFrame.+got.+\.LazyFrame"
        frame_pl = df_pl.lazy()
    else:
        msg = r"Expected.+\.LazyFrame.+got.+\.DataFrame"
        frame_pl = df_pl
    other = nw.from_native(frame_pl)
    with pytest.raises(TypeError, match=msg):
        frame.join(other, on="id")  # type: ignore[arg-type]


# fmt: off
@pytest.mark.parametrize(
    ("how", "expected"),
    [
        ("inner", {"a": [1], "b": [1], "x": [1], "y": [1.2]}),
        (
            "left",
            {
                "a": [1, 1, None, None],
                "b": [1, None, 5, None],
                "x": [1, 2, 3, 4],
                "y": [1.2, None, None, None],
            },
        ),
        (
            "full",
            {
                "a": [1, 1, None, None, None, None, None],
                "b": [1, None, 5, None, None, None, None],
                "x": [1, 2, 3, 4, None, None, None],
                "a_right": [1, None, None, None, 1, None, None],
                "b_right": [1, None, None, None, None, 5, None],
                "y": [1.2, None, None, None, 3.4, 5.6, 7.8],
            },
        ),
        (
            "cross",
            {
                "a": [1, 1, 1, 1, 1, 1, 1, 1, None, None, None, None, None, None, None, None],
                "b": [ 1, 1, 1, 1, None, None, None, None, 5, 5, 5, 5, None, None, None, None],
                "x": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
                "a_right": [ 1, 1, None, None, 1, 1, None, None, 1, 1, None, None, 1, 1, None, None],
                "b_right": [ 1, None, 5, None, 1, None, 5, None, 1, None, 5, None, 1, None, 5, None],
                "y": [ 1.2, 3.4, 5.6, 7.8, 1.2, 3.4, 5.6, 7.8, 1.2, 3.4, 5.6, 7.8, 1.2, 3.4, 5.6, 7.8],
            },

        ),
        ("semi", {"a": [1], "b": [1], "x": [1]}),
        ("anti", {"a": [1, None, None], "b": [None, 5, None], "x": [2, 3, 4]}),
    ],
)
def test_join_on_null_values(
    constructor: Constructor, how: JoinStrategy, expected: dict[str, list[Any]]
) -> None:
    if "duckdb" in str(constructor) and DUCKDB_VERSION < PkgVersion("1.1.4") and how=="cross":
        pytest.skip()
    # See https://github.com/narwhals-dev/narwhals/issues/3307
    keys = {"a": [1, 1, None, None], "b": [1, None, 5, None]}
    data_left = {**keys, "x": [1, 2, 3, 4]}
    data_right = {**keys, "y": [1.2, 3.4, 5.6, 7.8]}

    df_left = from_native_lazy(constructor(data_left))
    df_right = from_native_lazy(constructor(data_right))

    on = None if how == "cross" else list(keys)
    sort_by = ["a", "x", "y"] if how in {"cross", "full"} else ["a", "x"]
    result = df_left.join(df_right, on=on, how=how).sort(sort_by, nulls_last=True)
    assert_equal_data(result, expected)
# fmt: on


@pytest.mark.parametrize(
    ("how", "expected"),
    [("semi", {"a": [1], "x": [10]}), ("anti", {"a": [2, None], "x": [20, 30]})],
)
def test_join_on_null_values_single_key(
    constructor: Constructor, how: JoinStrategy, expected: dict[str, list[Any]]
) -> None:
    # Single-key semi/anti join: nulls must not match nulls. Polars < 0.20.22
    # incorrectly matched `null == null` here (the two-key case in
    # `test_join_on_null_values` only triggers it on 0.20.21).
    # See https://github.com/narwhals-dev/narwhals/issues/3307
    df_left = from_native_lazy(constructor({"a": [1, 2, None], "x": [10, 20, 30]}))
    df_right = from_native_lazy(constructor({"a": [1, None], "y": [1.2, 3.4]}))

    result = df_left.join(df_right, on="a", how=how).sort("a", nulls_last=True)
    assert_equal_data(result, expected)


@pytest.mark.filterwarnings(
    "ignore:.*Merging dataframes with merge column data type mismatches:UserWarning:dask"
)
def test_full_join_with_overlapping_non_key_columns_and_nulls(
    constructor: Constructor,
) -> None:
    data_left = {
        "id": [1, 2, 3],
        "shared_col": ["a", "b", "c"],  # Overlapping, not a join key
        "left_only": [10, 20, 30],
    }
    data_right = {
        "id": [2, 3, None],  # Has null in join key
        "shared_col": ["x", "y", "z"],  # Overlapping, not a join key
        "right_only": [100, 200, 300],
    }

    df_left = from_native_lazy(constructor(data_left))
    df_right = from_native_lazy(constructor(data_right))

    result = df_left.join(df_right, on="id", how="full", suffix="_r").sort(
        "id", nulls_last=True
    )

    expected = {
        "id": [1, 2, 3, None],
        "shared_col": ["a", "b", "c", None],
        "left_only": [10, 20, 30, None],
        "id_r": [None, 2, 3, None],
        "shared_col_r": [None, "x", "y", "z"],
        "right_only": [None, 100, 200, 300],
    }

    assert_equal_data(result, expected)


def test_join_on_strings(constructor: Constructor) -> None:
    df_l = nw.from_native(constructor({"a": ["one", "two", "two"]})).lazy()
    df_r = nw.from_native(constructor({"a": ["one", "two"], "b": [5, 6]})).lazy()
    result = df_l.join(df_r, on="a").sort("a")
    expected = {"a": ["one", "two", "two"], "b": [5, 6, 6]}
    assert_equal_data(result, expected)
