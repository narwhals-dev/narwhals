from __future__ import annotations

import pytest

import narwhals as nw
import narwhals.selectors as cs
from tests.utils import Constructor, assert_equal_data


def _skip_unless_spark_like(constructor: Constructor) -> None:
    if not any(x in str(constructor) for x in ("pyspark", "sqlframe")):
        pytest.skip("Spark-like specific test")


def test_spark_like_dotted_and_backtick_columns(constructor: Constructor) -> None:
    _skip_unless_spark_like(constructor)
    lf = nw.from_native(
        constructor(
            {
                "a": [1, 2, 1],
                "d": [100, 200, 300],
                "cd": [10, 20, 10],
                "efg": [1.0, 2.0, 3.0],
            }
        )
    ).rename({"cd": "c.d", "efg": "e`f.g"})

    # select by name, nw.col, nth, and selector
    assert_equal_data(
        lf.select("c.d", "e`f.g").sort("c.d", "e`f.g"),
        {"c.d": [10, 10, 20], "e`f.g": [1.0, 3.0, 2.0]},
    )
    assert_equal_data(
        lf.select(nw.col("c.d"), nw.col("e`f.g")).sort("c.d", "e`f.g"),
        {"c.d": [10, 10, 20], "e`f.g": [1.0, 3.0, 2.0]},
    )
    assert_equal_data(
        lf.select(nw.nth(2, 3)).sort("c.d", "e`f.g"),
        {"c.d": [10, 10, 20], "e`f.g": [1.0, 3.0, 2.0]},
    )
    assert_equal_data(
        lf.select(cs.matches(r"\.")).sort("c.d", "e`f.g"),
        {"c.d": [10, 10, 20], "e`f.g": [1.0, 3.0, 2.0]},
    )
    assert_equal_data(
        lf.select(cs.numeric()).sort("a", "d", "c.d", "e`f.g"),
        {
            "a": [1, 1, 2],
            "d": [100, 300, 200],
            "c.d": [10, 10, 20],
            "e`f.g": [1.0, 3.0, 2.0],
        },
    )

    # with_columns (replacing dotted/backtick columns in-place), filter, sort, top_k
    assert_equal_data(
        lf.with_columns(
            nw.col("c.d") + 1,
            (nw.col("e`f.g") * 2).alias("e`f.g"),
            (nw.col("e`f.g") * 2).alias("x.y"),
        )
        .filter(nw.col("c.d") > 10)
        .sort("c.d", "x.y"),
        {
            "a": [1, 1, 2],
            "d": [100, 300, 200],
            "c.d": [11, 11, 21],
            "e`f.g": [2.0, 6.0, 4.0],
            "x.y": [2.0, 6.0, 4.0],
        },
    )
    assert_equal_data(
        lf.top_k(1, by="c.d"), {"a": [2], "d": [200], "c.d": [20], "e`f.g": [2.0]}
    )

    # group_by().agg (with and without agg expressions, and drop_null_keys)
    assert_equal_data(
        lf.group_by("c.d", drop_null_keys=True).agg(nw.col("e`f.g").sum()).sort("c.d"),
        {"c.d": [10, 20], "e`f.g": [4.0, 2.0]},
    )
    assert_equal_data(lf.group_by("c.d").agg().sort("c.d"), {"c.d": [10, 20]})

    # unique
    assert_equal_data(
        lf.unique(subset=["c.d"], keep="last", order_by=["e`f.g"])
        .select("c.d", "e`f.g")
        .sort("c.d"),
        {"c.d": [10, 20], "e`f.g": [3.0, 2.0]},
    )

    # rename, drop, with_row_index, over
    assert_equal_data(
        lf.rename({"c.d": "renamed.col", "e`f.g": "plain"})
        .select("renamed.col", "plain")
        .sort("renamed.col", "plain"),
        {"renamed.col": [10, 10, 20], "plain": [1.0, 3.0, 2.0]},
    )
    assert_equal_data(
        lf.drop("a", "c.d").with_columns(nw.col("d") + 1).sort("d"),
        {"d": [101, 201, 301], "e`f.g": [1.0, 2.0, 3.0]},
    )
    assert_equal_data(
        lf.with_row_index("idx", order_by="c.d").select("idx", "c.d").sort("idx"),
        {"idx": [0, 1, 2], "c.d": [10, 10, 20]},
    )
    assert_equal_data(
        lf.with_columns(
            nw.col("e`f.g").cum_sum().over("c.d", order_by="e`f.g").alias("win"),
            nw.col("e`f.g").sum().over("c.d").alias("win_sum"),
        )
        .select("c.d", "win", "win_sum")
        .sort("c.d", "win"),
        {"c.d": [10, 10, 20], "win": [1.0, 4.0, 2.0], "win_sum": [4.0, 4.0, 2.0]},
    )

    # unpivot (including follow-up with_columns and dotted/backtick variable names)
    assert_equal_data(
        lf.select("a", "c.d", "e`f.g")
        .unpivot(on=["c.d", "e`f.g"], index=["a"])
        .with_columns(nw.col("a") + 10)
        .sort("a", "variable", "value"),
        {
            "a": [11, 11, 11, 11, 12, 12],
            "variable": ["c.d", "c.d", "e`f.g", "e`f.g", "c.d", "e`f.g"],
            "value": [10.0, 10.0, 1.0, 3.0, 20.0, 2.0],
        },
    )
    assert_equal_data(
        lf.select("a", "c.d")
        .unpivot(on=["c.d"], index=["a"], variable_name="v`x.y", value_name="val.col")
        .sort("a", "val.col"),
        {"a": [1, 1, 2], "v`x.y": ["c.d", "c.d", "c.d"], "val.col": [10, 10, 20]},
    )


def test_spark_like_join_and_drop_nulls_dotted(constructor: Constructor) -> None:
    _skip_unless_spark_like(constructor)
    left = (
        nw.from_native(constructor({"cd": [1, 2, None], "efg": [10, 20, 30]}))
        .lazy()
        .rename({"cd": "c.d", "efg": "e`f.g"})
    )
    right = (
        nw.from_native(constructor({"cd": [1, 3, None], "rv": [100, 300, 400]}))
        .lazy()
        .rename({"cd": "c.d", "rv": "r.v"})
    )

    assert_equal_data(
        left.drop_nulls(subset=["c.d"]).sort("c.d"), {"c.d": [1, 2], "e`f.g": [10, 20]}
    )
    assert_equal_data(
        left.join(right, on="c.d", how="inner").sort("c.d"),
        {"c.d": [1], "e`f.g": [10], "r.v": [100]},
    )
    assert_equal_data(
        left.join(right, on="c.d", how="left").sort("c.d", nulls_last=True),
        {"c.d": [1, 2, None], "e`f.g": [10, 20, 30], "r.v": [100, None, None]},
    )
    assert_equal_data(
        left.join(right, on="c.d", how="full").sort(
            "c.d", "c.d_right", "e`f.g", "r.v", nulls_last=True
        ),
        {
            "c.d": [1, 2, None, None, None],
            "e`f.g": [10, 20, None, 30, None],
            "c.d_right": [1, None, 3, None, None],
            "r.v": [100, None, 300, None, 400],
        },
    )
    assert_equal_data(
        left.join(
            right.rename({"c.d": "r.k"}), left_on="c.d", right_on="r.k", how="inner"
        ).sort("c.d"),
        {"c.d": [1], "e`f.g": [10], "r.v": [100]},
    )
    assert_equal_data(
        left.filter(nw.col("c.d") == 1)
        .join(right.filter(nw.col("c.d") == 3), how="cross")
        .with_columns(nw.col("c.d") + 10)
        .select("c.d", "c.d_right", "r.v"),
        {"c.d": [11], "c.d_right": [3], "r.v": [300]},
    )
    assert_equal_data(
        left.join(right, on="c.d", how="semi").sort("c.d"), {"c.d": [1], "e`f.g": [10]}
    )
    assert_equal_data(
        left.join(right, on="c.d", how="anti").sort("c.d", nulls_last=True),
        {"c.d": [2, None], "e`f.g": [20, 30]},
    )


def test_spark_like_explode_dotted(constructor: Constructor) -> None:
    _skip_unless_spark_like(constructor)
    lf = nw.from_native(constructor({"a": [1, 2], "cd": [[10, 20], None]})).rename(
        {"cd": "c.d"}
    )
    assert_equal_data(
        lf.explode("c.d").sort("a", "c.d", nulls_last=True),
        {"a": [1, 1, 2], "c.d": [10, 20, None]},
    )


def test_spark_like_unique_keep_none_ordered(constructor: Constructor) -> None:
    _skip_unless_spark_like(constructor)
    lf = nw.from_native(constructor({"cd": [1, 1, 2], "ef": [1, 2, 3]})).rename(
        {"cd": "c.d", "ef": "e.f"}
    )
    assert_equal_data(
        lf.unique(subset=["c.d"], keep="none", order_by=["e.f"]), {"c.d": [2], "e.f": [3]}
    )
    assert_equal_data(
        lf.unique(subset=["c.d"], keep="first", order_by=["e.f"]).sort("c.d"),
        {"c.d": [1, 2], "e.f": [1, 3]},
    )
    assert_equal_data(
        lf.unique(subset=["c.d"], keep="last", order_by=["e.f"]).sort("c.d"),
        {"c.d": [1, 2], "e.f": [2, 3]},
    )


def test_spark_like_unpivot_mixed_case(constructor: Constructor) -> None:
    _skip_unless_spark_like(constructor)
    lf = nw.from_native(
        constructor({"id": [0], "a": [1], "Mixed": [2], "mc": [3], "uc": [4]})
    ).rename({"mc": "Mixed.Col", "uc": "Upper`Col"})
    assert_equal_data(
        lf.unpivot(on=["a", "Mixed", "Mixed.Col", "Upper`Col"], index=["id"]).sort(
            "id", "value"
        ),
        {
            "id": [0, 0, 0, 0],
            "variable": ["a", "Mixed", "Mixed.Col", "Upper`Col"],
            "value": [1, 2, 3, 4],
        },
    )
