from __future__ import annotations

import narwhals as nw
from tests.utils import Constructor, assert_equal_data


def test_meanh(constructor: Constructor) -> None:
    data = {"a": [1, 3, None, None], "b": [4, None, 6, None]}
    df = nw.from_native(constructor(data))
    mean = nw.mean_horizontal(nw.col("a"), nw.col("b"))
    # `assert_equal_data` treats NaN and None as equal, so check `is_null` explicitly
    result = df.select(horizontal_mean=mean, is_null=mean.is_null())
    expected = {
        "horizontal_mean": [2.5, 3.0, 6.0, None],
        "is_null": [False, False, False, True],
    }
    assert_equal_data(result, expected)


def test_meanh_with_literal(constructor: Constructor) -> None:
    data = {"a": [1, 3, None, None], "b": [4, None, 6, None]}
    df = nw.from_native(constructor(data))
    result = df.select(horizontal_mean=nw.mean_horizontal(nw.lit(1), "a", nw.col("b")))
    expected = {"horizontal_mean": [2.0, 2.0, 3.5, 1.0]}
    assert_equal_data(result, expected)


def test_meanh_all(constructor: Constructor) -> None:
    data = {"a": [2, 4, 6], "b": [10, 20, 30]}
    df = nw.from_native(constructor(data))
    result = df.select(nw.mean_horizontal(nw.all()))
    expected = {"a": [6, 12, 18]}
    assert_equal_data(result, expected)
    result = df.select(c=nw.mean_horizontal(nw.all()))
    expected = {"c": [6, 12, 18]}
    assert_equal_data(result, expected)


def test_meanh_small_integers_do_not_overflow(constructor: Constructor) -> None:
    data = {"a": [100, 120], "b": [100, 100]}
    df = nw.from_native(constructor(data)).with_columns(nw.col("a", "b").cast(nw.Int8))
    result = df.select(c=nw.mean_horizontal("a", "b"))
    expected = {"c": [100.0, 110.0]}
    assert_equal_data(result, expected)
