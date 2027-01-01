from __future__ import annotations

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from narwhals._utils import _is_eager_namespace
from narwhals.exceptions import ColumnNotFoundError, DuplicateError, ShapeError
from tests.utils import (
    PANDAS_VERSION,
    PYARROW_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    maybe_collect,
)


def test_with_columns_int_col_name_pandas() -> None:
    pytest.importorskip("pandas")
    import numpy as np
    import pandas as pd

    np_matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    df = pd.DataFrame(np_matrix, dtype="int64")
    nw_df = nw.from_native(df, eager_only=True)
    result = nw_df.with_columns(nw_df.get_column(1).alias(4)).pipe(nw.to_native)  # type: ignore[arg-type]
    expected = pd.DataFrame(
        {0: [1, 4, 7], 1: [2, 5, 8], 2: [3, 6, 9], 4: [2, 5, 8]}, dtype="int64"
    )
    pd.testing.assert_frame_equal(result, expected)


def test_with_columns_order(constructor: Constructor) -> None:
    data = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.0, 8.0, 9.0]}
    df = nw.from_native(constructor(data))
    result = df.with_columns(nw.col("a") + 1, d=nw.col("a") - 1)
    assert result.collect_schema().names() == ["a", "b", "z", "d"]
    expected = {"a": [2, 4, 3], "b": [4, 4, 6], "z": [7.0, 8.0, 9.0], "d": [0, 2, 1]}
    assert_equal_data(result, expected)


def test_with_columns_empty(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.0, 8.0, 9.0]}
    df = nw.from_native(constructor_eager(data))
    result = df.select().with_columns()
    assert_equal_data(result, {})


def test_select_with_columns_empty_lazy(constructor: Constructor) -> None:
    data = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.0, 8.0, 9.0]}
    df = nw.from_native(constructor(data)).lazy()
    with pytest.raises(ValueError, match="At least one"):
        df.with_columns()
    with pytest.raises(ValueError, match="At least one"):
        df.select()


def test_with_columns_order_single_row(constructor: Constructor) -> None:
    data = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.0, 8.0, 9.0], "i": [0, 1, 2]}
    df = nw.from_native(constructor(data)).filter(nw.col("i") < 1).drop("i")
    result = df.with_columns(nw.col("a") + 1, d=nw.col("a") - 1)
    assert result.collect_schema().names() == ["a", "b", "z", "d"]
    expected = {"a": [2], "b": [4], "z": [7.0], "d": [0]}
    assert_equal_data(result, expected)


def test_with_columns_dtypes_single_row(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    if "pyarrow_table" in str(constructor) and PYARROW_VERSION < PkgVersion("15"):
        pytest.skip()
    if (
        ("pyspark" in str(constructor))
        or "duckdb" in str(constructor)
        or "ibis" in str(constructor)
    ):
        request.applymarker(pytest.mark.xfail)
    data = {"a": ["foo"]}
    df = nw.from_native(constructor(data)).with_columns(nw.col("a").cast(nw.Categorical))
    result = df.with_columns(nw.col("a"))
    assert result.collect_schema() == {"a": nw.Categorical}


def test_with_columns_series_shape_mismatch(constructor_eager: ConstructorEager) -> None:
    df1 = nw.from_native(constructor_eager({"first": [1, 2, 3]}), eager_only=True)
    second = nw.from_native(constructor_eager({"second": [1, 2, 3, 4]}), eager_only=True)[
        "second"
    ]
    with pytest.raises(ShapeError):
        df1.with_columns(second=second)


def test_with_columns_missing_column(
    constructor: Constructor, request: pytest.FixtureRequest
) -> None:
    constructor_id = str(request.node.callspec.id)
    if any(id_ == constructor_id for id_ in ("sqlframe", "ibis")):
        # `sqlframe` raises a different error depending on its underlying backend
        request.applymarker(pytest.mark.xfail)
    data = {"a": [1, 2], "b": [3, 4]}
    df = nw.from_native(constructor(data))

    if "polars" in str(constructor):
        msg = r"c"
    elif any(id_ == constructor_id for id_ in ("duckdb", "pyspark")):
        msg = r"\n\nHint: Did you mean one of these columns: \['a', 'b'\]?"
    elif constructor_id == "pyspark[connect]":  # pragma: no cover
        msg = r"^\[UNRESOLVED_COLUMN.WITH_SUGGESTION\]"
    else:
        msg = (
            r"The following columns were not found: \[.*\]"
            r"\n\nHint: Did you mean one of these columns: \['a', 'b'\]?"
        )

    with pytest.raises(ColumnNotFoundError, match=msg):
        maybe_collect(df.with_columns(d=nw.col("c") + 1))


def test_with_columns_numpy_array(constructor: Constructor) -> None:
    pytest.importorskip("numpy")
    import numpy as np

    df = nw.from_native(constructor({"a": [1, 2, 3]}))
    arr = np.array([4, 5, 6])
    # Eager backends, Polars lazy frames, and lazy frames of plugins with an eager
    # namespace can build a Series.
    namespace = df._compliant_frame.__narwhals_namespace__()
    if (
        df.implementation.is_polars()
        or isinstance(df, nw.DataFrame)
        or _is_eager_namespace(namespace)
    ):
        assert_equal_data(df.with_columns(b=arr), {"a": [1, 2, 3], "b": [4, 5, 6]})
    else:
        with pytest.raises(ValueError, match="lazy-only, but `new_series`"):
            df.with_columns(b=arr)


@pytest.mark.skipif(
    PANDAS_VERSION < PkgVersion("2"), reason="pandas<2 copies in `Series.rename`"
)
def test_with_columns_numpy_array_pandas_no_copy() -> None:
    pytest.importorskip("pandas")
    import numpy as np
    import pandas as pd

    df = nw.from_native(pd.DataFrame({"a": [1, 2, 3]}), eager_only=True)
    arr = np.array([4, 5, 6])
    result = df.with_columns(b=arr)
    assert np.shares_memory(result["b"].to_numpy(), arr)


@pytest.mark.parametrize("name", ["x", "x.x"])
def test_with_columns_name_differs_in_case(
    constructor: Constructor, request: pytest.FixtureRequest, name: str
) -> None:
    if "duckdb" in str(constructor):
        reason = "DuckDB ignores case, so `x` and `X` are ambiguous."
        request.applymarker(pytest.mark.xfail(reason=reason))
    if "sqlframe" in str(constructor) and name == "x.x":
        request.applymarker(
            pytest.mark.xfail(
                reason="SQLFrame's `withColumns` parses dotted column names."
            )
        )
    df = nw.from_native(constructor({"a": [1, 2]})).lazy().rename({"a": name})
    result = df.with_columns((nw.col(name) + 1).alias(name.upper())).select(name.upper())
    assert_equal_data(result, {name.upper(): [2, 3]})


@pytest.mark.parametrize("name", ["z", "z.z"])
def test_with_columns_existing_names_differ_in_case(
    constructor: Constructor, name: str
) -> None:
    df = nw.from_native(constructor({"x": [1], "y": [2]})).lazy().rename({"y": "X"})
    result = df.with_columns(nw.lit(3).alias(name))
    if any(x in str(constructor) for x in ("duckdb", "sqlframe")):
        # They can't tell `x` from `X`: raise rather than drop one of them.
        with pytest.raises(DuplicateError):
            result.collect()
    else:
        assert_equal_data(result, {"x": [1], "X": [2], name: [3]})
