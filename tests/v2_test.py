# Test assorted functions which we overwrite in stable.v2

from __future__ import annotations

import re
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
import narwhals.stable.v2 as nw_v2
from narwhals._utils import Implementation
from narwhals.exceptions import InvalidOperationError, NarwhalsUnstableWarning, ShapeError
from narwhals.utils import Version
from tests.utils import (
    PANDAS_VERSION,
    POLARS_VERSION,
    PYARROW_VERSION,
    Constructor,
    ConstructorEager,
    assert_equal_data,
    assert_equal_series,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypeVar, assert_type

    from narwhals.stable.v2.typing import (
        EagerAllowed,
        FrameT as StableFrameT,
        IntoDataFrameT,
    )
    from narwhals.typing import IntoDType, _1DArray, _2DArray

    FrameT = TypeVar("FrameT", nw_v2.Series[Any], nw_v2.DataFrame[Any])


def test_toplevel() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw_v2.from_native(
        pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, None, 9]})
    )
    result = df.select(
        min=nw_v2.min("a"),
        max=nw_v2.max("a"),
        mean=nw_v2.mean("a"),
        median=nw_v2.median("a"),
        corr=nw_v2.corr("a", "a"),
        cov=nw_v2.cov("a", "a"),
        sum=nw_v2.sum("a"),
        sum_h=nw_v2.sum_horizontal("a"),
        min_h=nw_v2.min_horizontal("a"),
        max_h=nw_v2.max_horizontal("a"),
        mean_h=nw_v2.mean_horizontal("a"),
        len=nw_v2.len(),
        concat_str=nw_v2.concat_str(nw_v2.lit("a"), nw_v2.lit("b")),
        fmt=nw_v2.format("{}", "a"),
        any_h=nw_v2.any_horizontal(nw_v2.lit(True), nw_v2.lit(True), ignore_nulls=True),
        all_h=nw_v2.all_horizontal(nw_v2.lit(True), nw_v2.lit(True), ignore_nulls=True),
        first=nw_v2.nth(0),
        no_first=nw_v2.exclude("a", "c"),
        coalesce=nw_v2.coalesce("c", "a"),
    )
    expected = {
        "min": [1, 1, 1],
        "max": [3, 3, 3],
        "mean": [2.0, 2.0, 2.0],
        "median": [2.0, 2.0, 2.0],
        "corr": [1, 1, 1],
        "cov": [1, 1, 1],
        "sum": [6, 6, 6],
        "sum_h": [1, 2, 3],
        "min_h": [1, 2, 3],
        "max_h": [1, 2, 3],
        "mean_h": [1, 2, 3],
        "len": [3, 3, 3],
        "concat_str": ["ab", "ab", "ab"],
        "fmt": ["1", "2", "3"],
        "any_h": [True, True, True],
        "all_h": [True, True, True],
        "first": [1, 2, 3],
        "no_first": [4, 5, 6],
        "coalesce": [7, 2, 9],
    }
    assert_equal_data(result, expected)
    assert isinstance(result, nw_v2.DataFrame)


def test_struct() -> None:
    pytest.importorskip("polars")
    import polars as pl

    data = {"a": [1, 2], "b": ["dogs", None], "c": ["play", "walk"]}

    df = nw_v2.from_native(pl.DataFrame(data))
    result = df.select(my_struct=nw_v2.struct("a", "b"))
    expected = {"my_struct": [{"a": 1, "b": "dogs"}, {"a": 2, "b": None}]}
    assert_equal_data(result, expected)


def test_when_then() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw_v2.from_native(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [6, 7, 8]}))
    result = df.select(nw_v2.when(nw_v2.col("a") > 1).then("b").otherwise("c"))
    expected = {"b": [6, 5, 6]}
    assert_equal_data(result, expected)
    assert isinstance(result, nw_v2.DataFrame)


def test_when_then_otherwise_stable_expr() -> None:
    # `Then.otherwise` and chained `Then.when` must stay the stable `Expr` subclass
    a = nw_v2.col("a")
    otherwise = nw_v2.when(a.is_null()).then(nw_v2.lit(0)).otherwise(a)
    otherwise_alias = otherwise.alias("a")
    then = nw_v2.when(a > 1).then("b").when(a > 2).then("c")
    then_alias = then.alias("d")

    if TYPE_CHECKING:
        assert_type(otherwise, nw_v2.Expr)
        assert_type(otherwise_alias, nw_v2.Expr)
        assert_type(then, nw_v2.Then)
        assert_type(then_alias, nw_v2.Then)

    for expr in (otherwise, otherwise_alias, then, then_alias):
        assert isinstance(expr, nw_v2.Expr)


def test_constructors() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import numpy as np
    import pandas as pd

    if PANDAS_VERSION < PkgVersion("2.2"):
        pytest.skip()
    assert nw_v2.new_series("a", [1, 2, 3], backend="pandas").to_list() == [1, 2, 3]
    arr: np.ndarray[tuple[int, int], Any] = np.array([[1, 2], [3, 4]])
    result = nw_v2.from_numpy(arr, schema=["a", "b"], backend="pandas")
    assert_equal_data(result, {"a": [1, 3], "b": [2, 4]})
    assert isinstance(result, nw_v2.DataFrame)
    result = nw_v2.from_numpy(
        arr,
        schema=nw_v2.Schema({"a": nw_v2.Int64(), "b": nw_v2.Int64()}),
        backend="pandas",
    )
    assert_equal_data(result, {"a": [1, 3], "b": [2, 4]})
    assert isinstance(result, nw_v2.DataFrame)
    result = nw_v2.from_dict({"a": [1, 2, 3]}, backend="pandas")
    assert_equal_data(result, {"a": [1, 2, 3]})
    assert isinstance(result, nw_v2.DataFrame)
    result = nw_v2.from_arrow(pd.DataFrame({"a": [1, 2, 3]}), backend="pandas")
    assert_equal_data(result, {"a": [1, 2, 3]})
    assert isinstance(result, nw_v2.DataFrame)
    assert isinstance(result, nw_v2.DataFrame)
    result = nw_v2.from_dicts([{"a": 1}, {"a": 2}, {"a": 3}], backend="pandas")
    assert_equal_data(result, {"a": [1, 2, 3]})
    assert isinstance(result, nw_v2.DataFrame)


def test_join() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw_v2.from_native(pd.DataFrame({"a": [1, 2, 3]})).lazy()
    result = df.join(df, how="inner", on="a").sort("a")
    expected = {"a": [1, 2, 3]}
    assert_equal_data(result, expected)
    assert isinstance(result, nw_v2.LazyFrame)
    result_eager = df.collect().join(df.collect(), how="inner", on="a")
    assert_equal_data(result_eager, expected)
    assert isinstance(result_eager, nw_v2.DataFrame)


def test_values_counts_v2() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw_v2.from_native(pd.DataFrame({"a": [1, 2, 3]}), eager_only=True)
    result = df["a"].value_counts().sort("a")
    expected = {"a": [1, 2, 3], "count": [1, 1, 1]}
    assert_equal_data(result, expected)
    assert isinstance(result, nw_v2.DataFrame)


def test_to_frame() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw_v2.from_native(pd.DataFrame({"a": [1, 2, 3]}), eager_only=True)
    s = df["a"]
    assert isinstance(s, nw_v2.Series)
    df = s.to_frame()
    assert isinstance(df, nw_v2.DataFrame)


def test_is_duplicated_unique() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df = nw_v2.from_native(pd.DataFrame({"a": [1, 2, 3]}), eager_only=True)
    assert df.is_duplicated().to_list() == [False, False, False]
    assert df.is_unique().to_list() == [True, True, True]
    assert isinstance(df.is_duplicated(), nw_v2.Series)
    assert isinstance(df.is_unique(), nw_v2.Series)


def test_concat() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    df = nw_v2.from_native(pa.table({"a": [1, 2, 3]}), eager_only=True)
    result = nw_v2.concat([df, df], how="vertical")
    expected = {"a": [1, 2, 3, 1, 2, 3]}
    assert_equal_data(result, expected)
    if TYPE_CHECKING:
        # Check the inferred return type before isinstance narrows it.
        assert_type(result, nw_v2.DataFrame[Any])
    assert isinstance(result, nw_v2.DataFrame)

    def identity(x: FrameT) -> FrameT:
        return x

    identity(nw_v2.concat([df], how="horizontal"))

    def concat_generic(frame: StableFrameT) -> StableFrameT:
        return nw_v2.concat([frame, frame])

    def concat_sequence(frames: Sequence[StableFrameT]) -> StableFrameT:
        return nw_v2.concat(frames)

    assert_equal_data(concat_generic(df), expected)
    assert_equal_data(concat_sequence([df, df]), expected)
    lazy_result = concat_generic(df.lazy())
    if TYPE_CHECKING:
        assert_type(concat_generic(df), nw_v2.DataFrame[Any])
        assert_type(lazy_result, nw_v2.LazyFrame[Any])
        assert_type(nw_v2.concat([df.lazy()]), nw_v2.LazyFrame[Any])
        # Mixing eager and lazy must stay a type error. `warn_unused_ignores` (via
        # `strict`) makes this self-verifying: the ignore goes unused if it regresses.
        nw_v2.concat([df, df.lazy()])  # type: ignore[type-var]
    assert isinstance(lazy_result, nw_v2.LazyFrame)
    assert_equal_data(lazy_result.collect(), expected)
    assert_equal_data(concat_sequence([df.lazy(), df.lazy()]).collect(), expected)


def test_to_dict_as_series() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    df = nw_v2.from_native(pa.table({"a": [1, 2, 3]}), eager_only=True)
    result = df.to_dict(as_series=True)
    expected = {"a": [1, 2, 3]}
    assert_equal_data(result, expected)
    assert isinstance(result["a"], nw_v2.Series)


def test_from_native_already_nw() -> None:
    pytest.importorskip("polars")
    import polars as pl

    df = nw_v2.from_native(pl.DataFrame({"a": [1]}))
    assert isinstance(nw_v2.from_native(df), nw_v2.DataFrame)
    assert nw_v2.from_native(df) is df
    lf = nw_v2.from_native(pl.LazyFrame({"a": [1]}))
    assert isinstance(nw_v2.from_native(lf), nw_v2.LazyFrame)
    assert nw_v2.from_native(lf) is lf
    s = df["a"]
    assert isinstance(nw_v2.from_native(s, series_only=True), nw_v2.Series)
    assert nw_v2.from_native(df) is df


def test_from_native_invalid_kwds() -> None:
    pytest.importorskip("polars")
    import polars as pl

    with pytest.raises(TypeError, match="got an unexpected keyword"):
        nw_v2.from_native(pl.DataFrame({"a": [1]}), belugas=True)  # type: ignore[call-overload]


def test_io(tmpdir: pytest.TempdirFactory) -> None:
    pytest.importorskip("polars")
    import polars as pl

    csv_filepath = str(tmpdir / "file.csv")  # type: ignore[operator]
    parquet_filepath = str(tmpdir / "file.parquet")  # type: ignore[operator]
    pl.DataFrame({"a": [1]}).write_csv(csv_filepath)
    pl.DataFrame({"a": [1]}).write_parquet(parquet_filepath)
    assert isinstance(nw_v2.read_csv(csv_filepath, backend="polars"), nw_v2.DataFrame)
    assert isinstance(nw_v2.scan_csv(csv_filepath, backend="polars"), nw_v2.LazyFrame)
    assert isinstance(
        nw_v2.read_parquet(parquet_filepath, backend="polars"), nw_v2.DataFrame
    )
    assert isinstance(
        nw_v2.scan_parquet(parquet_filepath, backend="polars"), nw_v2.LazyFrame
    )


def test_narwhalify() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    data = {"a": [2, 3, 4]}

    @nw_v2.narwhalify
    def func(df: nw_v2.DataFrame[IntoDataFrameT]) -> nw_v2.DataFrame[IntoDataFrameT]:
        return df.with_columns(nw_v2.all() + 1)

    df = pd.DataFrame({"a": [1, 2, 3]})
    result = func(df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))
    result = func(df=df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))


def test_narwhalify_method() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    data = {"a": [2, 3, 4]}

    class Foo:
        @nw_v2.narwhalify
        def func(
            self, df: nw_v2.DataFrame[IntoDataFrameT], a: int = 1
        ) -> nw_v2.DataFrame[IntoDataFrameT]:
            return df.with_columns(nw_v2.all() + a)

    df = pd.DataFrame({"a": [1, 2, 3]})
    result = Foo().func(df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))
    result = Foo().func(a=1, df=df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))


def test_narwhalify_method_called() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    data = {"a": [2, 3, 4]}

    class Foo:
        @nw_v2.narwhalify
        def func(
            self, df: nw_v2.DataFrame[IntoDataFrameT], a: int = 1
        ) -> nw_v2.DataFrame[IntoDataFrameT]:
            return df.with_columns(nw_v2.all() + a)

    df = pd.DataFrame({"a": [1, 2, 3]})
    result = Foo().func(df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))
    result = Foo().func(df=df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))
    result = Foo().func(a=1, df=df)
    pd.testing.assert_frame_equal(result, pd.DataFrame(data))


def test_narwhalify_backends_cross() -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("polars")
    import pandas as pd
    import polars as pl

    data = {"a": [2, 3, 4]}

    @nw_v2.narwhalify
    def func(
        arg1: Any, arg2: Any, extra: int = 1
    ) -> tuple[Any, Any, int]:  # pragma: no cover
        return arg1, arg2, extra

    msg = re.escape(
        "Found multiple backends. Make sure that all dataframe/series inputs come from the same backend."
    )
    with pytest.raises(ValueError, match=msg):
        func(pd.DataFrame(data), pl.DataFrame(data))


def test_narwhalify_method_invalid() -> None:
    class Foo:
        @nw_v2.narwhalify(pass_through=False, eager_only=True)
        def func(self) -> Foo:  # pragma: no cover
            return self

        @nw_v2.narwhalify(pass_through=False, eager_only=True)
        def fun2(self, df: Any) -> Any:  # pragma: no cover
            return df

    with pytest.raises(TypeError):
        Foo().func()


def test_with_version(constructor: Constructor) -> None:
    lf = nw_v2.from_native(constructor({"a": [1, 2]})).lazy()
    assert isinstance(lf, nw_v2.LazyFrame)
    assert lf._compliant_frame._with_version(Version.MAIN)._version is Version.MAIN


def test_get_column() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    def minimal_function(data: nw_v2.Series[Any]) -> None:
        data.is_null()

    pd_df = pd.DataFrame({"col": [1, 2, None, 4]})
    col = nw_v2.from_native(pd_df, eager_only=True).get_column("col")
    # check this doesn't raise type-checking errors
    minimal_function(col)
    assert isinstance(col, nw_v2.Series)


def test_imports() -> None:
    # check these don't raise
    from narwhals.stable.v2.dependencies import is_pandas_dataframe  # noqa: F401
    from narwhals.stable.v2.dtypes import Enum  # noqa: F401
    from narwhals.stable.v2.selectors import datetime  # noqa: F401
    from narwhals.stable.v2.typing import EagerAllowed, IntoBackend, IntoDataFrame  # noqa: F401


def test_dataframe_from_dict(eager_backend: EagerAllowed) -> None:
    schema = {"c": nw_v2.Int16(), "d": nw_v2.Float32()}
    result = nw_v2.DataFrame.from_dict(
        {"c": [1, 2], "d": [5, 6]}, backend=eager_backend, schema=schema
    )
    assert result.collect_schema() == schema
    assert result._version is Version.V2
    assert isinstance(result, nw_v2.DataFrame)


def test_dataframe_from_dicts(eager_backend: EagerAllowed) -> None:
    schema = {"c": nw_v2.Int16(), "d": nw_v2.Float32()}
    result = nw_v2.DataFrame.from_dicts(
        [{"c": 1, "d": 5}, {"c": 2, "d": 6}], backend=eager_backend, schema=schema
    )
    assert result.collect_schema() == schema
    assert result._version is Version.V2
    assert isinstance(result, nw_v2.DataFrame)


def test_dataframe_from_arrow(eager_backend: EagerAllowed) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    is_pyarrow = eager_backend in {Implementation.PYARROW, "pyarrow"}
    data: dict[str, Any] = {"ab": [1, 2, 3], "ba": ["four", "five", None]}
    table = pa.table(data)
    supports_arrow_c_stream = nw_v2.DataFrame.from_arrow(table, backend=eager_backend)
    assert_equal_data(supports_arrow_c_stream, data)
    assert isinstance(supports_arrow_c_stream, nw_v2.DataFrame)
    assert supports_arrow_c_stream._version is Version.V2
    if is_pyarrow:
        assert isinstance(supports_arrow_c_stream.to_native(), pa.Table)
    else:
        assert not isinstance(supports_arrow_c_stream.to_native(), pa.Table)
    if PYARROW_VERSION < PkgVersion("14"):  # pragma: no cover
        ...
    else:
        result = nw_v2.DataFrame.from_arrow(
            supports_arrow_c_stream, backend=eager_backend
        )
        assert_equal_data(result, data)
        assert result._version is Version.V2
        assert isinstance(result, nw_v2.DataFrame)
        if is_pyarrow:
            assert isinstance(result.to_native(), pa.Table)
        else:
            assert not isinstance(result.to_native(), pa.Table)


def test_dataframe_from_numpy(eager_backend: EagerAllowed) -> None:
    pytest.importorskip("numpy")
    import numpy as np

    arr: _2DArray = cast("_2DArray", np.array([[5, 2, 0, 1], [1, 4, 7, 8], [1, 2, 3, 9]]))
    schema = {
        "c": nw_v2.Int16(),
        "d": nw_v2.Float32(),
        "e": nw_v2.Int16(),
        "f": nw_v2.Float64(),
    }
    expected = {"c": [5, 1, 1], "d": [2, 4, 2], "e": [0, 7, 3], "f": [1, 8, 9]}
    result = nw_v2.DataFrame.from_numpy(arr, backend=eager_backend, schema=schema)
    result_schema = result.collect_schema()
    assert result._version is Version.V2
    assert isinstance(result, nw_v2.DataFrame)
    assert result_schema == schema
    assert_equal_data(result, expected)

    # NOTE: Existing bug, `schema` and `collect_schema` should be redefined for `v2`
    with pytest.raises(AssertionError):
        assert isinstance(result_schema, nw_v2.Schema)

    assert isinstance(result_schema, nw.Schema)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (None, [5, 2, 0, 1]),
        (nw_v2.Int64, [5, 2, 0, 1]),
        (nw_v2.Int16(), [5, 2, 0, 1]),
        (nw_v2.Float64, [5.0, 2.0, 0.0, 1.0]),
        (nw_v2.Float32(), [5.0, 2.0, 0.0, 1.0]),
    ],
    ids=str,
)
def test_series_from_numpy(
    eager_backend: EagerAllowed, dtype: IntoDType | None, expected: Sequence[Any]
) -> None:
    pytest.importorskip("numpy")
    import numpy as np

    arr: _1DArray = cast("_1DArray", np.array([5, 2, 0, 1]))
    name = "abc"
    result = nw_v2.Series.from_numpy(name, arr, backend=eager_backend, dtype=dtype)
    assert result._version is Version.V2
    assert isinstance(result, nw_v2.Series)
    if dtype:
        assert result.dtype == dtype
    assert_equal_data(result.to_frame(), {name: expected})


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (None, [5, 2, 0, 1]),
        (nw_v2.Int64, [5, 2, 0, 1]),
        (nw_v2.String, ("a", "b", "c")),
        (nw_v2.Float64, [5.0, 2.0, 0.0, 1.0]),
        (nw_v2.Datetime, deque([datetime(2005, 1, 1, 10), datetime(2002, 1, 1, 10, 43)])),
    ],
    ids=str,
)
def test_series_from_iterable(
    eager_backend: EagerAllowed, dtype: IntoDType | None, expected: Sequence[Any]
) -> None:
    data = expected
    name = "abc"
    result = nw_v2.Series.from_iterable(name, data, backend=eager_backend, dtype=dtype)
    assert result._version is Version.V2
    assert isinstance(result, nw_v2.Series)
    if dtype:
        assert result.dtype == dtype
    assert_equal_series(result, expected, name)


def test_mode_single_expr(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 1, 2, 2, 3], "b": [1, 2, 3, 3, 4]}
    df = nw_v2.from_native(constructor_eager(data))
    result = df.select(nw_v2.col("a").mode()).sort("a")
    expected = {"a": [1, 2]}
    assert_equal_data(result, expected)


def test_mode_series(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 1, 2, 2, 3], "b": [1, 2, 3, 3, 4]}
    series = nw_v2.from_native(constructor_eager(data), eager_only=True)["a"]
    result = series.mode().sort()
    expected = {"a": [1, 2]}
    assert_equal_data({"a": result}, expected)


def test_mode_different_lengths(constructor_eager: ConstructorEager) -> None:
    if "polars" in str(constructor_eager) and POLARS_VERSION < PkgVersion("1.10"):
        pytest.skip()
    df = nw_v2.from_native(constructor_eager({"a": [1, 1, 2], "b": [4, 5, 6]}))
    with pytest.raises(ShapeError):
        df.select(nw_v2.col("a", "b").mode())


def test_any_value_expr(constructor: Constructor, request: pytest.FixtureRequest) -> None:
    if "dask" in str(constructor):
        reason = "sample does not allow n, use frac instead"
        request.applymarker(pytest.mark.xfail(reason=reason))

    data = {
        "a": [1, 1, 1, 2, 2, 3],
        "b": [1, 2, 3, 4, 5, 6],
        "c": [None, None, 1, None, 2, None],
    }
    df = nw_v2.from_native(constructor(data))

    with pytest.warns(NarwhalsUnstableWarning):
        df.select(nw_v2.col("a", "b").any_value())


def test_any_value_series(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 1, 1, 2, 2, 3]}
    df = nw_v2.from_native(constructor_eager(data))

    with pytest.warns(NarwhalsUnstableWarning):
        df["a"].any_value()


def test_factorize_series() -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    s: nw_v2.Series[Any] = nw_v2.from_native(
        pa.chunked_array([["b", None, "a", "b"]]), series_only=True
    )
    with pytest.warns(NarwhalsUnstableWarning):
        codes, uniques = s.factorize(sort=True, null_policy="encode")
    assert codes.to_list() == [1, 2, 0, 1]
    assert uniques.to_list() == ["a", "b", None]
    assert codes._version is Version.V2
    assert uniques._version is Version.V2


def test_approx_quantile_warns(constructor_eager: ConstructorEager) -> None:
    df = nw_v2.from_native(constructor_eager({"a": [1.0, 2.0]}), eager_only=True)

    with pytest.warns(NarwhalsUnstableWarning, match="approx_quantile"):
        expr = nw_v2.col("a").approx_quantile(0.5)
    assert isinstance(expr, nw_v2.Expr)
    with pytest.warns(NarwhalsUnstableWarning, match="approx_quantile"):
        df["a"].approx_quantile(0.5)


def test_bin_intervals_not_in_stable() -> None:
    with pytest.raises(NotImplementedError, match="'bin_intervals' is not implemented"):
        nw_v2.col("a").bin_intervals([0], labels=False)
    pa = pytest.importorskip("pyarrow")
    series = nw_v2.from_native(pa.chunked_array([[1.0]]), series_only=True)
    with pytest.raises(NotImplementedError, match="'bin_intervals' is not implemented"):
        series.bin_intervals([0], labels=False)


def test_first_last() -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    data = {"a": [0, 0, 2, -1]}
    df = nw_v2.from_native(pd.DataFrame(data), eager_only=True)
    result = df.select(b=nw_v2.col("a").first(), c=nw_v2.col("a").last())
    expected = {"b": [0], "c": [-1]}
    assert_equal_data(result, expected)


def test_schema_from_generator() -> None:
    schema = nw_v2.Schema(
        (name, dtype()) for name, dtype in (("a", nw_v2.Int64), ("b", nw_v2.String))
    )
    assert schema == nw_v2.Schema({"a": nw_v2.Int64(), "b": nw_v2.String()})
    assert schema._version is Version.V2


def test_get_categories_v2(constructor_eager: ConstructorEager) -> None:
    if "pyarrow_table" in str(constructor_eager) and PYARROW_VERSION < PkgVersion(
        "15.0.0"
    ):
        pytest.skip()

    data = {"a": ["one", "two", "two", None]}
    expected = {"a": ["one", "two"]}
    df = nw_v2.from_native(constructor_eager(data), eager_only=True)

    # This must not warn, neither from Narwhals nor from Polars.
    result = df.select(nw_v2.col("a").cast(nw_v2.Categorical).cat.get_categories())
    result_series = df["a"].cast(nw_v2.Categorical).cat.get_categories()

    assert_equal_data(result.sort("a"), expected)
    assert_equal_data({"a": result_series.sort()}, expected)


def test_get_categories_lazy_v2(constructor_eager: ConstructorEager) -> None:
    if "pyarrow_table" in str(constructor_eager) and PYARROW_VERSION < PkgVersion(
        "15.0.0"
    ):
        pytest.skip()

    data = {"a": ["one", "two", "two", None]}
    lf = nw_v2.from_native(constructor_eager(data)).lazy()
    expr = nw_v2.col("a").cast(nw_v2.Categorical).cat.get_categories()
    msg = "Length-changing expressions are not supported for use in LazyFrame"
    with pytest.raises(InvalidOperationError, match=msg):
        lf.select(expr).collect()

    assert_equal_data(lf.select(expr.min()), {"a": ["one"]})


def test_get_categories_enum_polars_v2() -> None:
    # `Enum.get_categories` always returns the *declared* categories, in
    # declared order, regardless of which ones are actually present in the
    # data (matching Polars' own `cat.get_categories` behavior for `Enum`).
    pytest.importorskip("polars")
    import polars as pl

    s_native = pl.Series("a", ["Panda", "Polar"], dtype=pl.Enum(["Polar", "Panda", "X"]))
    result = nw_v2.from_native(s_native, series_only=True).cat.get_categories()
    assert result.dtype == nw_v2.String
    assert result.to_list() == ["Polar", "Panda", "X"]

    df_native = pl.DataFrame(
        {"a": ["Panda", "Polar"]}, schema={"a": pl.Enum(["Polar", "Panda"])}
    )
    df = nw_v2.from_native(df_native, eager_only=True)
    result = df.select(nw_v2.col("a").cat.get_categories())
    assert_equal_data(result, {"a": ["Polar", "Panda"]})


def test_selectors_are_stable_v2() -> None:
    # Selectors built from `narwhals.stable.v2.selectors` must behave like `v2`
    # expressions, not like main-namespace ones.
    selector = nw_v2.selectors.numeric()
    assert isinstance(selector, nw_v2.Expr)
    assert isinstance(selector | nw_v2.selectors.string(), nw_v2.Expr)
    assert isinstance(selector + 1, nw_v2.Expr)

    # Only `stable.v2` warns that `any_value` is unstable.
    with pytest.warns(NarwhalsUnstableWarning):
        nw_v2.selectors.numeric().any_value()


def test_selectors_all_stableified_v2() -> None:
    args: dict[str, tuple[Any, ...]] = {
        "all": (),
        "boolean": (),
        "by_dtype": (nw_v2.Int64,),
        "categorical": (),
        "datetime": (),
        "enum": (),
        "matches": ("^a$",),
        "numeric": (),
        "string": (),
    }
    # Fail if a new selector is added but not covered here.
    assert set(args) == set(nw_v2.selectors.__all__)

    for name, arg in args.items():
        assert isinstance(getattr(nw_v2.selectors, name)(*arg), nw_v2.Expr), name


def test_series_from_arrow(eager_backend: EagerAllowed) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    name = "abc"
    values = pa.array([5, 2, 0, 1])
    result = nw_v2.Series.from_arrow(name, values, backend=eager_backend)
    assert result._version is Version.V2
    assert isinstance(result, nw_v2.Series)
    assert_equal_data(result.to_frame(), {name: [5, 2, 0, 1]})
