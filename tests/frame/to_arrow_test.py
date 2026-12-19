from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw

pytest.importorskip("pyarrow")
import pyarrow as pa

if TYPE_CHECKING:
    from tests.utils import ConstructorEager


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_to_arrow(constructor_eager: ConstructorEager) -> None:
    data: dict[str, Any] = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.1, 8.0, 9.0]}
    df_raw = constructor_eager(data)
    result = nw.from_native(df_raw, eager_only=True).to_arrow()

    expected = pa.table(data)
    assert result == expected


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_to_arrow_after_filter(constructor_eager: ConstructorEager) -> None:
    # For pandas-like, filtering leaves an index which is no longer a `RangeIndex`.
    # PyArrow would export it as an extra column unless told otherwise.
    data: dict[str, Any] = {"a": [1, 3, 2, 5], "b": [4, 4, 6, 7]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.filter(nw.col("a") != 3).to_arrow()

    assert result.column_names == df.columns
    assert result == pa.table({"a": [1, 2, 5], "b": [4, 6, 7]})


@pytest.mark.parametrize(
    "index", [["x", "y", "z"], [2, 0, 1], [(1, "u"), (1, "v"), (2, "u")]]
)
def test_to_arrow_pandas_index_is_not_exported(index: list[Any]) -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    data: dict[str, Any] = {"a": [1, 3, 2], "b": [4, 4, 6]}
    pd_index = (
        pd.MultiIndex.from_tuples(index, names=["m", "n"])
        if isinstance(index[0], tuple)
        else pd.Index(index, name="a")
    )
    df_pd = pd.DataFrame(data, index=pd_index)
    df = nw.from_native(df_pd, eager_only=True)
    result = df.to_arrow()

    assert result.column_names == df.columns
    assert result == pa.table(data)
    assert df_pd.index.equals(pd_index)


@pytest.mark.parametrize("index", [range(3), [10, 20, 30]])
@pytest.mark.parametrize("name", [None, "a"])
def test_to_arrow_pandas_no_columns_keeps_rows(
    index: range | list[int], name: str | None
) -> None:
    pytest.importorskip("pandas")
    import pandas as pd

    df_pd = pd.DataFrame(index=pd.Index(index, name=name))
    df = nw.from_native(df_pd, eager_only=True)
    result = df.to_arrow()

    assert result.column_names == []
    assert result.num_rows == 3
    # The dropped index must not be left behind in the schema metadata either.
    assert result.schema.pandas_metadata is None
