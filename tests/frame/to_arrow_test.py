from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw

pytest.importorskip("pyarrow")
import pyarrow as pa

if TYPE_CHECKING:
    from tests.utils import ConstructorEager, ConstructorPandasLike


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_to_arrow(constructor_eager: ConstructorEager) -> None:
    data: dict[str, Any] = {"a": [1, 3, 2], "b": [4, 4, 6], "z": [7.1, 8.0, 9.0]}
    df_raw = constructor_eager(data)
    result = nw.from_native(df_raw, eager_only=True).to_arrow()

    expected = pa.table(data)
    assert result == expected


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_to_arrow_after_filter(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 3, 2, 5], "b": [4, 4, 6, 7]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    result = df.filter(nw.col("a") != 3).to_arrow()
    assert result == pa.table({"a": [1, 2, 5], "b": [4, 6, 7]})


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
@pytest.mark.parametrize("index_columns", [["a"], ["a", "b"]])
def test_to_arrow_omits_named_index(
    constructor_eager: ConstructorEager, index_columns: list[str]
) -> None:
    data = {"a": [1, 3, 2], "b": [4, 4, 6]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    df = nw.maybe_set_index(df, index=[df[name] for name in index_columns])
    assert df.to_arrow() == pa.table(data)


def test_to_arrow_without_columns(constructor_pandas_like: ConstructorPandasLike) -> None:
    df = nw.from_native(constructor_pandas_like({"a": [1, 3, 2]}), eager_only=True)
    result = df.filter(nw.col("a") != 3).drop("a").to_arrow()
    assert result.shape == (2, 0)
