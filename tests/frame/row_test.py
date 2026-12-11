from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import narwhals as nw

if TYPE_CHECKING:
    from tests.utils import ConstructorEager


def test_row_column(request: Any, constructor_eager: ConstructorEager) -> None:
    if "cudf" in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)

    data = {"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "b": [11, 12, 13, 14, 15, 16]}
    result = nw.from_native(constructor_eager(data), eager_only=True).row(2)
    assert result == (3.0, 13)


@pytest.mark.parametrize("index", [-1, -6])
def test_row_negative_index(
    request: Any, constructor_eager: ConstructorEager, index: int
) -> None:
    if "cudf" in str(constructor_eager):
        request.applymarker(pytest.mark.xfail)

    data: dict[str, list[float]] = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "b": [11, 12, 13, 14, 15, 16],
    }
    result = nw.from_native(constructor_eager(data), eager_only=True).row(index)
    assert result == (data["a"][index], data["b"][index])


@pytest.mark.parametrize("index", [-7, 6])
def test_row_out_of_range_pyarrow(index: int) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    df = nw.from_native(pa.table({"a": [1, 2, 3, 4, 5, 6]}), eager_only=True)
    with pytest.raises(IndexError):
        df.row(index)


@pytest.mark.parametrize("index", [-4, 3])
def test_row_out_of_range_pyarrow_without_columns(index: int) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow as pa

    table = pa.table({"a": [1, 2, 3]}).select([])
    df = nw.from_native(table, eager_only=True)
    with pytest.raises(IndexError):
        df.row(index)
    assert df.row(-1) == ()
