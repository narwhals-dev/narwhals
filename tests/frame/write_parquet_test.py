from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import PANDAS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from pathlib import Path

    from tests.utils import ConstructorEager

pytest.importorskip("pyarrow")
data = {"a": [1, 2, 3]}


@pytest.mark.skipif(PANDAS_VERSION < PkgVersion("2"), reason="too old for pyarrow")
@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_write_parquet(
    constructor_eager: ConstructorEager, tmpdir: pytest.TempdirFactory
) -> None:
    path = tmpdir / "foo.parquet"  # type: ignore[operator]
    nw.from_native(constructor_eager(data), eager_only=True).write_parquet(str(path))
    assert path.exists()


@pytest.mark.skipif(PANDAS_VERSION < PkgVersion("2"), reason="too old for pyarrow")
@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_write_parquet_after_filter(
    constructor_eager: ConstructorEager, tmp_path: Path
) -> None:
    path = str(tmp_path / "foo.parquet")
    df = nw.from_native(constructor_eager({"a": [1, 3, 2, 5]}), eager_only=True)
    df.filter(nw.col("a") != 3).write_parquet(path)
    assert_equal_data(nw.read_parquet(path, backend="pyarrow"), {"a": [1, 2, 5]})


@pytest.mark.skipif(PANDAS_VERSION < PkgVersion("2"), reason="too old for pyarrow")
@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
@pytest.mark.parametrize("index_columns", [["a"], ["a", "b"]])
def test_write_parquet_omits_named_index(
    constructor_eager: ConstructorEager, index_columns: list[str], tmp_path: Path
) -> None:
    path = str(tmp_path / "foo.parquet")
    data = {"a": [1, 3, 2], "b": [4, 4, 6]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    df = nw.maybe_set_index(df, index=[df[name] for name in index_columns])
    df.write_parquet(path)
    assert_equal_data(nw.read_parquet(path, backend="pyarrow"), data)
