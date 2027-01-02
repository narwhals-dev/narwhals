from __future__ import annotations

from importlib.util import find_spec
from typing import TYPE_CHECKING

import pytest
from packaging.version import Version as PkgVersion

import narwhals as nw
from tests.utils import PANDAS_VERSION, assert_equal_data

if TYPE_CHECKING:
    from pathlib import Path

    from tests.utils import Constructor

pytest.importorskip("pyarrow")

data = {"a": [1, 2, 3]}


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_sink_parquet(constructor: Constructor, tmpdir: pytest.TempdirFactory) -> None:
    if "pandas" in str(constructor) and PANDAS_VERSION < PkgVersion("2"):
        pytest.skip(reason="too old for pyarrow")
    path = tmpdir / "foo.parquet"  # type: ignore[operator]
    df = nw.from_native(constructor(data))
    df.lazy().sink_parquet(str(path))
    assert path.exists()


@pytest.mark.filterwarnings("ignore:.*is_sparse is deprecated:DeprecationWarning")
def test_sink_parquet_after_filter(
    constructor: Constructor, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    if "pandas" in str(constructor) and PANDAS_VERSION < PkgVersion("2"):
        pytest.skip(reason="too old for pyarrow")
    if "dask" in str(constructor) and find_spec("narwhals_dask") is None:
        request.applymarker(pytest.mark.xfail(reason="needs narwhals-dask"))
    pytest.importorskip("polars")
    path = tmp_path / "foo.parquet"
    df = nw.from_native(constructor({"a": [1, 3, 2, 5]})).lazy()
    df.filter(nw.col("a") != 3).sink_parquet(str(path))
    # Dask and PySpark write a directory.
    source = str(path / "*.parquet") if path.is_dir() else str(path)
    result = nw.scan_parquet(source, backend="polars").sort("a")
    assert_equal_data(result, {"a": [1, 2, 5]})
