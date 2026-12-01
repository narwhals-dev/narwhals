"""Native pandas vs pandas via Narwhals on TPC-H queries, for `bx` (benchx).

Each query runs as a pair of cases, `impl='native'` and `impl='narwhals'`, on the same
pyarrow-backed pandas frames, read once per process outside the timed region. From `tpch/`
(which holds `benchx.conf.json`), after generating the data:

    bx compare . --profile variants --vary impl --rounds 6

alternates the two over rounds and reports Narwhals' overhead per query. `bx bench .`
just times every case once. `NARWHALS_TPCH_SF` picks the scale factor (default 0.1).
CI runs this via `check_overhead.py`.
"""

from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

TREE = Path(__file__).resolve().parents[2]
# Import the Narwhals of the tree being benchmarked, so `bx compare` between worktrees
# times each side's own code.
sys.path[:0] = [str(TREE / "src"), str(TREE)]

import pandas as pd  # noqa: E402

import narwhals as nw  # noqa: E402
from tpch import native_pandas  # noqa: E402
from tpch.queries import q1, q2, q3, q4  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable

SCALE_FACTOR = os.environ.get("NARWHALS_TPCH_SF", "0.1")
DATA_DIR = TREE / "tpch" / "data" / f"sf{SCALE_FACTOR}"

QUERIES: dict[int, tuple[Callable[..., Any], Callable[..., Any], tuple[str, ...]]] = {
    1: (native_pandas.q1, q1.query, ("lineitem",)),
    2: (native_pandas.q2, q2.query, ("region", "nation", "supplier", "part", "partsupp")),
    3: (native_pandas.q3, q3.query, ("customer", "lineitem", "orders")),
    4: (native_pandas.q4, q4.query, ("lineitem", "orders")),
}


@cache
def _table(name: str) -> pd.DataFrame:
    return pd.read_parquet(
        DATA_DIR / f"{name}.parquet", engine="pyarrow", dtype_backend="pyarrow"
    )


def bench_overhead(query_id: int, impl: str) -> Any:
    native_fn, narwhals_fn, table_names = QUERIES[query_id]
    tables = [_table(name) for name in table_names]
    if impl == "native":
        return native_fn(*tables)
    return narwhals_fn(*(nw.from_native(t) for t in tables)).to_native()


bench_overhead.params = [list(QUERIES), ["native", "narwhals"]]  # type: ignore[attr-defined]
bench_overhead.param_names = ["query", "impl"]  # type: ignore[attr-defined]
