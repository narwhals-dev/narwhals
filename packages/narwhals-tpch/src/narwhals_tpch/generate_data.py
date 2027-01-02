"""Generate database and answers via [DuckDB TPC-H Extension].

[DuckDB TPC-H Extension]: https://duckdb.org/docs/stable/core_extensions/tpch
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from narwhals_tpch import constants
from narwhals_tpch.classes import TableLogger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from typing import LiteralString

    import polars as pl
    import pytest
    from duckdb import DuckDBPyConnection as Con, DuckDBPyRelation as Rel

    from narwhals_tpch.typing_ import Artifact, QueryID, ScaleFactor


logger = logging.getLogger(constants.LOGGER_NAME)

TABLE_SCALE_FACTOR = """\
┌───────┬────────────┬─────────────┐
│ sf    ┆ Disk       ┆ Memory (db) │
╞═══════╪════════════╪═════════════╡
│ 0.014 ┆    3.25 mb ┆    8.79 mb  │
│ 0.052 ┆   12.01 mb ┆   32.49 mb  │
│ 0.1   ┆   23.15 mb ┆   62.62 mb  │
│ 0.25  ┆   58.90 mb ┆  159.32 mb  │
│ 0.51  ┆  124.40 mb ┆  336.50 mb  │
│ 1.0   ┆  247.66 mb ┆  669.92 mb  │
│ 10.0  ┆    2.59 gb ┆    7.00 gb  │
│ 30.0  ┆    7.76 gb ┆   21.00 gb  │
└───────┴────────────┴─────────────┘
"""

FIX_ANSWERS: Mapping[QueryID, Callable[[pl.LazyFrame], pl.LazyFrame]] = {
    "q18": lambda df: df.rename({"sum(l_quantity)": "sum"}).cast({"sum": int}),
    "q22": lambda df: df.cast({"cntrycode": int}),
}
"""
DuckDB being weird, this is [correct] but [not this one].

[correct]: https://github.com/duckdb/duckdb/blob/47c227d7d8662586b0307d123c03b25c0db3d515/extension/tpch/dbgen/answers/sf0.01/q18.csv#L1
[not this one]: https://github.com/duckdb/duckdb/blob/47c227d7d8662586b0307d123c03b25c0db3d515/extension/tpch/dbgen/answers/sf100/q18.csv#L1
"""


def read_fmt_schema(fp: Path) -> str:
    import polars as pl

    schema = pl.read_parquet_schema(fp).items()
    return f"- {fp.name}\n" + "\n".join(f"  - {k:<20}: {v}" for k, v in schema)


@cache
def cast_map() -> dict[Any, Any]:
    import polars as pl
    import polars.selectors as cs

    return {cs.decimal(): float, cs.date(): pl.Datetime("ns")}


@dataclasses.dataclass(**({"kw_only": True} if sys.version_info >= (3, 10) else {}))
class TPCHGen:
    scale_factor: ScaleFactor
    refresh: bool = False
    debug: bool = False
    _con: Con = dataclasses.field(init=False, repr=False)

    @staticmethod
    def from_pytest(config: pytest.Config, /) -> TPCHGen:
        return TPCHGen(
            scale_factor=cast("ScaleFactor", config.getoption("--scale-factor"))
        )

    @staticmethod
    def from_argparse(parser: argparse.ArgumentParser, /) -> TPCHGen:
        return parser.parse_args(namespace=TPCHGen.__new__(TPCHGen))

    @property
    def scale_factor_dir(self) -> Path:
        return constants._scale_factor_dir(self.scale_factor)

    @property
    def _database(self) -> Path | Literal[":memory:"]:
        return constants.DB_PATH if self.scale_factor == "30.0" else ":memory:"

    def glob(self, artifact: Artifact, /) -> Iterator[Path]:
        return self.scale_factor_dir.glob(constants.GLOBS[artifact])

    def has_data(self) -> bool:
        both = next(self.glob("answers"), None) and next(self.glob("database"), None)
        return bool(both)

    def run(self) -> None:
        _configure_logger(debug=self.debug)
        if self.refresh:
            logger.info("Refreshing data for scale_factor=%s", self.scale_factor)
        elif self.has_data():
            print(  # noqa: T201
                f"Reusing cached TPC-H data\n"
                f"To regenerate this dataset, use `--scale_factor={self.scale_factor} --refresh`"
            )
            self.show_schemas("database").show_schemas("answers")
            return
        self.connect().load_extension().generate_database().write_database().write_answers().disconnect()
        n_bytes = sum(e.stat().st_size for e in os.scandir(self.scale_factor_dir))
        total = TableLogger.format_size(n_bytes)
        logger.info("Finished with total file size: %s", total.strip())

    def connect(self) -> TPCHGen:
        import duckdb

        database = self._database
        name = database.as_posix() if isinstance(database, Path) else database
        logger.info("Connecting to DuckDB database: %s", name)
        self._con = duckdb.connect(database)
        return self

    def disconnect(self) -> TPCHGen:
        self._con.close()
        if isinstance(self._database, Path):
            logger.info("Dropping DuckDB database: %s", self._database.as_posix())
            self._database.unlink(missing_ok=True)
        return self

    def sql(self, query: LiteralString, **params: LiteralString | int) -> Rel:
        return self._con.sql(query, params=params or None)

    def load_extension(self) -> TPCHGen:
        logger.info("Installing DuckDB TPC-H Extension")
        self._con.install_extension("tpch")
        self._con.load_extension("tpch")
        return self

    def _generate_database_batched(self, batches: int) -> TPCHGen:
        logger.info("Whelp, this may take a while...")
        logger.info("Generating in %s batches", batches)
        query = "CALL dbgen(sf=$sf, children=$children, step=$step)"
        for batch in range(batches):
            self.sql(query, sf=self.scale_factor, children=batches, step=batch)
            logger.info("Generated (%s/%s)", batch + 1, batches)
        return self

    def generate_database(self) -> TPCHGen:
        sf = self.scale_factor
        logger.info("Generating data for scale_factor=%s", sf)
        if sf in {"10.0", "30.0"}:
            # NOTE: See description https://github.com/narwhals-dev/narwhals/pull/3429#issue-3879052445
            self._generate_database_batched(12 if sf == "10.0" else 4)
        else:
            self.sql("CALL dbgen(sf=$sf)", sf=sf)
        logger.info("Finished generating data.")
        if logger.isEnabledFor(logging.DEBUG):
            query = """SELECT "table": name, "schema": MAP(column_names, column_types) FROM (SHOW ALL TABLES)"""
            logger.debug("DuckDB schemas (database):\n%s", str(self.sql(query))[:-1])
        return self

    def write_database(self) -> TPCHGen:
        logger.info("Writing data to: %s", self.scale_factor_dir.as_posix())
        with TableLogger.database() as tbl_logger:
            for t in constants.DATABASE_TABLE_NAMES:
                path = self.scale_factor_dir / f"{t}.parquet"
                # `t` is a `DBTableName` literal, so the query is a `LiteralString`;
                # pyrefly doesn't track that through f-strings (mypy/pyright do).
                to_polars(self.sql(f"FROM {t}")).sink_parquet(path)  # pyrefly: ignore[bad-argument-type]
                tbl_logger.log_row(path)
        return self.show_schemas("database")

    def write_answers(self) -> TPCHGen:
        logger.info("Executing TPC-H queries for answers")
        with TableLogger.answers() as tbl_logger:
            for query_id in constants.QUERY_IDS:
                lf = to_polars(self.sql(f"PRAGMA tpch({query_id.removeprefix('q')})"))
                if fix := FIX_ANSWERS.get(query_id):
                    lf = fix(lf)
                path = self.scale_factor_dir / f"result_{query_id}.parquet"
                lf.sink_parquet(path)
                tbl_logger.log_row(path)
        return self.show_schemas("answers")

    def show_schemas(self, artifact: Artifact, /) -> TPCHGen:
        if logger.isEnabledFor(logging.DEBUG):
            if paths := sorted(self.glob(artifact)):
                msg = "\n".join(read_fmt_schema(fp) for fp in paths)
                logger.debug("Parquet schemas (%s):\n%s", artifact, msg)
            else:
                msg = f"Found no matching paths for {artifact!r} in {self.scale_factor_dir.as_posix()}"
                raise NotImplementedError(msg)
        return self


def to_polars(rel: Rel) -> pl.LazyFrame:
    result: pl.LazyFrame = rel.pl(lazy=True).cast(cast_map())
    return result


def _configure_logger(
    *,
    debug: bool,
    fmt: str = "%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
    datefmt: str = "%H:%M:%S",
) -> None:
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    output = logging.StreamHandler()
    output.setFormatter(logging.Formatter(fmt, datefmt))
    logger.addHandler(output)


class HelpFormatter(
    argparse.RawTextHelpFormatter, argparse.ArgumentDefaultsHelpFormatter
):
    def start_section(self, heading: str | None) -> None:
        super().start_section(_title.capitalize() if (_title := heading) else heading)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=HelpFormatter,
        description="Generate the data required to run TPC-H queries.\n\nUsage: %(prog)s [OPTIONS]",
        usage=argparse.SUPPRESS,
    )
    parser.add_argument(
        "-sf",
        "--scale-factor",
        default=constants.SCALE_FACTOR_DEFAULT,
        metavar="",
        help=f"Scale the database by this factor (default: %(default)s)\n{TABLE_SCALE_FACTOR}",
        choices=constants.SCALE_FACTORS,
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable more detailed logging"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-run data generation, regardless of whether `--scale-factor` is already on disk",
    )
    TPCHGen.from_argparse(parser).run()
