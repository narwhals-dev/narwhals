from __future__ import annotations

from typing import TYPE_CHECKING, Generic

from narwhals.typing import SeriesT

if TYPE_CHECKING:
    from narwhals.typing import NonNestedLiteral


class SeriesMapNamespace(Generic[SeriesT]):
    def __init__(self, series: SeriesT) -> None:
        self._narwhals_series = series

    def get(self, key: NonNestedLiteral) -> SeriesT:
        """Return the value for `key` in each map.

        The result is null where the map is null or does not contain `key`.

        Arguments:
            key: Key to look up. Its type should match the map's key type.

        Examples:
            >>> import polars as pl
            >>> import narwhals as nw
            >>> s_native = pl.Series(
            ...     [{"x": 1, "y": 2}, {"y": 3}, None], dtype=pl.Map(pl.String, pl.Int64)
            ... )
            >>> s = nw.from_native(s_native, series_only=True)
            >>> s.map.get("y").to_list()
            [2, 3, None]
        """
        return self._narwhals_series._with_compliant(
            self._narwhals_series._compliant_series.map.get(key)
        )

    def keys(self) -> SeriesT:
        """Return the keys of each map as a list.

        Keys with null values are included. Null maps return null.
        Key order depends on the backend.

        Examples:
            >>> import polars as pl
            >>> import narwhals as nw
            >>> s_native = pl.Series(
            ...     [{"x": 1, "y": 2}, {"x": None}, {}, None],
            ...     dtype=pl.Map(pl.String, pl.Int64),
            ... )
            >>> s = nw.from_native(s_native, series_only=True)
            >>> s.map.keys().to_list()
            [['x', 'y'], ['x'], [], None]
        """
        return self._narwhals_series._with_compliant(
            self._narwhals_series._compliant_series.map.keys()
        )

    def len(self) -> SeriesT:
        """Return the number of entries in each map.

        Entries with null values are counted. Null maps return null.

        Examples:
            >>> import pyarrow as pa
            >>> import narwhals as nw
            >>> maps = pa.array(
            ...     [[("x", 1), ("y", 2)], [("x", None)], [], None],
            ...     type=pa.map_(pa.string(), pa.int64()),
            ... )
            >>> s = nw.from_native(pa.chunked_array([maps]), series_only=True)
            >>> s.map.len().to_list()
            [2, 1, 0, None]
        """
        return self._narwhals_series._with_compliant(
            self._narwhals_series._compliant_series.map.len()
        )
