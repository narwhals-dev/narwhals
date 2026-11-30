from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

from narwhals.compliant import EagerExpr
from narwhals.exceptions import ColumnNotFoundError
from narwhals.utils import Implementation
from pizzlies._plugin._vendored import (
    Interval,
    evaluate_output_names_and_aliases,
    isinstance_or_issubclass,
)
from pizzlies._plugin.series import DictSeries
from pizzlies._plugin.utils import _enum_categories, canonical_nans
from pizzlies._plugin.window import GROUPED_WINDOW_LEAVES, apply_window_kernel

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from typing_extensions import Self

    from narwhals.typing import IntoDType
    from narwhals.utils import Version
    from pizzlies._plugin._vendored import AliasNames, EvalNames, EvalSeries
    from pizzlies._plugin.dataframe import DictDataFrame
    from pizzlies._plugin.namespace import DictNamespace
    from pizzlies._plugin.typing import Context


def _column(df: DictDataFrame, name: str) -> DictSeries:
    """Column `name`, with the frame's dtype unless that's `Unknown`.

    With the frame's dtype, operations which combine Int64 and Float64 inputs know to
    turn ints into floats, even if the Float64 input has no values.
    """
    series = DictSeries(df.native[name], name=name, version=df._version)
    dtype = df._declared_schema[name]
    if not isinstance(dtype, df._version.dtypes.Unknown):
        series._declared_dtype = dtype
    return series


class DictExpr(EagerExpr["DictDataFrame", DictSeries]):
    _implementation: Implementation = Implementation.UNKNOWN

    def __init__(
        self,
        call: EvalSeries[DictDataFrame, DictSeries],
        *,
        evaluate_output_names: EvalNames[DictDataFrame],
        alias_output_names: AliasNames | None,
        version: Version,
        implementation: Implementation = Implementation.UNKNOWN,
    ) -> None:
        self._call = call
        self._evaluate_output_names = evaluate_output_names
        self._alias_output_names = alias_output_names
        self._version = version

    # For an aggregation reusing a Series method: `(input expr, method name, kwargs)`.
    # `DictGroupBy.agg` uses it to evaluate the input once over the whole frame, rather
    # than once per group, when the input is elementwise.
    _agg_source: tuple[DictExpr, str, dict[str, Any]] | None = None

    def _reuse_series(
        self, method_name: str, *, returns_scalar: bool = False, **kwargs: Any
    ) -> Self:
        result = super()._reuse_series(
            method_name, returns_scalar=returns_scalar, **kwargs
        )
        if returns_scalar:
            result._agg_source = (self, method_name, kwargs)
        return result

    # Arguments which don't depend on the data are checked when the expression is
    # built, rather than evaluated, so that lazy frames raise straight away too.
    def cast(self, dtype: IntoDType) -> Self:
        if isinstance_or_issubclass(dtype, self._version.dtypes.Enum):
            _enum_categories(dtype, self._version)
        return super().cast(dtype)

    def _reuse_series_namespace(
        self, series_namespace: Any, method_name: str, **kwargs: Any
    ) -> Self:
        if series_namespace == "dt" and method_name == "truncate":
            Interval.parse(kwargs["every"])
        elif series_namespace == "dt" and method_name == "offset_by":
            Interval.parse_no_constraints(kwargs["by"])
        return super()._reuse_series_namespace(series_namespace, method_name, **kwargs)

    # Narwhals broadcasts scalar-like expressions in `select`/`with_columns`, and keeps
    # no metadata on the result. Lazy frames read the columns an expression uses from it.
    def broadcast(self) -> Self:
        result = super().broadcast()
        result._opt_metadata = self._opt_metadata
        return result

    # Renaming keeps the values, so it keeps `_agg_source` too.
    def alias(self, name: str) -> Self:
        result = super().alias(name)
        result._agg_source = self._agg_source
        return result

    def _with_alias_output_names(
        self, alias_name: Callable[[str], str] | None, /
    ) -> Self:
        result = super()._with_alias_output_names(alias_name)
        result._agg_source = self._agg_source
        return result

    @classmethod
    def from_column_names(
        cls, evaluate_column_names: EvalNames[DictDataFrame], /, *, context: Context
    ) -> Self:
        def func(df: DictDataFrame) -> list[DictSeries]:
            try:
                return [_column(df, name) for name in evaluate_column_names(df)]
            except KeyError as e:
                if error := df._check_columns_exist(evaluate_column_names(df)):
                    raise error from e
                raise

        return cls(
            func,
            evaluate_output_names=evaluate_column_names,
            alias_output_names=None,
            version=context._version,
        )

    @classmethod
    def from_column_indices(cls, *column_indices: int, context: Context) -> Self:
        def names(df: DictDataFrame) -> list[str]:
            columns = df.columns
            try:
                return [columns[i] for i in column_indices]
            except IndexError:
                msg = (
                    f"Column indices {list(column_indices)} are out of range for a "
                    f"frame with {len(columns)} columns."
                )
                raise ColumnNotFoundError(msg) from None

        def func(df: DictDataFrame) -> list[DictSeries]:
            return [_column(df, name) for name in names(df)]

        return cls(
            func,
            evaluate_output_names=names,
            alias_output_names=None,
            version=context._version,
        )

    def __narwhals_namespace__(self) -> DictNamespace:
        from pizzlies._plugin.namespace import DictNamespace

        return DictNamespace(version=self._version)

    def ewm_mean(
        self,
        *,
        com: float | None,
        span: float | None,
        half_life: float | None,
        alpha: float | None,
        adjust: bool,
        min_samples: int,
        ignore_nulls: bool,
    ) -> Self:
        return self._reuse_series(
            "ewm_mean",
            com=com,
            span=span,
            half_life=half_life,
            alpha=alpha,
            adjust=adjust,
            min_samples=min_samples,
            ignore_nulls=ignore_nulls,
        )

    def _is_close_float_promote(self) -> Self:
        return self.cast(self._version.dtypes.Float64())

    def _pruned(self, df: DictDataFrame, *extra: str) -> DictDataFrame:
        """`df` narrowed to the columns this expression reads, plus `extra`.

        A `col`-rooted chain with no expressifiable arguments reads only its root
        columns and those its nodes name in `partition_by`/`order_by` (`over`,
        `first`, `last`). Any node carrying `exprs` (e.g.
        `fill_null(nw.col("b").mean())`) may reference other columns, so it keeps
        the whole frame, as does any other root (`all`, `nth`, selectors, ...).
        """
        op_nodes = list(self._metadata.op_nodes_reversed())
        if op_nodes[-1].name != "col" or any(node.exprs for node in op_nodes):
            return df
        named = (
            name
            for node in op_nodes
            for key in ("partition_by", "order_by")
            for name in node.kwargs.get(key, ())
        )
        names = (*self._evaluate_output_names(df), *named, *extra)
        return df.simple_select(*dict.fromkeys(names))

    def _sort_then(self, order_by: Sequence[str], method_name: str) -> Self:
        """`first`/`last` after sorting only the columns this expression reads."""

        def func(df: DictDataFrame) -> Sequence[DictSeries]:
            source = self._pruned(df, *order_by)
            sorted_df = source.sort(*order_by, descending=False, nulls_last=False)
            return getattr(self, method_name)()(sorted_df)

        return self._from_callable(
            func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            context=self,
        )

    def first(self, order_by: Sequence[str] = ()) -> Self:
        return self._sort_then(order_by, "first") if order_by else super().first()

    def last(self, order_by: Sequence[str] = ()) -> Self:
        return self._sort_then(order_by, "last") if order_by else super().last()

    def _over_without_partition_by(self, order_by: Sequence[str]) -> Self:
        # e.g. `nw.col('a').cum_sum().over(order_by=key)`: no grouping needed.
        assert order_by  # noqa: S101
        # NB: `is_scalar_like` here is the *whole-expression* property: an
        # all-aggregation/literal expression collapses to a single value that
        # `over` must broadcast back. `over` below instead branches on the *leaf
        # node* kind to pick a dispatch path. Both mirror the PyArrow backend.
        meta = self._metadata

        def func(df: DictDataFrame) -> Sequence[DictSeries]:
            source = self._pruned(df, *order_by)
            if error := source._check_columns_exist(order_by):
                raise error
            order = source._sorted_indices(order_by, descending=False, nulls_last=False)
            results = self(source._gather_positions(order))
            if meta.is_scalar_like:
                # `over` is length-preserving, so broadcast the scalar result back.
                size = len(df)
                return [
                    s._with_native([s.native[0] if s.native else None] * size)
                    for s in results
                ]
            # Un-permute the sorted results: row `i` sits at `position[i]` after sorting.
            position = [0] * len(order)
            for sorted_index, original_index in enumerate(order):
                position[original_index] = sorted_index
            return [
                s._with_native(list(map(s.native.__getitem__, position))) for s in results
            ]

        return self._from_callable(
            func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            context=self,
        )

    @staticmethod
    def _partition_indices(
        df: DictDataFrame, partition_by: Sequence[str], order_by: Sequence[str]
    ) -> dict[Any, list[int]]:
        """Group row indices by partition key, each group in `order_by` order.

        One global sort (ascending, nulls first) replaces the per-group sorts:
        iterating rows in sorted order and bucketing by key yields groups whose
        indices are already ordered. Null keys work natively. Single-key
        partitions skip the per-row tuple, mirroring `_join_keys`.
        """
        key_columns = [canonical_nans(df.native[name]) for name in partition_by]
        order: Sequence[int] = (
            df._sorted_indices(order_by, descending=False, nulls_last=False)
            if order_by
            else range(len(df))
        )
        groups: dict[Any, list[int]] = {}

        keys = (
            key_columns[0]
            if len(key_columns) == 1
            else list(zip(*key_columns, strict=True))
        )
        for index in order:
            groups.setdefault(keys[index], []).append(index)
        return groups

    def _evaluate_per_partition(
        self,
        df: DictDataFrame,
        partition_by: Sequence[str],
        order_by: Sequence[str],
        *,
        broadcast: bool,
    ) -> Sequence[DictSeries]:
        """Evaluate the whole expression once per partition, in `order_by` order.

        Each result is scattered back to the partition's original row positions.
        """
        groups = self._partition_indices(df, partition_by, order_by)
        if not groups:
            # Empty frame: evaluate once for the output names, but keep no rows (an
            # aggregation gives one).
            return [series._with_native(series.native[:0]) for series in self(df)]

        # Gather only the columns the expression reads into each sub-frame.
        source = self._pruned(df)

        num_rows = len(df)
        outputs: list[list[Any]] = []
        names: list[str] = []
        for indices in groups.values():
            partition = source._gather_positions(indices)
            results = self(partition)
            if not outputs:
                outputs = [[None] * num_rows for _ in results]
                names = [s.name for s in results]
            for out, series in zip(outputs, results, strict=True):
                values = series.native
                if broadcast:
                    value = values[0] if values else None
                    for i in indices:
                        out[i] = value
                else:
                    for i, value in zip(indices, values, strict=True):
                        out[i] = value
        version = df._version
        return [
            DictSeries(values, name=name, version=version)
            for name, values in zip(names, outputs, strict=True)
        ]

    def _over_grouped_kernel(
        self, partition_by: Sequence[str], order_by: Sequence[str]
    ) -> Self | None:
        """Fast path for `col(name).<window_leaf>(**kwargs).over(partition_by)`.

        Returns `None` (fall back to `_evaluate_per_partition`) unless the whole
        expression is a single supported window leaf reading stored columns as-is.
        Mirrors `DictGroupBy.agg`'s: exactly leaf + `col` root, nothing in between
        (a transforming node like `when/then` or arithmetic must take the general path),
        and no expression-valued leaf kwargs.
        """
        op_nodes = list(self._metadata.op_nodes_reversed())
        if not (
            len(op_nodes) == 2
            and op_nodes[0].name in GROUPED_WINDOW_LEAVES
            and op_nodes[1].name == "col"
        ):
            return None
        leaf = op_nodes[0]
        if any(self._is_expr(value) for value in leaf.kwargs.values()):
            return None
        method_name, kwargs = leaf.name, leaf.kwargs

        def func(df: DictDataFrame) -> Sequence[DictSeries]:
            if not (groups := self._partition_indices(df, partition_by, order_by)):
                return self(df)
            output_names, aliases = evaluate_output_names_and_aliases(self, df, [])
            version = df._version
            kernel = partial(
                apply_window_kernel,
                method_name=method_name,
                groups=groups,
                num_rows=len(df),
                kwargs=kwargs,
                version=version,
            )
            return [
                DictSeries(kernel(column=df.native[name]), name=alias, version=version)
                for name, alias in zip(output_names, aliases, strict=True)
            ]

        return self._from_callable(
            func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            context=self,
        )

    def over(self, partition_by: Sequence[str], order_by: Sequence[str]) -> Self:
        result = self._over(partition_by, order_by)
        window_columns = [*partition_by, *order_by]

        def func(df: DictDataFrame) -> Sequence[DictSeries]:
            if error := df._check_columns_exist(window_columns):
                raise error
            return result(df)

        return result._from_callable(
            func,
            evaluate_output_names=result._evaluate_output_names,
            alias_output_names=result._alias_output_names,
            context=result,
        )

    def _over(self, partition_by: Sequence[str], order_by: Sequence[str]) -> Self:
        if not partition_by:
            return self._over_without_partition_by(order_by)
        # Branch on the *leaf node* kind (not the whole-expression `is_scalar_like`
        # used in `_over_without_partition_by`): a scalar-like leaf (`sum`, `mean`,
        # ...) is one value per partition and takes the fast group-by path below;
        # anything else is a window leaf (one value per row) evaluated per partition.
        if not self._metadata.current_node.kind.is_scalar_like:
            # Window leaf (e.g. `cum_sum`, `fill_null(strategy=...)`, `rank`):
            # one value per row, so a group-by cannot represent the result.
            # Try the streaming grouped kernel first; it falls back to the
            # general per-partition evaluation for anything it cannot handle.
            if (fast := self._over_grouped_kernel(partition_by, order_by)) is not None:
                return fast

            def window_func(df: DictDataFrame) -> Sequence[DictSeries]:
                return self._evaluate_per_partition(
                    df, partition_by, order_by, broadcast=False
                )

            return self._from_callable(
                window_func,
                evaluate_output_names=self._evaluate_output_names,
                alias_output_names=self._alias_output_names,
                context=self,
            )

        # Aggregating leaf (e.g. `nw.col('a').sum().over('b')`): one value per
        # partition, computed with a single `group_by` pass and broadcast back to
        # each original row via a plain dict lookup (the eager equivalent of
        # arrow's group_by + left join, minus the join).
        def func(df: DictDataFrame) -> Sequence[DictSeries]:
            _, aliases = evaluate_output_names_and_aliases(self, df, [])

            if set(aliases).intersection(partition_by):
                # E.g. `df.with_columns(nw.all().sum().over('a'))`: the group-by
                # output would collide with the key columns, but per-partition
                # evaluation has no such clash. The leaf is scalar-like here, so
                # broadcast its single value per partition.
                return self._evaluate_per_partition(
                    df, partition_by, order_by, broadcast=True
                )

            version = df._version
            # Broadcast target: each input row's partition key, in original order.
            # `None` keys are handled natively since Python tuples are hashable.
            original_keys = list(
                zip(
                    *(canonical_nans(df.native[name]) for name in partition_by),
                    strict=True,
                )
            )
            grouping = (
                self._pruned(df, *partition_by, *order_by).sort(
                    *order_by, descending=False, nulls_last=False
                )
                if order_by
                else df
            )
            tmp = grouping.group_by(partition_by, drop_null_keys=False).agg(self)
            # Hash keys, as `original_keys` (`tmp` holds the original key values).
            tmp_keys = list(
                zip(
                    *(canonical_nans(tmp.native[name]) for name in partition_by),
                    strict=True,
                )
            )
            lookups = {
                alias: dict(zip(tmp_keys, tmp.native[alias], strict=True))
                for alias in aliases
            }
            return [
                DictSeries(
                    [lookups[alias][key] for key in original_keys],
                    name=alias,
                    version=version,
                )
                for alias in aliases
            ]

        return self._from_callable(
            func,
            evaluate_output_names=self._evaluate_output_names,
            alias_output_names=self._alias_output_names,
            context=self,
        )
