from __future__ import annotations

from typing import TYPE_CHECKING

from ibis import cases, literal

from narwhals._compliant import LazyExprNamespace
from narwhals._compliant.any_namespace import ListNamespace

if TYPE_CHECKING:
    import ibis.expr.types as ir

    from narwhals._ibis.expr import IbisExpr
    from narwhals.typing import NonNestedLiteral


class IbisExprListNamespace(LazyExprNamespace["IbisExpr"], ListNamespace["IbisExpr"]):
    def len(self) -> IbisExpr:
        return self.compliant._with_callable(lambda expr: expr.length())

    def unique(self, *, maintain_order: bool) -> IbisExpr:
        if maintain_order:
            msg = "`maintain_order=True` is not supported for the Ibis backend."
            raise NotImplementedError(msg)
        return self.compliant._with_callable(lambda expr: expr.unique())

    def contains(self, item: NonNestedLiteral) -> IbisExpr:
        if item is None:
            return self.compliant._with_callable(
                lambda expr: expr.filter(lambda x: x.isnull()).length() > 0
            )
        return self.compliant._with_callable(lambda expr: expr.contains(item))

    def get(self, index: int) -> IbisExpr:
        def _get(expr: ir.ArrayColumn) -> ir.Column:
            return expr[index]

        return self.compliant._with_callable(_get)

    def min(self) -> IbisExpr:
        return self.compliant._with_callable(lambda expr: expr.mins())

    def max(self) -> IbisExpr:
        return self.compliant._with_callable(lambda expr: expr.maxs())

    def mean(self) -> IbisExpr:
        return self.compliant._with_callable(lambda expr: expr.means())

    def median(self) -> IbisExpr:
        def func(expr: ir.ArrayColumn) -> ir.Value:
            arr_sorted = expr.filter(lambda x: x.notnull()).sort()
            n = arr_sorted.length()
            mid = n // 2
            hi = arr_sorted[mid].cast("float64")
            # Works without the cast, but this satisfies pyright
            lo = arr_sorted[(mid - 1).cast("int64")].cast("float64")  # pyrefly: ignore[bad-index]  # ibis's `Value.cast` overloads use `type[...]`, which resolves to `Value.type` under pyrefly's scoping
            return cases(
                (n.isnull(), literal(None)),
                (n == literal(0), literal(None)),
                (n % 2 == 0, (lo + hi) / 2),  # pyrefly: ignore[unsupported-operation]  # ibis's `Value.cast` overloads use `type[...]`, which resolves to `Value.type` under pyrefly's scoping
                else_=hi,
            )

        return self.compliant._with_callable(func)

    def sum(self) -> IbisExpr:
        def func(expr: ir.ArrayColumn) -> ir.Value:
            expr_no_nulls = expr.filter(lambda x: x.notnull())
            len = expr_no_nulls.length()
            return cases(
                (len.isnull(), literal(None)),
                (len == literal(0), literal(0)),
                else_=expr.sums(),
            )

        return self.compliant._with_callable(func)

    def sort(self, *, descending: bool, nulls_last: bool) -> IbisExpr:
        if descending:
            msg = "Descending sort is not currently supported for Ibis."
            raise NotImplementedError(msg)

        def func(expr: ir.ArrayColumn) -> ir.ArrayValue:
            if nulls_last:
                return expr.sort()
            expr_no_nulls = expr.filter(lambda x: x.notnull())
            expr_nulls = expr.filter(lambda x: x.isnull())
            return expr_nulls.concat(expr_no_nulls.sort())

        return self.compliant._with_callable(func)
