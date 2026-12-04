from __future__ import annotations

from typing import TYPE_CHECKING, cast

from narwhals._compliant import LazyExprNamespace
from narwhals._compliant.any_namespace import MapNamespace
from narwhals._ibis.utils import lit

if TYPE_CHECKING:
    import ibis.expr.types as ir

    from narwhals._ibis.expr import IbisExpr
    from narwhals.typing import NonNestedLiteral


class IbisExprMapNamespace(LazyExprNamespace["IbisExpr"], MapNamespace["IbisExpr"]):
    def len(self) -> IbisExpr:
        def func(expr: ir.Value) -> ir.Value:
            # NOTE: `length()` also exists on arrays and strings; raise instead of counting those.
            expr_type = expr.type()
            if not expr_type.is_map():
                msg = f"`map.len()` requires a Map expression, found {expr_type}."
                raise TypeError(msg)
            return cast("ir.MapValue", expr).length().cast("uint32")

        return self.compliant._with_callable(func)

    def get(self, key: NonNestedLiteral) -> IbisExpr:
        def func(expr: ir.MapColumn) -> ir.Value:
            return expr.get(lit(key))

        return self.compliant._with_callable(func)
