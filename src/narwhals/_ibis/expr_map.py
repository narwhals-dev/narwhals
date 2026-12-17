from __future__ import annotations

from typing import TYPE_CHECKING

import ibis.expr.types as ir

from narwhals._compliant import LazyExprNamespace
from narwhals._compliant.any_namespace import MapNamespace
from narwhals._ibis.utils import lit

if TYPE_CHECKING:
    from narwhals._ibis.expr import IbisExpr
    from narwhals.typing import NonNestedLiteral


class IbisExprMapNamespace(LazyExprNamespace["IbisExpr"], MapNamespace["IbisExpr"]):
    def get(self, key: NonNestedLiteral) -> IbisExpr:
        def func(expr: ir.MapColumn) -> ir.Value:
            return expr.get(lit(key))

        return self.compliant._with_callable(func)

    def keys(self) -> IbisExpr:
        def func(expr: ir.Value) -> ir.Value:
            return self._validate_map(expr, "keys").keys()

        return self.compliant._with_callable(func)

    def len(self) -> IbisExpr:
        def func(expr: ir.Value) -> ir.Value:
            # `length()` would also count arrays and strings.
            return self._validate_map(expr, "len").length().cast("uint32")

        return self.compliant._with_callable(func)

    @staticmethod
    def _validate_map(expr: ir.Value, method: str) -> ir.MapValue:
        if not isinstance(expr, ir.MapValue):
            msg = f"`map.{method}()` requires a Map expression, found {expr.type()}."
            raise TypeError(msg)
        return expr
