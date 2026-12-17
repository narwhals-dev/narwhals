from __future__ import annotations

from typing import TYPE_CHECKING

from narwhals._compliant import LazyExprNamespace
from narwhals._compliant.any_namespace import MapNamespace

if TYPE_CHECKING:
    from sqlframe.base.column import Column

    from narwhals._spark_like.expr import SparkLikeExpr
    from narwhals.typing import NonNestedLiteral


class SparkLikeExprMapNamespace(
    LazyExprNamespace["SparkLikeExpr"], MapNamespace["SparkLikeExpr"]
):
    def get(self, key: NonNestedLiteral) -> SparkLikeExpr:
        def func(expr: Column) -> Column:
            F = self.compliant._F
            return F.element_at(expr, F.lit(key))

        return self.compliant._with_elementwise(func)

    def keys(self) -> SparkLikeExpr:
        return self.compliant._with_elementwise(self._keys)

    def len(self) -> SparkLikeExpr:
        def func(expr: Column) -> Column:
            return self.compliant._F.array_size(self._keys(expr)).cast("int")

        return self.compliant._with_elementwise(func)

    def _keys(self, expr: Column) -> Column:
        # SQLFrame 3.22 doesn't have F.map_keys.
        return self.compliant._F.call_function("map_keys", expr)
