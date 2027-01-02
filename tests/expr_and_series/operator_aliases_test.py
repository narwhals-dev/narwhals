from __future__ import annotations

import pytest

import narwhals as nw
from tests.utils import Constructor, ConstructorEager, assert_equal_data

EXPR_ALIASES = {
    "add": "__add__",
    "and_": "__and__",
    "eq": "__eq__",
    "floordiv": "__floordiv__",
    "ge": "__ge__",
    "gt": "__gt__",
    "le": "__le__",
    "lt": "__lt__",
    "mod": "__mod__",
    "mul": "__mul__",
    "ne": "__ne__",
    "neg": "__neg__",
    "not_": "__invert__",
    "or_": "__or__",
    "pow": "__pow__",
    "sub": "__sub__",
    "truediv": "__truediv__",
    "xor": "__xor__",
}
SERIES_ALIASES = {
    "eq": "__eq__",
    "ge": "__ge__",
    "gt": "__gt__",
    "le": "__le__",
    "lt": "__lt__",
    "ne": "__ne__",
    "not_": "__invert__",
    "pow": "__pow__",
}


@pytest.mark.parametrize(("alias", "dunder"), EXPR_ALIASES.items())
def test_expr_alias_is_operator(alias: str, dunder: str) -> None:
    assert getattr(nw.Expr, alias) is getattr(nw.Expr, dunder)


@pytest.mark.parametrize(("alias", "dunder"), SERIES_ALIASES.items())
def test_series_alias_is_operator(alias: str, dunder: str) -> None:
    assert getattr(nw.Series, alias) is getattr(nw.Series, dunder)


def test_expr_aliases(constructor: Constructor) -> None:
    data = {"a": [1, 2, 3], "b": [3, 2, 1], "x": [True, True, False]}
    df = nw.from_native(constructor(data))
    a, b, x = nw.col("a"), nw.col("b"), nw.col("x")
    result = df.select(
        add=a.add(b),
        sub=a.sub(b),
        mul=a.mul(2),
        pow=a.pow(2),
        eq=a.eq(b),
        ge=a.ge(2),
        and_=x.and_(a.lt(3)),
        not_=x.not_(),
        neg=a.neg(),
    )
    expected = {
        "add": [4, 4, 4],
        "sub": [-2, 0, 2],
        "mul": [2, 4, 6],
        "pow": [1, 4, 9],
        "eq": [False, True, False],
        "ge": [False, True, True],
        "and_": [True, True, False],
        "not_": [False, False, True],
        "neg": [-1, -2, -3],
    }
    assert_equal_data(result, expected)


def test_series_aliases(constructor_eager: ConstructorEager) -> None:
    data = {"a": [1, 2, 3], "b": [3, 2, 1], "x": [True, True, False]}
    df = nw.from_native(constructor_eager(data), eager_only=True)
    a, b, x = df["a"], df["b"], df["x"]
    result = {"eq": a.eq(b), "lt": a.lt(2), "pow": a.pow(2), "not_": x.not_()}
    expected = {
        "eq": [False, True, False],
        "lt": [True, False, False],
        "pow": [1, 4, 9],
        "not_": [False, False, True],
    }
    assert_equal_data(result, expected)


@pytest.mark.parametrize("alias", ["eq", "pow", "sub"])
def test_expr_alias_argument_is_positional_only(alias: str) -> None:
    with pytest.raises(TypeError):
        getattr(nw.col("a"), alias)(other=1)
