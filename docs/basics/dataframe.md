# DataFrame

To write a dataframe-agnostic function, the steps you'll want to follow are:

1. Initialise a Narwhals DataFrame or LazyFrame by passing your dataframe to `nw.from_native`.
    All the calculations stay lazy if we start with a lazy dataframe - Narwhals will never automatically trigger computation without you asking it to.

    Note: if you need eager execution, make sure to pass `eager_only=True` to `nw.from_native`.

2. Express your logic using the subset of the Polars API supported by Narwhals.
3. If you need to return a dataframe to the user in its original library, call `nw.to_native`.

Steps 1 and 3 are so common that we provide a utility `@nw.narwhalify` decorator, which allows you
to only explicitly write step 2.

Let's explore this with some simple examples.

## Example 1: descriptive statistics

Just like in Polars, we can pass expressions to `DataFrame.select` or `LazyFrame.select`.

Make a Python file with the following content:

=== "from/to_native"
    ```python exec="yes" source="above" session="df_ex1"
    import narwhals as nw
    from narwhals.typing import IntoDataFrameT, IntoLazyFrameT


    def func(df: IntoDataFrameT | IntoLazyFrameT) -> IntoDataFrameT | IntoLazyFrameT:
        return (
            nw.from_native(df)
            .select(
                a_sum=nw.col("a").sum(), a_mean=nw.col("a").mean(), a_std=nw.col("a").std()
            )
            .to_native()
        )
    ```

=== "@narwhalify"
    ```python exec="yes" source="above" session="df_ex1"
    import narwhals as nw
    from narwhals.typing import FrameT


    @nw.narwhalify
    def func(df: FrameT) -> FrameT:
        return df.select(
            a_sum=nw.col("a").sum(), a_mean=nw.col("a").mean(), a_std=nw.col("a").std()
        )
    ```

Let's try it out:

=== "pandas"
    ```python exec="yes" source="material-block" result="python" session="df_ex1"
    import pandas as pd

    df = pd.DataFrame({"a": [1, 1, 2]})
    print(func(df))
    ```

=== "Polars (eager)"
    ```python exec="yes" source="material-block" result="python" session="df_ex1"
    import polars as pl

    df = pl.DataFrame({"a": [1, 1, 2]})
    print(func(df))
    ```

=== "Polars (lazy)"
    ```python exec="yes" source="material-block" result="python" session="df_ex1"
    import polars as pl

    df = pl.LazyFrame({"a": [1, 1, 2]})
    print(func(df).collect())
    ```

=== "PyArrow"
    ```python exec="yes" source="material-block" result="python" session="df_ex1"
    import pyarrow as pa

    table = pa.table({"a": [1, 1, 2]})
    print(func(table))
    ```

## Example 2: group-by and mean

Just like in Polars, we can pass expressions to `GroupBy.agg`.
Make a Python file with the following content:

=== "from/to_native"
    ```python exec="yes" source="above" session="df_ex2"
    import narwhals as nw
    from narwhals.typing import IntoDataFrameT, IntoLazyFrameT


    def func(df: IntoDataFrameT | IntoLazyFrameT) -> IntoDataFrameT | IntoLazyFrameT:
        return nw.from_native(df).group_by("a").agg(nw.col("b").mean()).sort("a").to_native()
    ```

=== "@narwhalify"
    ```python exec="yes" source="above" session="df_ex2"
    import narwhals as nw
    from narwhals.typing import FrameT


    @nw.narwhalify
    def func(df: FrameT) -> FrameT:
        return df.group_by("a").agg(nw.col("b").mean()).sort("a")
    ```

Let's try it out:

=== "pandas"
    ```python exec="yes" source="material-block" result="python" session="df_ex2"
    import pandas as pd

    df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(df))
    ```

=== "Polars (eager)"
    ```python exec="yes" source="material-block" result="python" session="df_ex2"
    import polars as pl

    df = pl.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(df))
    ```

=== "Polars (lazy)"
    ```python exec="yes" source="material-block" result="python" session="df_ex2"
    import polars as pl

    df = pl.LazyFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(df).collect())
    ```

=== "PyArrow"
    ```python exec="yes" source="material-block" result="python" session="df_ex2"
    import pyarrow as pa

    table = pa.table({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(table))
    ```

## Example 3: horizontal sum

Expressions can be free-standing functions which accept other expressions as inputs.
For example, we can compute a horizontal sum using `nw.sum_horizontal`.

Make a Python file with the following content:

=== "from/to_native"
    ```python exec="yes" source="above" session="df_ex3"
    import narwhals as nw
    from narwhals.typing import IntoDataFrameT, IntoLazyFrameT


    def func(df: IntoDataFrameT | IntoLazyFrameT) -> IntoDataFrameT | IntoLazyFrameT:
        return (
            nw.from_native(df).with_columns(a_plus_b=nw.sum_horizontal("a", "b")).to_native()
        )
    ```

=== "@narwhalify"
    ```python exec="yes" source="above" session="df_ex3"
    import narwhals as nw
    from narwhals.typing import FrameT


    @nw.narwhalify
    def func(df: FrameT) -> FrameT:
        return df.with_columns(a_plus_b=nw.sum_horizontal("a", "b"))
    ```

Let's try it out:

=== "pandas"
    ```python exec="yes" source="material-block" result="python" session="df_ex3"
    import pandas as pd

    df = pd.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(df))
    ```

=== "Polars (eager)"
    ```python exec="yes" source="material-block" result="python" session="df_ex3"
    import polars as pl

    df = pl.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(df))
    ```

=== "Polars (lazy)"
    ```python exec="yes" source="material-block" result="python" session="df_ex3"
    import polars as pl

    df = pl.LazyFrame({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(df).collect())
    ```

=== "PyArrow"
    ```python exec="yes" source="material-block" result="python" session="df_ex3"
    import pyarrow as pa

    table = pa.table({"a": [1, 1, 2], "b": [4, 5, 6]})
    print(func(table))
    ```

## Example 4: multiple inputs

`nw.narwhalify` can be used to decorate functions that take multiple inputs as well and
return a non dataframe/series-like object.

For example, let's compute how many rows are left in a dataframe after filtering it based
on a series.

Make a Python file with the following content:

```python exec="yes" source="above" session="df_ex4"
import narwhals as nw
from narwhals.typing import DataFrameT


@nw.narwhalify(eager_only=True)
def func(df: DataFrameT, s: nw.Series, col_name: str) -> int:
    return df.filter(nw.col(col_name).is_in(s)).shape[0]
```

We require `eager_only=True` here because lazyframe doesn't support `.shape`.

Let's try it out:

=== "pandas"
    ```python exec="yes" source="material-block" result="python" session="df_ex4"
    import pandas as pd

    df = pd.DataFrame({"a": [1, 1, 2, 2, 3], "b": [4, 5, 6, 7, 8]})
    s = pd.Series([1, 3])
    print(func(df, s, "a"))
    ```

=== "Polars (eager)"
    ```python exec="yes" source="material-block" result="python" session="df_ex4"
    import polars as pl

    df = pl.DataFrame({"a": [1, 1, 2, 2, 3], "b": [4, 5, 6, 7, 8]})
    s = pl.Series([1, 3])
    print(func(df, s, "a"))
    ```

=== "PyArrow"
    ```python exec="yes" source="material-block" result="python" session="df_ex4"
    import pyarrow as pa

    table = pa.table({"a": [1, 1, 2, 2, 3], "b": [4, 5, 6, 7, 8]})
    a = pa.chunked_array([[1, 3]])
    print(func(table, a, "a"))
    ```

## Inspect a nested column's type

When an input dataframe contains a struct column, its Narwhals dtype
describes the names and types of the nested fields. Use
[`Struct.to_schema`][narwhals.dtypes.Struct.to_schema] to inspect those fields
before writing an expression that relies on them.

```python exec="yes" source="above" result="python"
import narwhals as nw
import pyarrow as pa

table = pa.table({"address": [{"city": "Oslo", "postal_code": "0150"}]})
df = nw.from_native(table)
address_type = df.schema["address"]
assert isinstance(address_type, nw.Struct)
print(dict(address_type.to_schema()))
```

The postal code is a string, so the leading zero is part of its value. This
inspects only the nested field types; it does not convert the column.
