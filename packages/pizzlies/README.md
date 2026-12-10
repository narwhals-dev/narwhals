# pizzlies

<p align="center">
  <img src="https://raw.githubusercontent.com/narwhals-dev/narwhals/main/packages/pizzlies/pizzlies.jpg" alt="A grizzly bear soaring over the Arctic while a polar bear cub looks up at it" width="400">
</p>

A dataframe library written in plain Python. Its only dependency is
[Narwhals](https://github.com/narwhals-dev/narwhals), its API is Narwhals' (so, a subset of
Polars'), and its data is just a `dict` of `list`s.

```console
pip install pizzlies
```

## Why?

It's not fast: it's 10-30x slower than Polars on TPC-H at scale factor 0.1 (600k rows in the
largest table). But it doesn't need to be for a lot of jobs, and in exchange you get:

- **No compiled code.** If Python runs there, so does `pizzlies`: new Python versions on day
  one, free-threaded builds, Pyodide, odd platforms without wheels.
- **Tiny installs.** 0.3 MB, plus 2.1 MB for Narwhals. Polars, PyArrow and pandas are each
  around 100-180 MB, which matters for Docker images, Lambda layers and CI caches.
- **Fast imports.** About 40 ms, most of which is Narwhals. Handy for CLIs and cold starts.
- **Easy debugging.** Step into any operation with `pdb`, or just read the source. Your data
  is a dict of lists you can print and poke at.
- **A lightweight test backend.** If you write dataframe-agnostic code with Narwhals, you can
  run it against `pizzlies` without installing anything heavy.

## Usage

```python
import pizzlies as pz

df = pz.from_dict({"a": [1, 2, 3], "b": [4.0, None, 6.0]})
df.with_columns(c=pz.col("a") * 2).select(pz.col("c").sum(), pz.col("b").mean())
df.to_native()  # {'a': [1, 2, 3], 'b': [4.0, None, 6.0]}
```

There are lazy frames too, via `df.lazy()` or `pz.scan_parquet`, which only read the columns
a query needs. Parquet is read by a small pure-Python reader (zstd needs Python 3.14+ or
`pip install 'pizzlies[zstd]'`). For the rest of the API, see the
[Narwhals docs](https://narwhals-dev.github.io/narwhals/).

`pizzlies` is also a Narwhals plugin, so once it's installed, Narwhals accepts plain dicts:

```python
import narwhals as nw

df = nw.from_native({"a": [1, 2, 3]}, eager_only=True)
df.select(nw.col("a").sum()).to_native()  # {'a': [6]}
```

## Limitations

Where `pizzlies` can't do what Polars does, it raises rather than give a different answer.
The exceptions are a few places where it follows Python: NaN comparisons follow IEEE 754
(`NaN == NaN` is false), every integer is `Int64` and every float `Float64`, and a frame
with no columns has no rows. Data isn't copied, so don't modify a frame's lists in place.

## Development

`pizzlies` lives in the Narwhals repo but has its own environment and lock file.
`run_tests.py` runs both its own tests and Narwhals' test suite against it, skipping the
known failures in `known_failures.txt`:

```console
python packages/pizzlies/run_tests.py           # excludes known failures
python packages/pizzlies/run_tests.py --all     # includes known failures
python packages/pizzlies/run_tests.py --update  # regenerate known_failures.txt
```

`benchmark.py` reproduces the size, import time and TPC-H numbers.
