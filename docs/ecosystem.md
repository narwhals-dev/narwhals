---
render_macros: true
---

{% from "cards.html" import project_card_light_dark %}
{% from "cards.html" import project_card %}

# Ecosystem

The Narwhals Ecosystem is comprised of tools that rely on us and the tabular data packages we support either directly or through 
the [plugins system](/narwhals/extending/)

## Used by

The following is a non-exhaustive list of {{ projects.downstream | length }} libraries and tools that choose to use Narwhals
for their dataframe interoperability needs:

<div class="project-grid">

{% for project in projects.downstream %}
    {% if 'logo_dark' not in project %}
        {{ project_card(project.name, project.homepage, project.logo_light) }}
    {% else %}
        {{ project_card_light_dark(project.name, project.homepage, project.logo_light, project.logo_dark) }}
    {% endif %}
{% endfor %}

</div>

If your project is missing from the list, feel free to open a PR to add it.

If you would like to chat with us, or if you need any support, please [join our Discord server](https://discord.gg/V3PqtB4VA4).

## Builtins: Directly Supported Tabular Data Packages

Narwhals directly provides support for {{ projects.upstream | length }} tabular data packages.

<div class="project-grid">

{% for project in projects.upstream %}
    {% if 'logo_dark' not in project %}
        {{ project_card(project.name, project.homepage, project.logo_light) }}
    {% else %}
        {{ project_card_light_dark(project.name, project.homepage, project.logo_light, project.logo_dark) }}
    {% endif %}
{% endfor %}

</div>

## Plugins: Externally Supported Tabular Data Packages

Narwhals additionally provides support for {{ projects.plugin | length }} tabular data package(s), through plugins.
See [Extensions and Plugins](/narwhals/extending/) for how to write your own plugin and bring Narwhals to another tabular data package.

<div class="project-grid">

{% for project in projects.plugin %}
    {% if 'logo_dark' not in project %}
        {{ project_card(project.name, project.homepage, project.logo_light) }}
    {% else %}
        {{ project_card_light_dark(project.name, project.homepage, project.logo_light, project.logo_dark) }}
    {% endif %}
{% endfor %}

</div>

## Other Related projects

### Array API

Array counterpart to the DataFrame API, see [here](https://data-apis.org/array-api/2022.12/index.html).

### PyCapsule Interface

Allows C extension modules to safely share pointers to C data structures with Python code
and other C modules, encapsulating the pointer with a name and optional destructor to
manage resources and ensure safe access,
see [here](https://arrow.apache.org/docs/format/CDataInterface/PyCapsuleInterface.html) for details.

Narwhals supports exporting a DataFrame or a Series via the Arrow PyCapsule Interface,
and importing them with `DataFrame.from_arrow` and `Series.from_arrow`. See
[Universal dataframe support with the Arrow PyCapsule Interface + Narwhals](https://labs.quansight.org/blog/narwhals-pycapsule)
for how you can use them together.

#### chDB

In [chDB](https://github.com/chdb-io/chdb) 4.3.0 and later, `DataStore` implements the Arrow
PyCapsule Interface, so you can pass a lazy query directly to `DataFrame.from_arrow`.
This example requires PyArrow 14.0.0 or later.

```python
from chdb.datastore import DataStore

import narwhals as nw

numbers = DataStore.from_numbers(3).sort_values("number", ascending=False)
df = nw.DataFrame.from_arrow(numbers, backend="pyarrow")
```

Calling `from_arrow` runs the sort in chDB and materialises the result as a PyArrow table.
Subsequent operations on `df` run in PyArrow.

If you already have a SQL query, `chdb.query(sql, "Arrow")` executes it immediately.
You can pass its result to `DataFrame.from_arrow` too.

### Ibis

Pitched as "The portable Dataframe library", Ibis provides a Pythonic frontend
to various SQL (as well as Polars LazyFrame) engines. Some differences with Narwhals are:

* Narwhals allows you to write "Dataframe X in, Dataframe X out" functions.
  Ibis allows materialising to pandas, Polars (eager), and PyArrow, but has
  no way to get back to the input type exactly (e.g. `Enum`s don't round-trip in Ibis)
* Narwhals respects input data types as much as possible, Ibis doesn't
  support Categorical / Enum.
* Narwhals separates between lazy and eager APIs, with the eager API
  providing very fine control over dataframe operations (slicing rows and
  columns, iterating over rows, getting values out of the dataframe as
  Python scalars). Ibis is more focused on lazy execution.
* Narwhals is extremely lightweight and comes with zero required dependencies,
  Ibis requires pandas and PyArrow for all backends.
* Narwhals uses a subset of the Polars API, Ibis uses its own
  pandas/dplyr-inspired API.
* Ibis currently supports more backends than Narwhals
* Narwhals supports pandas and Dask, which Ibis has deprecated support for.

Although people often ask about the two tools, we consider them to be
very different and not in competition. In particular,
**Narwhals supports ibis Tables**, meaning that dataframe-agnostic code
written using Narwhals' lazy API also supports Ibis.
