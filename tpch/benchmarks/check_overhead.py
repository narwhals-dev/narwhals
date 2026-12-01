"""Check that running TPC-H queries through Narwhals isn't meaningfully slower than plain pandas.

Runs `overhead_bench.py` under `bx compare --profile variants`, which alternates native
pandas and pandas via Narwhals over several rounds, and fails if any query is a
statistically significant regression of more than `MAX_OVERHEAD`. We don't require
Narwhals to be faster, just that it doesn't add significant overhead.

From the repository root, after generating the data with `python -m tpch.generate_data`:

    python -m tpch.benchmarks.check_overhead

Extra arguments are passed to `bx compare`, e.g. `--rounds 8 --processes 3`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

TPCH_DIR = Path(__file__).resolve().parents[1]
MAX_OVERHEAD = 0.15
COMPARE = [
    "bx",
    "compare",
    ".",
    "--no-log",
    "--no-ingest",
    "--profile=variants",
    "--vary=impl",
    "--json",
    "--rounds=6",
    "--processes=1",
    "--values=3",
]


def main() -> int:
    out = subprocess.run(  # noqa: S603
        [*COMPARE, *sys.argv[1:]],
        cwd=TPCH_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        sys.stderr.write(out.stderr)
        return out.returncode
    comparison = json.loads(out.stdout)
    problems = [
        f"{key}: {comparison[key]}"
        for key in ("missing", "failed_invariants")
        if comparison[key]
    ]
    for unit in comparison["units"]:
        query = unit["workload"]["parameters"]["query"]
        verdict = unit["verdict"]
        if "effect" not in unit:
            problems.append(f"q{query}: {verdict} ({unit.get('reason', 'no effect')})")
            continue
        effect = unit["effect"]["value"]
        sys.stdout.write(
            f"q{query}: pandas via Narwhals {effect:+.1%} vs native pandas "
            f"(noise {unit['details']['noise']:.1%}, {verdict})\n"
        )
        if verdict == "regressed" and effect > MAX_OVERHEAD:
            problems.append(
                f"q{query} is {effect:.0%} slower via Narwhals, more than the "
                f"{MAX_OVERHEAD:.0%} allowed. This suggests a real Narwhals overhead "
                "regression, see docs/overhead.md."
            )
    for problem in problems:
        sys.stderr.write(f"{problem}\n")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
