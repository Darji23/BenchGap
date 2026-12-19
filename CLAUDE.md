# Rules for working on BenchGap

- **Never invent results.** Numbers in README.md or docs/findings.md must come from
  `results/summary.csv` with `synthetic=False`. Demo and mock output is never a finding.
- **Never edit, delete or overwrite `results/raw/`.** If settings change, change `experiment`
  in the config. The runner refuses to mix settings; do not work around that.
- **One change per workload.** `checks.py` enforces it. Do not loosen a check to make a build pass.
- **A broken run is not a slow server.** Raise `RunError`; never record it as a capacity failure.
- **No cause without evidence.** If server metrics do not support a cause, report "unexplained".
- Window selection and the latency target are fixed before the full runs. Do not tune them
  after seeing results.
- Never expose the server outside localhost: it runs in vLLM dev mode.
- vLLM is pinned. Before changing the version, re-read its `TimedTrace` class, the default
  cache block size, and the metric names used in `server.py`.

Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'`
Test: `.venv/bin/python -m pytest -q`
See PLAN.md for the phases and README.md for the commands.
