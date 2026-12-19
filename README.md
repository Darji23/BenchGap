# BenchGap

**How wrong is your LLM benchmark?**

Teams load-test an LLM server, then buy GPUs based on the answer. The test is usually simpler
than real traffic, so the answer can be wrong. BenchGap measures how wrong, for five common
shortcuts, in percent, GPUs and dollars, and uses the server's own metrics to say why.

> **Status:** the code is complete and tested without a GPU. No GPU results exist yet.

## What it compares

Each run changes one thing about a baseline built from real
[BurstGPT](https://github.com/HPMLL/BurstGPT) traffic.

| Run | What changes | What the shortcut hides |
|---|---|---|
| Baseline | Nothing: real lengths and timing, some shared prefixes | Reference |
| A | Every request has the average length | Length variety |
| B | Evenly spaced arrivals | Bursts |
| C | Fixed users who wait for each reply | Queues: a slow server gets fewer requests |
| D | No shared prefixes | Cache looks too weak |
| E | All prompts cut from the same text | Cache looks too strong |

**Capacity** is the highest request rate that keeps p99 time-to-first-token under the target
(500 ms by default) with no failures and no growing queue.

Setup: one NVIDIA L4, vLLM 0.35.0, Qwen3-4B. All settings are in
[configs/experiment.yaml](configs/experiment.yaml).

## Steps

### 1. Try it on your computer (no GPU)

Needs [uv](https://docs.astral.sh/uv/). On macOS or Linux:

```bash
uv venv --python 3.12 .venv
```
```bash
uv pip install --python .venv/bin/python -e '.[dev]'
```
```bash
.venv/bin/python -m pytest -q
```
```bash
.venv/bin/benchgap build
```
```bash
.venv/bin/benchgap demo
```

`build` downloads BurstGPT (52 MB) and writes the workload files. `demo` runs the whole
pipeline on a toy simulator and writes `results/demo/report.md`. Demo numbers are simulated
and say nothing about real GPUs.

### 2. Push to GitHub

Colab clones the repository, so push your branch first. Include `data/workloads`.

### 3. Run on Colab

Open [notebooks/colab_run.ipynb](notebooks/colab_run.ipynb) in Colab, choose an **L4 GPU**
runtime, set `BRANCH` in the first cell, and run the cells in order:

| Cell | Command | Purpose |
|---|---|---|
| Check | `benchgap preflight` | Stops if the GPU or vLLM version is wrong |
| Mock | `benchgap mock-check` | The real client must find a known limit within 5% |
| Floor | `benchgap floor` | Is the latency target reachable with no load? |
| Pilot | `benchgap search --stage pilot` | Baseline and C |
| Main | `benchgap search --stage main` | All six workloads |
| Explain | `benchgap search --stage explain` | Baseline at the rates A, B and C claimed |
| Report | `benchgap report` | Table, charts, causes |
| Windows | `benchgap search --stage windows` | Repeat on two other stretches of traffic |
| Sensitivity | `benchgap search --stage sensitivity` | Prefix sharing and a burstier window |

Results are saved to Google Drive after every run. **If Colab disconnects, run the cells
again:** finished runs are skipped.

**Stop after Floor** if it says `UNREACHABLE` or `TIGHT`. Raise `slo.ttft_p99_ms`, give
`experiment` a new name, push, and start again. Decide this before the main runs, not after.

**Budget.** `benchgap estimate --rate 2` predicts about 5 hours for the pilot, 10 more for
main, 25 for windows and 8 for sensitivity if the GPU handles 2 requests/s. Use the pilot's
capacity to get a better figure. Main plus Explain is enough for a first result.

### 4. Build the report

Copy `benchgap/results` from Drive into `results/`, then:

```bash
.venv/bin/benchgap report
```

This writes `results/report.md`, `results/summary.csv` and `results/charts/`.

## Reading the result

- **Error above 0:** the shortcut is too optimistic, so you would buy too few GPUs.
- **Error below 0:** too pessimistic, so you would buy too many.
- **Unexplained:** the gap is real, but the server's metrics do not show why.
- **Warnings** (`client_lag`, `client_cpu`): the load generator may have been the bottleneck.
  Do not trust those runs.

GPU cost uses the example price in the config. Put in your own.

## Other servers

[configs/external.yaml](configs/external.yaml) points at a server you started yourself, such
as SGLang or a Parasail dedicated instance:

```bash
.venv/bin/benchgap --config configs/external.yaml search --stage pilot
```

This still needs the `vllm` package for its client, so run it on Linux. The server must accept
token-id prompts on `/v1/completions`. This path has only been tested against the mock server,
not SGLang or Parasail. Do not use a shared serverless endpoint: you would measure its rate
limits and other customers' traffic.

## Layout

| Path | Purpose |
|---|---|
| `src/benchgap/trace.py` | Load BurstGPT, choose windows by a fixed rule |
| `src/benchgap/workloads.py` | Build the workload files |
| `src/benchgap/checks.py` | Stop if a workload changes more than one thing |
| `src/benchgap/server.py` | Start vLLM, reset its cache, record its metrics |
| `src/benchgap/runner.py` | Run `vllm bench serve` once and save the raw result |
| `src/benchgap/metrics.py` | Latency percentiles and pass or fail |
| `src/benchgap/search.py` | Find the capacity |
| `src/benchgap/experiment.py` | Stages, the floor check and time estimates |
| `src/benchgap/report.py` | Table, charts and causes |
| `src/benchgap/simulator.py`, `mock_server.py` | Testing without a GPU |

## Limits

One small GPU, one model, random prompt text, assumed prefix sharing, and hours of traffic
squeezed into minutes. Treat the percentage gaps as the result, not the requests per second.
More in [docs/findings.md](docs/findings.md).

Related work: [ServeGen](https://arxiv.org/abs/2505.09999) showed that realistic workloads
matter for provisioning. BenchGap separates the error by cause.
