# BenchGap

**How wrong is your LLM benchmark?**

Teams load-test an LLM server, then buy GPUs based on the answer. The test is usually simpler
than real traffic, so the answer can be wrong. BenchGap measures how wrong, for five common
shortcuts, in percent, GPUs and dollars, and uses the server's own metrics to say why.

> **Status:** the code works on a Colab L4. Capacity results are not in yet.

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
(1,000 ms in this experiment, set with `--ttft-ms 1000`) with no failures and no growing queue.

Setup: one NVIDIA L4, vLLM 0.35.0, Qwen3-4B. All settings are in
[configs/experiment.yaml](configs/experiment.yaml).

## Steps

### 1. Try it on your computer (optional, no GPU)

Skip to step 3 if you only use Colab. Nothing needs to be installed locally.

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

### 2. Push to GitHub (only if you changed the code)

Colab clones the repository, so push your branch first. Include `data/workloads`.

### 3. Run on Colab

Open [notebooks/colab_run.ipynb](notebooks/colab_run.ipynb) in Colab, choose an **L4 GPU**
runtime, and run one cell at a time. Each cell has a short description and one command:

| Part | Command | Purpose |
|---|---|---|
| 2. Checks | `python -m benchgap preflight` | Is this the right GPU and vLLM version? |
| | `python -m benchgap check` | Are the workload files valid? |
| | `python -m benchgap mock-check` | The real client must find a known limit within 5% |
| | `python -m benchgap floor` | Is the latency target reachable with no load? |
| 3. Pilot | `python -m benchgap search --workload baseline` | Real capacity |
| | `python -m benchgap search --workload C` | Fixed users |
| 4. Others | `python -m benchgap search --workload A` (then B, D, E) | One cell each |
| 5. Report | `python -m benchgap explain` | Baseline at the rates A, B and C claimed |
| | `python -m benchgap report` | Table, charts, causes |
| 6. Extra | `python -m benchgap search --workload A --window w1` | Other stretches of traffic |

Useful arguments (`--help` after any command lists them all):

| Argument | Effect |
|---|---|
| `--workload` | `baseline`, `A` to `E`, `baseline-low`, `baseline-high` |
| `--window` | Stretch of traffic: `w0`, `w1`, `w2`, `bursty` |
| `--max-runs 3` | Stop after 3 new load tests; run the same command again to continue |
| `--ttft-ms 800` | Use another latency target, saved as a separate experiment |
| `--repeats 2` | Load tests at the final load (default 3). Use one value throughout |
| `--stage main` | Run a whole group of searches without stopping |

Results are saved to Google Drive after every load test, and finished tests are skipped.
`python -m benchgap status` shows what is done.

**If `floor` says `UNREACHABLE` or `TIGHT`,** raise the target with `--ttft-ms` on every
command. Decide this before the searches, not after.

**Budget.** At 2.3 requests/s with `--repeats 2`, expect about 8 hours for all six searches
plus `explain`, and about 19 more for the extra runs. Load tests stop early once more than 1%
of all requests have missed the target, because p99 can no longer pass. Run the baseline
first: the other searches start from its answer. `estimate --rate` gives a better figure.

### 4. Get the report

Part 5 of the notebook creates and shows it. The files are in Google Drive under
`benchgap/results`: `report.md`, `summary.csv` and `charts/`.

## Reading the result

- **Error above 0:** the shortcut is too optimistic, so you would buy too few GPUs.
- **Error below 0:** too pessimistic, so you would buy too many.
- **Unexplained:** the gap is real, but the server's metrics do not show why.
- **Warnings** (`client_lag`, `client_cpu`): the load generator may have been the bottleneck.
  Do not trust those runs.

GPU cost uses the example price in the config. Put in your own.

## Other servers

[configs/external.yaml](configs/external.yaml) points at a server you started yourself, such
as SGLang:

```bash
.venv/bin/benchgap --config configs/external.yaml search --stage pilot
```

This still needs the `vllm` package for its client, so run it on Linux. The server must accept
token-id prompts on `/v1/completions`. This path has only been tested against the mock server,
not SGLang itself. Do not use a shared serverless endpoint: you would measure its rate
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
