# BenchGap

**How wrong is your LLM benchmark?**

Teams load-test an LLM server, then buy GPUs based on the answer. The test is usually simpler
than real traffic, so the answer can be wrong. BenchGap measures how wrong, for five common
shortcuts, in percent, GPUs and dollars, and uses the server's own metrics to say why.

## Result

One NVIDIA L4, vLLM 0.35.0, Qwen3-4B, 2,000 requests of real
[BurstGPT](https://github.com/HPMLL/BurstGPT) traffic (window w0). **Capacity** is the highest
request rate at which 99% of requests get their first token within 1 second.

**Four of the five shortcuts said this GPU can handle more than it can.** With real traffic, it
handles 1.62 requests/s. A test with a fixed number of users said 2.52.

| Test | What it simplifies | Capacity (req/s) | Error | GPUs for 100 req/s |
|---|---|---|---|---|
| **Baseline** | Nothing: real lengths, real timing | **1.62** | - | **62** |
| A | Every request has the average length | 1.98 | +22% | 51 (11 too few) |
| B | Requests arrive evenly, no bursts | 1.97 | +22% | 51 (11 too few) |
| C | Fixed users who wait for each reply | 2.52 | +55% | 40 (22 too few) |
| D | No shared prompt text | 1.41 | -13% | 72 (10 too many) |
| E | All prompts cut from the same text | 4.08 | +152% | 25 (37 too few) |

![Error of each shortcut](results/charts/benchmark_error.png)

**What happens if you trust them.** Real traffic, sent at the rate each shortcut called safe:

| Shortcut | Rate it called safe | p99 wait for the first token | Mean queue time | Preemptions |
|---|---|---|---|---|
| A | 1.98 req/s | 30.6 s | 5.4 s | 200 |
| B | 1.97 req/s | 29.1 s | 5.1 s | 203 |
| C | 2.52 req/s | 82.8 s, and still growing | 23.0 s | 284 |

At its own capacity, the baseline had 14 to 18 preemptions per run. A 22% error is not a
slightly slower service: past the real limit, requests pile up and waits jump from under 1
second to about 30.

**Why**, from the server's metrics:
- **A, B and C** hide the moments when many requests, or long ones, arrive together. In those
  moments the GPU's memory for requests in progress (KV cache) fills up, vLLM pushes requests
  out (preemptions), and the queue grows. A and B kept queue times of 2 to 3 ms where real
  traffic at the same rate queued for over 5 seconds.
- **C** also lets the load slow down when the server does, so the queue never builds. At its
  capacity a typical answer streamed 65% slower than in the baseline: 103 against 62 ms per
  token, 25.7 against 17.3 s per answer.
- **D and E** change how much prompt text the cache can reuse: 0% and 95% against 19%. E is an
  extreme case, and its slowest 1% of answers streamed at 232 ms per token against 133.

Example cost at $0.70 per GPU-hour: C's 22 missing GPUs are about $11,200 a month, E's 37 about
$18,900. Every number here is in [results/report.md](results/report.md) and
[results/summary.csv](results/summary.csv); details in [docs/findings.md](docs/findings.md).

**How far to trust it.** One GPU, one model and one 2,000-request stretch of traffic. Prompt
text is random and the 50% prompt sharing is assumed, which matters most for D and E. The
search stops within 5%, and the final load ran 2 or 3 times, so treat gaps under about 10% as
noise. Pass or fail looks only at the first token.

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

**Budget.** The result above took about 16 GPU hours on a Colab L4, at about 15 to 20 minutes
per full load test. Load tests stop early once more than 1% of all requests have missed the
target, because p99 can no longer pass. Run the baseline first: the other searches start from
its answer. `estimate --rate` predicts the time for another setup.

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

One small GPU, one model, one stretch of traffic, random prompt text, assumed prefix sharing,
and hours of traffic squeezed into minutes. Treat the percentage gaps as the result, not the
requests per second. More in [docs/findings.md](docs/findings.md).

Related work: [ServeGen](https://arxiv.org/abs/2505.09999) showed that realistic workloads
matter for provisioning. BenchGap separates the error by cause.
