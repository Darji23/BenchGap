# BenchGap

**How wrong is your LLM benchmark?**

Teams load-test an LLM server, then buy GPUs based on the answer. The test is usually simpler
than real traffic, so the answer can be wrong. BenchGap measures how wrong, for five common
shortcuts, in percent, GPUs and dollars, and uses the server's own metrics to say why.

## Why this matters

Simplified load tests are useful: they are quick, repeatable and good for comparing hardware.
The risk is using them to decide how many GPUs to buy.

- **They are used for sizing.** NVIDIA's NIM reference architecture
  [tests](https://docs.nvidia.com/reference-architectures/nim-llm-runai-vanilla-kubernetes/performance-and-scale-methodology)
  with a set number of concurrent users and requests of about 2,000 tokens in and 200 out, then
  uses the results to
  [size GPUs](https://docs.nvidia.com/enterprise-reference-architectures/nim-llm-runai-vanilla-kubernetes/latest/sizing-guidelines.html)
  for a first token close to 1,000 ms. That resembles shortcuts A and C below, combined.
- **They can give the wrong count.** In one production case at Alibaba,
  [ServeGen](https://arxiv.org/html/2505.09999v2) (NSDI '26) reports that a naive workload led
  to 12 server instances, 50% too few. A realistic one led to 25, within 4% of the real need.
- **Fixed-user tests are a known trap.**
  [Open Versus Closed](https://www.usenix.org/legacy/event/nsdi06/tech/full_papers/schroeder/schroeder_html/index.html)
  (NSDI '06) found that, at the same load, mean response times can differ by 10 times or more
  between fixed users and independent arrivals, and warned that capacity planning based on
  fixed users may underestimate the resources needed.
- **Researchers call it an anti-pattern.** A
  [2025 review](https://arxiv.org/abs/2507.09019) of LLM serving evaluations lists relying
  mainly on a single dataset or synthetic workloads among common mistakes.

These sources show that the practice exists and can go wrong, not how common it is. BenchGap
adds a breakdown: how much each simplification contributes on its own, and why.

## Result

One NVIDIA L4, vLLM 0.35.0, Qwen3-4B, 2,000 requests of real
[BurstGPT](https://github.com/HPMLL/BurstGPT) traffic (window w0). **Capacity** is the highest
request rate at which 99% of requests get their first token within 1 second, with no failed
requests and no growing queue. Every number below is in [results/summary.csv](results/summary.csv)
and [results/report.md](results/report.md); every individual run is in
[results/runs.csv](results/runs.csv).

### 1. Capacity: four of five shortcuts overstate it

| Test | What it simplifies | Capacity (req/s) | Error | GPUs for 100 req/s | Cost gap per month* |
|---|---|---|---|---|---|
| **Baseline** | Nothing: real lengths, real timing | **1.62** | - | **62** | - |
| A | Every request has the average length | 1.98 | +22% | 51 | $5,600 short |
| B | Requests arrive evenly, no bursts | 1.97 | +22% | 51 | $5,600 short |
| C | Fixed users who wait for each reply | 2.52 | +55% | 40 | $11,200 short |
| D | No shared prompt text | 1.41 | -13% | 72 | $5,100 wasted |
| E | All prompts cut from the same text | 4.08 | +152% | 25 | $18,900 short |

\* At an example price of $0.70 per GPU-hour.

![Error of each shortcut](results/charts/benchmark_error.png)

### 2. What happens if you trust them

The baseline traffic, run in full at the rate each shortcut called safe:

| Shortcut | Rate sent | Completed | First token p50 | First token p99 | Per token p50 | Whole answer, mean | p99 | Queue time, mean | Preemptions |
|---|---|---|---|---|---|---|---|---|---|
| A | 1.98 req/s | 1.93 | 354 ms | **30.6 s** | 76 ms | 27.3 s | 104 s | 5.4 s | 200 |
| B | 1.97 req/s | 1.92 | 357 ms | **29.1 s** | 76 ms | 26.9 s | 104 s | 5.1 s | 203 |
| C | 2.52 req/s | 2.26 | 725 ms | **82.8 s** | 109 ms | 48.7 s | 152 s | 23.0 s | 284 |
| *Baseline at its capacity* | *1.62 req/s* | *1.60* | *256 ms* | *888 ms* | *62 ms* | *17.3 s* | *71 s* | *11 ms* | *16* |

- **The damage is in the tail.** At A's rate the median user still waits only 354 ms for the
  first token, but 1 in 100 waits 30 seconds. An average-latency check would miss it.
- **Past the limit, the server stops keeping up.** At C's rate it completed 2.26 of the 2.52
  req/s sent, and the queue was still growing when the test ended.
- **Whole answers slow down too:** 27 to 49 seconds on average, against 17 at capacity.

![p99 first-token wait against load, baseline and each shortcut](results/charts/latency_vs_rate.png)

### 3. What users and the server see at each capacity

Mean over the passing repeats at each test's limit.

| Test | First token p50 / p95 / p99 | Per token p50 / p99 | Whole answer, mean / p99 | Completed req/s | Output tokens/s | Requests in progress | Queue time | Peak KV cache | Preemptions per run | Cache hit rate |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 256 / 608 / 888 ms | 62 / 133 ms | 17.3 / 71 s | 1.60 | 392 | 28 | 11 ms | 100% | 16 | 19% |
| A | 271 / 556 / 853 ms | 71 / 117 ms | 18.2 / 29 s | 1.96 | 483 | 36 | 2 ms | 91% | 0 | 19% |
| B | 215 / 442 / 554 ms | 68 / 128 ms | 17.6 / 64 s | 1.90 | 468 | 34 | 3 ms | 100% | 4 | 19% |
| C | 388 / 753 / 959 ms | 103 / 139 ms | 25.7 / 91 s | 2.50 | 601 | 64 | 88 ms | 100% | 4 | 19% |
| D | 267 / 610 / 852 ms | 61 / 132 ms | 16.7 / 70 s | 1.39 | 342 | 23 | 7 ms | 100% | 6 | 0% |
| E | 233 / 639 / 782 ms | 71 / 232 ms | 24.1 / 107 s | 3.81 | 936 | 92 | 0 ms | 80% | 0 | 95% |

"Requests in progress" is completed rate × mean answer time. "Per token" is the time between
output tokens after the first; it is recorded, not part of the target.

### 4. Why each shortcut is wrong

The report names a cause only when the server's own metrics moved the matching way.

- **The real limit is memory, hit in bursts.** At capacity the baseline averages 28 requests
  in progress, yet its KV cache (GPU memory for requests in progress) fills and vLLM preempts
  about 16 requests per run. Bursts and stretches of long requests push it over, not the
  average load.
- **A (average length)** never reaches that state: at its limit the cache peaked at 91% with no
  preemptions, so it measures a different, easier bottleneck. Real traffic at A's rate
  preempted 200 requests and queued for 5.4 s on average, against 2 ms in A.
- **B (no bursts)** fills the cache only at its very limit (3 or 4 preemptions). Real traffic at
  B's rate: 203 preemptions, 5.1 s mean queue, against 3 ms in B.
- **C (fixed users)** slows its own load when the server slows down, so the queue never runs
  away: 88 ms mean queue against 23 s for real traffic at the same rate. It held 64 requests in
  progress, 2.3 times the baseline's average, and paid for it in streaming speed: 103 against
  62 ms per token at the median.
- **D and E** change how much prompt text the cache reuses: 0% and 95% against 19%. D
  understates capacity. E is an extreme case: 92 requests in progress, no preemptions, but its
  slowest answers streamed at 232 ms per token against 133.

The preemption and queue figures are measurements. That they are the mechanism is the most
likely reading, not something isolated by a separate test.

![GPUs each test would tell you to buy](results/charts/gpus_needed.png)

### 5. How far to trust it

- **Checked:** every final load passed 2 or 3 full 2,000-request runs with no failed requests
  and no client warnings; the server logs show no errors; `benchgap report` on a copy of the raw
  runs reproduces `summary.csv` exactly. Three runs that only lost a connection were repeated,
  and the broken files are kept.
- **Noise:** capacity is resolved to about 5%, and p99 at the limit varied by up to 9% between
  repeats (baseline 855 to 934 ms). Treat gaps under about 10% as noise.
- **Scope:** one GPU, one model, one 2,000-request stretch of traffic. Prompt text is random,
  and the 50% prompt sharing is assumed, which matters most for D and E.
- **Target:** pass or fail looks only at the first token. Section 3 shows what that leaves out:
  C's capacity comes with slower streaming.

Full method and caveats: [docs/findings.md](docs/findings.md).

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

Related work: see [Why this matters](#why-this-matters) and [docs/findings.md](docs/findings.md).
