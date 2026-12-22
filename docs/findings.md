# Findings

**Status:** all six searches and the explain stage have run on window w0 (2026-12-19 to
2026-12-21). The other windows and the sensitivity runs have not. Every number below comes
from [results/summary.csv](../results/summary.csv) (`synthetic=False`), built from the raw
runs in `results/raw/l4-qwen3-4b-vllm-ttft1000/`.

## Result

NVIDIA L4, vLLM 0.35.0, Qwen3-4B, window w0, target p99 time-to-first-token under 1,000 ms.

| Test | Capacity (req/s) | Highest failing load | p99 at capacity, per repeat | Error | GPUs for 100 req/s |
|---|---|---|---|---|---|
| Baseline | 1.619 | 1.665 | 855, 876, 934 ms | - | 62 |
| A: average length | 1.982 | 2.081 | 856, 850 ms | +22.4% | 51 |
| B: even arrivals | 1.968 | 2.024 | 558, 549, 554 ms | +21.6% | 51 |
| C: fixed users | 2.516 (65 users) | 67 users | 944, 974 ms | +55.4% | 40 |
| D: no shared prompts | 1.408 | 1.448 | 858, 846 ms | -13.0% | 72 |
| E: one repeated text | 4.078 | 4.194 | 786, 779 ms | +151.9% | 25 |

Four shortcuts overstate capacity and one understates it. At an example price of $0.70 per
GPU-hour, trusting A or B leaves a 100 req/s service 11 GPUs short (about $5,600 a month), C 22
short (about $11,200) and E 37 short (about $18,900). D buys 10 too many (about $5,100).

**Real traffic at the rate each shortcut called safe** (explain stage, one full run each):

| Shortcut | Rate sent | Completed | First token p50 / p99 | Per token p50 | Whole answer, mean / p99 | Queue time, mean | Peak KV cache | Preemptions |
|---|---|---|---|---|---|---|---|---|
| A | 1.982 req/s | 1.93 | 354 ms / 30.6 s | 76 ms | 27.3 / 103.7 s | 5.4 s | 100% | 200 |
| B | 1.968 req/s | 1.92 | 357 ms / 29.1 s | 76 ms | 26.9 / 103.8 s | 5.1 s | 100% | 203 |
| C | 2.516 req/s | 2.26 | 725 ms / 82.8 s, queue still growing | 109 ms | 48.7 / 151.6 s | 23.0 s | 100% | 284 |

The median first-token wait stayed under 1 second in all three; the failure is in the tail.

**At each capacity** (mean over the passing repeats; from `summary.csv`):

| Test | First token p50 / p95 / p99 | Per token p50 / p99 | Longest gap between tokens, p99 | Whole answer, mean / p99 | Completed req/s | Output tokens/s | Requests in progress | Queue time | Peak KV cache | Preemptions per run | Cache hit rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 256 / 608 / 888 ms | 62 / 133 ms | 345 ms | 17.3 / 71.3 s | 1.60 | 392 | 28 | 11.0 ms | 100% | 15.7 | 19% |
| A | 271 / 556 / 853 ms | 71 / 117 ms | 263 ms | 18.2 / 29.0 s | 1.96 | 483 | 36 | 1.6 ms | 91% | 0 | 19% |
| B | 215 / 442 / 554 ms | 68 / 128 ms | 326 ms | 17.6 / 63.5 s | 1.90 | 468 | 34 | 3.0 ms | 100% | 3.7 | 19% |
| C | 388 / 753 / 959 ms | 103 / 139 ms | 396 ms | 25.7 / 90.6 s | 2.50 | 601 | 64 | 88.0 ms | 100% | 3.5 | 19% |
| D | 267 / 610 / 852 ms | 61 / 132 ms | 347 ms | 16.7 / 69.9 s | 1.39 | 342 | 23 | 6.5 ms | 100% | 6.0 | 0% |
| E | 233 / 639 / 782 ms | 71 / 232 ms | 281 ms | 24.1 / 107.3 s | 3.81 | 936 | 92 | 0.0 ms | 80% | 0 | 95% |

Requests in progress = completed rate × mean answer time (Little's law). Every run, including
those that stopped early, is listed in [results/runs.csv](../results/runs.csv) and in the last
table of [results/report.md](../results/report.md).

## Why each gap exists

The report names a cause only when the server's metrics moved the matching way.

- **The baseline's limit is memory, reached in bursts.** It averages 28 requests in progress at
  capacity, but its KV cache peaks at 100% and vLLM preempts about 16 requests per run. The
  first failing loads (1.665 and 1.712 req/s) stopped early, so no full run shows the step in
  between.
- **A: a different bottleneck.** At A's limit the cache peaked at 91% with no preemptions, and
  A's failing run at 2.081 req/s (1,006 ms) also had none. With every request the same length,
  the server never hits the memory-full state that real traffic reaches at a lower rate. Real
  traffic at A's rate: 200 preemptions and 5.4 s mean queue, against 1.6 ms in A.
- **B: bursts.** B fills the cache only at its limit (3 or 4 preemptions per run). Real traffic
  at B's rate: 203 preemptions and 5.1 s mean queue, against 3.0 ms in B.
- **C: the load slows down with the server.** Mean queue 88 ms, against 23 s for real traffic
  at the same rate, where the server completed only 2.26 of the 2.52 req/s sent. C held 64
  requests in progress, 2.3 times the baseline's average, and its capacity came with slower
  streaming: 103 against 62 ms per token at the median, 25.7 against 17.3 s per answer. Its p99
  per token, 139 ms, was close to the baseline's 133 ms.
- **D and E: prefix cache.** Cache hit rate 0% (D) and 95% (E) against 19%. E held 92 requests
  in progress with no preemptions, because most of each prompt was already in the cache; its
  slowest answers streamed at 232 against 133 ms per token at p99.

The preemption and queue figures are measurements. That they are the mechanism is the most
likely reading, not something isolated by a separate test.

## How the numbers were checked

- Every final load passed 2 or 3 full 2,000-request runs with no failed requests, no client
  warnings and no errors in the server log.
- `benchgap report` on a copy of the raw runs reproduced `summary.csv` and `report.md` exactly.
- Short 500-request runs were only used to locate the limit. They misled twice (the baseline
  passed 2 req/s; E passed 6.5 req/s), which is why no number relies on them.

## Limits

- One traffic window. The `windows` stage repeats everything on w1 and w2; until then the
  percentages rest on one stretch of 2,000 requests.
- Capacity is resolved to about 5%, and repeats at the limit varied by up to 9% (baseline
  855 to 934 ms). Treat gaps under about 10% as noise.
- A's true limit lies between 1.982 and 2.081 req/s: 2.081 passed once (970 ms) and failed
  its repeat (1,006 ms), and 2.024 passed once (915 ms). The rule steps down 5% after a failed
  repeat, so +22% may understate A by a few points.
- C is compared on the rate it completed (2.516); the others on the rate sent. The baseline
  completed 1.596 of its 1.619, so on equal terms C's error would be about +58%.
- With two repeats, C's capacity is the higher of the two completed rates (2.486 and 2.516).
- One small GPU and one model. The percentages may differ on larger ones.
- Prompt text is random tokens generated by vLLM, not real conversations.
- Prefix sharing is assumed, not measured.
- Hours of traffic are squeezed into minutes. The shape of bursts is kept, not their duration.
- The load generator shares the machine with the server.
- Only time-to-first-token decides pass or fail. Decode speed is recorded but not a target.

## Related work

- [ServeGen](https://arxiv.org/abs/2505.09999) (NSDI '26): characterises production workloads
  at Alibaba Cloud and generates realistic ones. It reports avoiding 50% under-provisioning
  compared with naive generation. BenchGap instead separates the error by cause.
- [BurstGPT](https://arxiv.org/abs/2401.17644) (KDD '25): the trace used here.
- [Open Versus Closed](https://www.usenix.org/legacy/event/nsdi06/tech/full_papers/schroeder/schroeder_html/index.html)
  (NSDI '06): why fixed-user and independent-arrival tests disagree. Shortcut C is an LLM
  example of it.
- [On Evaluating Performance of LLM Inference Serving Systems](https://arxiv.org/abs/2507.09019)
  (2025): common mistakes in LLM serving evaluations.
