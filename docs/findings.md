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

| Shortcut | Rate | p99 first token | Mean queue time | Preemptions |
|---|---|---|---|---|
| A | 1.982 req/s | 30.6 s | 5.4 s | 200 |
| B | 1.968 req/s | 29.1 s | 5.1 s | 203 |
| C | 2.516 req/s | 82.8 s, queue still growing | 23.0 s | 284 |

**Beyond the first token** (recorded, not part of the target), mean of the passing repeats:

| Test | Per token, median | Per token, p99 | Whole answer, mean | Output tokens/s |
|---|---|---|---|---|
| Baseline | 62 ms | 133 ms | 17.3 s | 392 |
| A | 71 ms | 117 ms | 18.2 s | 483 |
| B | 68 ms | 128 ms | 17.6 s | 468 |
| C | 103 ms | 139 ms | 25.7 s | 601 |
| D | 61 ms | 132 ms | 16.7 s | 342 |
| E | 71 ms | 232 ms | 24.1 s | 936 |

## Method

- Trace: BurstGPT v2.0 part 1, conversation logs, failed requests and those over 4,096 total
  tokens removed. 2,000 consecutive requests per window, spanning under 10 hours.
- Window rule, fixed in advance: the three non-overlapping windows closest to the median
  burstiness, plus one near the 90th percentile.
- Capacity: the highest request rate with p99 time-to-first-token under the target, no failed
  requests and no queue still growing at the end.
- Target: 1,000 ms, not the planned 500 ms. With one user and no queue, the L4 already had a
  p99 of 391 ms (150 requests, 2026-12-19), so 500 ms left little room for queueing. The
  target was changed before any capacity search was run.
- Error: shortcut capacity / baseline capacity - 1, within the same window.
- Lost connections: in three runs (A at 1.574 and 1.619 requests/s, E at 3.966), 1 of 2,000
  requests failed with a dropped connection while p99 was within the target. vLLM closes idle
  connections after 5 s, but its load tester reuses them for up to 60 s. Such runs say nothing
  about capacity, so they are repeated and the broken files are kept. Later runs also raise
  the server's limit to 300 s. The pass rule did not change.

## Why each gap exists

The report names a cause only when the server's metrics moved the matching way.

- **A and B: queueing.** At the rate each called safe, real traffic queued for 5.4 s and 5.1 s
  on average, against 2 ms (A) and 3 ms (B) in the shortcuts themselves. With real traffic the
  KV cache was full and vLLM preempted about 200 requests per run; A had none and B 3 or 4.
  Real traffic brings stretches of long requests (A hides them) and bursts of arrivals (B hides
  them), and those stretches, not the average, fill the cache.
- **C: queueing, and the load slows down with the server.** Mean queue time 88 ms against 23 s
  for real traffic at the same rate, where the server completed only 2.26 of the 2.52 req/s
  sent. C kept 65 requests in progress, about the cache's limit; the baseline averages about
  28 (1.6 req/s × 17.3 s) but goes far above that in bursts. C's capacity came with slower
  streaming: 103 against 62 ms per token at the median. Its p99 per token, 139 ms, was close
  to the baseline's 133 ms.
- **D and E: prefix cache.** Cache hit rate 0% (D) and 95% (E) against 19% in the baseline.
  E's capacity also came with a slow tail: 232 against 133 ms per token at p99.

The preemption counts and the 28-request average are measurements; that they are the
mechanism is the most likely reading, not something isolated by a separate test.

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
