# BenchGap report: l4-qwen3-4b-vllm-ttft1000

Target: p99 time-to-first-token under 1000 ms. Error = shortcut capacity / baseline capacity - 1, within the same trace window. Positive means the test is too optimistic.

| Workload | Window | Capacity (req/s) | Error | GPUs for 100 req/s | GPUs short | Cause |
|---|---|---|---|---|---|---|
| A | w0 | 1.98 | +22% | 51 | +11 | mean queue time 2 ms vs 5377 ms in the baseline at 1.98 req/s |
| B | w0 | 1.97 | +22% | 51 | +11 | mean queue time 3 ms vs 5082 ms in the baseline at 1.97 req/s |
| C | w0 | 2.52 | +55% | 40 | +22 | mean queue time 88 ms vs 23002 ms in the baseline at 2.52 req/s |
| D | w0 | 1.41 | -13% | 72 | -10 | cache hit rate 0% vs 19% in the baseline |
| E | w0 | 4.08 | +152% | 25 | +37 | cache hit rate 95% vs 19% in the baseline |
| baseline | w0 | 1.62 | - | 62 | - |  |

**Beyond the first token**, at each capacity: time per output token (median and p99) and the average time for a whole answer. These are recorded, not part of the target.

| Workload | Window | Per token, median | Per token, p99 | Whole answer |
|---|---|---|---|---|
| A | w0 | 71 ms | 117 ms | 18.2 s |
| B | w0 | 68 ms | 128 ms | 17.6 s |
| C | w0 | 103 ms | 139 ms | 25.7 s |
| D | w0 | 61 ms | 132 ms | 16.7 s |
| E | w0 | 71 ms | 232 ms | 24.1 s |
| baseline | w0 | 62 ms | 133 ms | 17.3 s |

**Real traffic at the rate each shortcut called safe** (explain stage).

| Shortcut | Window | Rate | p99 first token | Mean queue time | Preemptions |
|---|---|---|---|---|---|
| A | w0 | 1.98 req/s | 30.6 s | 5.4 s | 200 |
| B | w0 | 1.97 req/s | 29.1 s | 5.1 s | 203 |
| C | w0 | 2.52 req/s | 82.8 s | 23.0 s | 284 |

![capacity.png](charts/capacity.png)
![benchmark_error.png](charts/benchmark_error.png)
![latency_vs_rate.png](charts/latency_vs_rate.png)
![gpus_needed.png](charts/gpus_needed.png)
