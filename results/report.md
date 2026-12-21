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

## What users see at each capacity

Mean over the passing repeats at the reported limit. Only p99 time to first token decides pass or fail; the rest is recorded.

| Workload | Window | First token p50 | p95 | p99 | Per token p50 | p99 | Longest gap between tokens, p99 | Whole answer, mean | p99 |
|---|---|---|---|---|---|---|---|---|---|
| A | w0 | 271 ms | 556 ms | 853 ms | 71 ms | 117 ms | 263 ms | 18.2 s | 29.0 s |
| B | w0 | 215 ms | 442 ms | 554 ms | 68 ms | 128 ms | 326 ms | 17.6 s | 63.5 s |
| C | w0 | 388 ms | 753 ms | 959 ms | 103 ms | 139 ms | 396 ms | 25.7 s | 90.6 s |
| D | w0 | 267 ms | 610 ms | 852 ms | 61 ms | 132 ms | 347 ms | 16.7 s | 69.9 s |
| E | w0 | 233 ms | 639 ms | 782 ms | 71 ms | 232 ms | 281 ms | 24.1 s | 107.3 s |
| baseline | w0 | 256 ms | 608 ms | 888 ms | 62 ms | 133 ms | 345 ms | 17.3 s | 71.3 s |

## Inside the server at each capacity

| Workload | Window | Completed req/s | Output tokens/s | Requests in progress, mean | Queue time, mean | Peak KV cache use | Preemptions per run | Prefix cache hit rate |
|---|---|---|---|---|---|---|---|---|
| A | w0 | 1.96 | 483 | 36 | 1.6 ms | 91% | 0.0 | 19% |
| B | w0 | 1.90 | 468 | 34 | 3.0 ms | 100% | 3.7 | 19% |
| C | w0 | 2.50 | 601 | 64 | 88.0 ms | 100% | 3.5 | 19% |
| D | w0 | 1.39 | 342 | 23 | 6.5 ms | 100% | 6.0 | 0% |
| E | w0 | 3.81 | 936 | 92 | 0.0 ms | 80% | 0.0 | 95% |
| baseline | w0 | 1.60 | 392 | 28 | 11.0 ms | 100% | 15.7 | 19% |

## Real traffic at the rate each shortcut called safe

The baseline workload, run in full at that rate (the explain stage).

| Shortcut | Window | Rate sent | Completed req/s | First token p50 | p99 | Per token p50 | Whole answer, mean | Queue time, mean | Peak KV cache use | Preemptions |
|---|---|---|---|---|---|---|---|---|---|---|
| A | w0 | 1.98 req/s | 1.93 | 0.4 s | 30.6 s | 76 ms | 27.3 s | 5.4 s | 100% | 200 |
| B | w0 | 1.97 req/s | 1.92 | 0.4 s | 29.1 s | 76 ms | 26.9 s | 5.1 s | 100% | 203 |
| C | w0 | 2.52 req/s | 2.26 | 0.7 s | 82.8 s | 109 ms | 48.7 s | 23.0 s | 100% | 284 |

## Every full-length run

Short runs only located the limit and are left out; runs that only lost a connection were repeated. Runs stopped early show no server figures, because they cover only part of the test. All runs, with every metric, are in `runs.csv`.

| Workload | Window | Run | Verdict | First token p50 | p99 | Per token p50 | Completed req/s | Queue time, mean | Preemptions |
|---|---|---|---|---|---|---|---|---|---|
| baseline | w0 | rps1.448-n2000-r0 | pass | 230 ms | 683 ms | 57 ms | 1.43 | 0.0 ms | 0 |
| baseline | w0 | rps1.619-n2000-r0 | pass | 254 ms | 855 ms | 62 ms | 1.60 | 8.5 ms | 14 |
| baseline | w0 | rps1.619-n2000-r1 | pass | 257 ms | 876 ms | 62 ms | 1.60 | 11.1 ms | 15 |
| baseline | w0 | rps1.619-n2000-r2 | pass | 257 ms | 934 ms | 62 ms | 1.60 | 13.5 ms | 18 |
| baseline | w0 | rps1.665-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| baseline | w0 | rps1.712-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| baseline | w0 | rps1.81-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| baseline | w0 | rps2.262-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| baseline | w0 | rps2.828-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| baseline | w0 | rps1.968-n2000-r0-full | fail: ttft_p99 (explain) | 357 ms | 29082 ms | 76 ms | 1.92 | 5082.5 ms | 203 |
| baseline | w0 | rps1.982-n2000-r0-full | fail: ttft_p99 (explain) | 354 ms | 30592 ms | 76 ms | 1.93 | 5377.1 ms | 200 |
| baseline | w0 | rps2.516-n2000-r0-full | fail: ttft_p99, queue_growing (explain) | 725 ms | 82755 ms | 109 ms | 2.26 | 23002.2 ms | 284 |
| A | w0 | rps1.295-n2000-r0 | pass | 210 ms | 453 ms | 52 ms | 1.29 | 0.0 ms | 0 |
| A | w0 | rps1.448-n2000-r0 | pass | 221 ms | 519 ms | 55 ms | 1.44 | 0.0 ms | 0 |
| A | w0 | rps1.531-n2000-r0 | pass | 224 ms | 549 ms | 57 ms | 1.52 | 0.0 ms | 0 |
| A | w0 | rps1.531-n2000-r1 | pass | 223 ms | 525 ms | 57 ms | 1.52 | 0.0 ms | 0 |
| A | w0 | rps1.619-n2000-r0-retry1 | pass | 232 ms | 591 ms | 60 ms | 1.61 | 0.0 ms | 0 |
| A | w0 | rps1.982-n2000-r0 | pass | 271 ms | 856 ms | 71 ms | 1.96 | 1.6 ms | 0 |
| A | w0 | rps1.982-n2000-r1 | pass | 270 ms | 850 ms | 71 ms | 1.96 | 1.6 ms | 0 |
| A | w0 | rps2.024-n2000-r0 | pass | 278 ms | 915 ms | 73 ms | 2.00 | 1.8 ms | 0 |
| A | w0 | rps2.081-n2000-r0 | pass | 291 ms | 970 ms | 77 ms | 2.06 | 2.0 ms | 0 |
| A | w0 | rps2.081-n2000-r1 | fail: ttft_p99 | 293 ms | 1006 ms | 77 ms | 2.06 | 3.0 ms | 0 |
| A | w0 | rps2.14-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| A | w0 | rps2.263-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| A | w0 | rps2.53-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| B | w0 | rps1.619-n2000-r0 | pass | 191 ms | 475 ms | 58 ms | 1.59 | 0.0 ms | 0 |
| B | w0 | rps1.81-n2000-r0 | pass | 204 ms | 503 ms | 63 ms | 1.77 | 0.0 ms | 0 |
| B | w0 | rps1.914-n2000-r0 | pass | 209 ms | 508 ms | 66 ms | 1.86 | 0.0 ms | 0 |
| B | w0 | rps1.968-n2000-r0 | pass | 216 ms | 558 ms | 68 ms | 1.90 | 3.3 ms | 3 |
| B | w0 | rps1.968-n2000-r1 | pass | 215 ms | 549 ms | 68 ms | 1.90 | 2.9 ms | 4 |
| B | w0 | rps1.968-n2000-r2 | pass | 215 ms | 554 ms | 68 ms | 1.90 | 2.7 ms | 4 |
| B | w0 | rps2.024-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| C | w0 | users28-n2000-r0 | pass | 242 ms | 604 ms | 62 ms | 1.81 | 8.1 ms | 0 |
| C | w0 | users35-n2000-r0 | pass | 268 ms | 680 ms | 69 ms | 2.03 | 17.9 ms | 0 |
| C | w0 | users44-n2000-r0 | pass | 298 ms | 732 ms | 78 ms | 2.26 | 34.0 ms | 0 |
| C | w0 | users55-n2000-r0 | pass | 333 ms | 839 ms | 90 ms | 2.43 | 57.0 ms | 0 |
| C | w0 | users62-n2000-r0 | pass | 375 ms | 860 ms | 99 ms | 2.49 | 78.0 ms | 0 |
| C | w0 | users65-n2000-r0 | pass | 391 ms | 944 ms | 104 ms | 2.49 | 86.4 ms | 3 |
| C | w0 | users65-n2000-r1 | pass | 386 ms | 974 ms | 103 ms | 2.52 | 89.6 ms | 4 |
| C | w0 | users67-n2000-r0 | fail: ttft_p99 | 406 ms | 1078 ms | 107 ms | 2.48 | 103.2 ms | 12 |
| C | w0 | users69-n2000-r0 | fail: ttft_p99 | 411 ms | 1764 ms | 109 ms | 2.51 | 124.9 ms | 13 |
| D | w0 | rps1.295-n2000-r0 | pass | 246 ms | 742 ms | 57 ms | 1.28 | 0.1 ms | 0 |
| D | w0 | rps1.369-n2000-r0 | pass | 260 ms | 781 ms | 60 ms | 1.35 | 0.6 ms | 2 |
| D | w0 | rps1.408-n2000-r0 | pass | 268 ms | 858 ms | 61 ms | 1.39 | 5.8 ms | 5 |
| D | w0 | rps1.408-n2000-r1 | pass | 267 ms | 846 ms | 61 ms | 1.39 | 7.3 ms | 7 |
| D | w0 | rps1.448-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| D | w0 | rps1.619-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| E | w0 | rps3.751-n2000-r0 | pass | 205 ms | 565 ms | 63 ms | 3.55 | 0.0 ms | 0 |
| E | w0 | rps3.857-n2000-r0 | pass | 211 ms | 650 ms | 66 ms | 3.64 | 0.0 ms | 0 |
| E | w0 | rps3.857-n2000-r1 | pass | 211 ms | 649 ms | 65 ms | 3.64 | 0.0 ms | 0 |
| E | w0 | rps3.966-n2000-r0-retry1 | pass | 223 ms | 723 ms | 68 ms | 3.73 | 0.0 ms | 0 |
| E | w0 | rps4.078-n2000-r0 | pass | 233 ms | 786 ms | 70 ms | 3.81 | 0.0 ms | 0 |
| E | w0 | rps4.078-n2000-r1 | pass | 233 ms | 779 ms | 71 ms | 3.81 | 0.0 ms | 0 |
| E | w0 | rps4.194-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| E | w0 | rps4.689-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| E | w0 | rps5.861-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| E | w0 | rps7.326-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |
| E | w0 | rps9.158-n2000-r0 | stopped early: p99 could no longer pass | - | - | - | - | - | - |

![capacity.png](charts/capacity.png)
![benchmark_error.png](charts/benchmark_error.png)
![latency_vs_rate.png](charts/latency_vs_rate.png)
![gpus_needed.png](charts/gpus_needed.png)
