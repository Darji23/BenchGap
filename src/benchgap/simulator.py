"""A toy server used to test the pipeline without a GPU. NOT a model of real vLLM.

FIFO queue, a fixed number of slots, one prefill at a time, constant decode speed
and an unlimited prefix cache.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np

from .workloads import Workload


@dataclass(frozen=True)
class ToyServer:
    slots: int = 48
    prefill_tps: float = 6000.0
    overhead_s: float = 0.01
    itl_s: float = 0.03
    block: int = 16


def simulate(w: Workload, server: ToyServer, *, rate: float | None = None,
             users: int | None = None, num: int | None = None, noise: float = 0.0,
             seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (raw result as in metrics.slim, server metrics)."""
    n = min(num or len(w.timestamps), len(w.timestamps))
    rng = np.random.default_rng(seed)
    slots = [0.0] * server.slots
    ready = [0.0] * (users or 0)
    prefill_free, queue_s, hits, seen = 0.0, 0.0, 0, set()
    start, ttft, latency = np.zeros(n), np.zeros(n), np.zeros(n)

    for k in range(n):
        arrive = heapq.heappop(ready) if users else w.timestamps[k] / rate
        admit = max(arrive, heapq.heappop(slots), prefill_free)
        length, cached, matching = int(w.input_lengths[k]), 0, True
        for pos, h in enumerate(w.hash_ids[k][: length // server.block]):
            if matching and (pos, h) in seen and cached + server.block < length:
                cached += server.block
            else:
                matching = False
            seen.add((pos, h))
        work = server.overhead_s + (length - cached) / server.prefill_tps
        first = admit + work * (1 + noise * rng.standard_normal())
        end = first + (int(w.output_lengths[k]) - 1) * server.itl_s
        prefill_free = first
        heapq.heappush(slots, end)
        if users:
            heapq.heappush(ready, end)
        start[k], ttft[k], latency[k] = arrive, first - arrive, end - arrive
        queue_s += admit - arrive
        hits += cached

    raw = {
        "duration": float((start + latency).max()), "completed": n, "failed": 0,
        "ok": [True] * n, "start_times": start.tolist(), "ttfts": ttft.tolist(),
        "latencies": latency.tolist(), "input_lens": w.input_lengths[:n].tolist(),
        "output_lens": w.output_lengths[:n].tolist(), "client_queue_times": [0.0] * n,
        "itl_ms": {"p99": server.itl_s * 1000}, "error_samples": [],
    }
    return raw, {"prefix_cache_hit_rate": hits / float(w.input_lengths[:n].sum()),
                 "queue_time_mean_ms": queue_s / n * 1000}
