"""Turn per-request results into latency metrics and a pass/fail verdict."""

from __future__ import annotations

from typing import Any

import numpy as np

LAG_LIMIT_MS = 100.0


def slim(result: dict[str, Any]) -> dict[str, Any]:
    """Keep what the analysis needs from a `vllm bench serve` result file.

    Generated text and per-token gaps are dropped; the gaps are summarised first.
    """
    itls = [x for per_request in result.get("itls", []) for x in per_request]
    n = len(result["ttfts"])
    errors = result.get("errors") or [""] * n
    # vLLM leaves ttft at 0 when a request never produced a token.
    ok = [not e and t > 0 for e, t in zip(errors, result["ttfts"])]
    return {
        "duration": result["duration"],
        "completed": result["completed"],
        "failed": max(result.get("failed", 0), n - sum(ok)),
        "ok": ok,
        "start_times": result["start_times"],
        "ttfts": result["ttfts"],
        "latencies": result["latencies"],
        "input_lens": result["input_lens"],
        "output_lens": result["output_lens"],
        "client_queue_times": result.get("queue_times", [0.0] * n),
        "itl_ms": {f"p{p}": float(np.percentile(itls, p)) * 1000 for p in (50, 95, 99)}
        if itls else {},
        "error_samples": sorted({e[-300:] for e in errors if e})[:5],
    }


def _pct(x: np.ndarray, p: float) -> float:
    return float(np.percentile(x, p)) * 1000


CONNECTION_ERRORS = ("ServerDisconnectedError", "ClientOSError", "ConnectionResetError",
                     "ClientConnectorError")


def connection_dropped(raw: dict[str, Any], reasons: list[str]) -> bool:
    """True if lost connections are the ONLY thing wrong with a run.

    That says nothing about how much load the server can take. A run that also missed
    the latency target failed on its own, whatever happened to the lost requests.
    """
    samples = raw.get("error_samples") or []
    return reasons == ["failed_requests"] and bool(samples) and all(
        any(name in e for name in CONNECTION_ERRORS) for e in samples)


def summarise(raw: dict[str, Any], *, target_ms: float, load: float,
              users: int | None = None, scheduled: np.ndarray | None = None) -> dict[str, Any]:
    """Metrics for one run. `users` set means closed loop, `scheduled` means open loop."""
    if raw.get("timeout") or raw.get("stopped_early"):
        why = "timeout" if raw.get("timeout") else "ttft_p99"
        return {"passed": False, "reasons": [why], "load": load, "achieved_rate": 0.0,
                "warnings": []}

    start = np.asarray(raw["start_times"], float)
    ttft = np.asarray(raw["ttfts"], float)
    lat = np.asarray(raw["latencies"], float)
    out = np.asarray(raw["output_lens"], float)
    ok = np.asarray(raw["ok"], bool)
    order = np.argsort(start, kind="stable")
    reasons, warnings, lag = [], [], 0.0

    if users is not None:
        # All users start together, which never happens again. Skip two full rounds.
        skip = 2 * users
        if skip >= 0.9 * len(order):
            raise ValueError(f"{len(order)} requests are too few for {users} users")
        order = order[skip:]
        # With constant concurrency a new request starts exactly when one finishes.
        # Stopping at the last start excludes the final drain.
        span = start[order[-1]] - start[order[0]]
        achieved = (len(order) - 1) / span
    else:
        achieved = raw["completed"] / raw["duration"]
        if scheduled is not None:
            late = start - np.asarray(scheduled, float)
            lag = _pct(late - late.min(), 99)
            if lag > LAG_LIMIT_MS:
                warnings.append("client_lag")

    good = order[ok[order]]
    if raw["failed"]:
        reasons.append("failed_requests")
    if len(good) == 0:
        return {"passed": False, "reasons": ["failed_requests"], "load": load,
                "achieved_rate": 0.0, "warnings": warnings}

    p99 = _pct(ttft[good], 99)
    if p99 > target_ms:
        reasons.append("ttft_p99")
    # p99 allows 1% of requests to be slow. If those are the LAST ones, the queue
    # was still growing and a longer run would have failed.
    tail = good[-max(10, len(good) // 100):]
    if np.median(ttft[tail]) * 1000 > target_ms:
        reasons.append("queue_growing")

    multi = good[out[good] > 1]
    tpot = (lat[multi] - ttft[multi]) / (out[multi] - 1) if len(multi) else np.array([0.0])
    return {
        "passed": not reasons,
        "reasons": reasons,
        "warnings": warnings,
        "load": load,
        "achieved_rate": float(achieved),
        "requests_measured": int(len(good)),
        "ttft_p50_ms": _pct(ttft[good], 50),
        "ttft_p95_ms": _pct(ttft[good], 95),
        "ttft_p99_ms": p99,
        "tpot_p50_ms": _pct(tpot, 50),
        "tpot_p99_ms": _pct(tpot, 99),
        "itl_p99_ms": raw.get("itl_ms", {}).get("p99"),
        "latency_mean_s": float(lat[good].mean()),
        "latency_p50_s": float(np.percentile(lat[good], 50)),
        "latency_p99_s": float(np.percentile(lat[good], 99)),
        "output_tokens_per_s": float(out.sum() / raw["duration"]),
        "failed": raw["failed"],
        "client_lag_p99_ms": lag,
    }
