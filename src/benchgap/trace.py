"""Load BurstGPT and choose trace windows by a rule fixed before any GPU run."""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

BURST_BINS = 100


@dataclass(frozen=True)
class Window:
    """Consecutive requests; timestamps start at 0 and average 1 request/second."""

    name: str
    start_index: int
    timestamps: np.ndarray
    input_lengths: np.ndarray
    output_lengths: np.ndarray
    span_hours: float
    burstiness: float
    peak_ratio: float


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_trace(tcfg: dict[str, Any]) -> Path:
    """Download the trace if needed and always verify its checksum."""
    path = Path(tcfg["path"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"Downloading {tcfg['url']}")
        urllib.request.urlretrieve(tcfg["url"], tmp)
        tmp.replace(path)
    if tcfg.get("sha256") and sha256_file(path) != tcfg["sha256"]:
        raise ValueError(f"{path} does not match trace.sha256; delete it and fetch again")
    return path


def load_trace(tcfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (timestamp, input, output) arrays after filtering."""
    rows = []
    with open(tcfg["path"], newline="") as f:
        for r in csv.DictReader(f):
            if r["Log Type"] != tcfg["log_type"]:
                continue
            i, o = int(r["Request tokens"]), int(r["Response tokens"])
            # Failed requests have zero response tokens.
            if i <= 0 or o <= 0 or i + o > tcfg["max_total_tokens"]:
                continue
            rows.append((float(r["Timestamp"]), i, o))
    if not rows:
        raise ValueError("No usable requests left after filtering")
    rows.sort(key=lambda x: x[0])
    ts, i, o = zip(*rows)
    return np.array(ts), np.array(i, dtype=int), np.array(o, dtype=int)


def burst_stats(ts: np.ndarray) -> tuple[float, float]:
    """(coefficient of variation, peak/mean) of request counts in 100 equal time bins.

    Both are unchanged by rescaling time. A Poisson process with n requests
    has a CV of about sqrt(100 / n), i.e. 0.22 for 2,000 requests.
    """
    counts, _ = np.histogram(ts, bins=BURST_BINS, range=(ts[0], ts[-1]))
    return float(counts.std() / counts.mean()), float(counts.max() / counts.mean())


def normalise(ts: np.ndarray) -> np.ndarray:
    """Start at 0 and scale to a mean gap of exactly one second."""
    return (ts - ts[0]) * (len(ts) - 1) / (ts[-1] - ts[0])


def select_windows(ts, inp, out, tcfg: dict[str, Any]) -> list[Window]:
    """w0..wN are the non-overlapping windows closest to median burstiness.

    'bursty' is the non-overlapping window closest to the 90th percentile.
    """
    n = tcfg["num_requests"]
    cands = []
    for k in range(0, len(ts) - n + 1, tcfg["candidate_step"]):
        span = ts[k + n - 1] - ts[k]
        if 0 < span < tcfg["max_span_hours"] * 3600:
            cands.append((k, *burst_stats(ts[k:k + n])))
    if not cands:
        raise ValueError("No window satisfies num_requests and max_span_hours")

    chosen: list[tuple[str, tuple]] = []

    def pick(name: str, target: float) -> None:
        free = [c for c in cands if all(abs(c[0] - d[0]) >= n for _, d in chosen)]
        if not free:
            raise ValueError(f"No non-overlapping window left for {name}")
        chosen.append((name, min(free, key=lambda c: (abs(c[1] - target), c[0]))))

    cvs = [c[1] for c in cands]
    for j in range(tcfg["num_windows"]):
        pick(f"w{j}", float(np.median(cvs)))
    pick("bursty", float(np.percentile(cvs, 90)))

    return [
        Window(name, k, normalise(ts[k:k + n]), inp[k:k + n], out[k:k + n],
               float((ts[k + n - 1] - ts[k]) / 3600), cv, peak)
        for name, (k, cv, peak) in chosen
    ]
