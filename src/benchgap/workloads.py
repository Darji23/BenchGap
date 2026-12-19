"""Turn one trace window into workloads that each change exactly one thing.

Files use the format of `vllm bench serve --dataset-name timed_trace`:
one JSON object per line with timestamp, input_length, output_length, hash_ids.
vLLM turns each hash id into 16 fixed tokens, so equal leading ids mean an
equal prompt prefix.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .trace import Window, sha256_file

# C replays the baseline file; only the way requests are sent differs.
WORKLOADS = ("baseline", "A", "B", "C", "D", "E")
CLOSED_LOOP = {"C"}
DESCRIPTIONS = {
    "baseline": "Real lengths and timing, some shared prefixes",
    "A": "Every request has the average length",
    "B": "Evenly spaced arrivals",
    "C": "Fixed users who wait for each reply",
    "D": "No shared prefixes",
    "E": "All prompts cut from the same text",
    "baseline-low": "Baseline with less prefix sharing",
    "baseline-high": "Baseline with more prefix sharing",
}
_UNIQUE_BASE = 10_000  # ids below this are shared system prompts


@dataclass
class Workload:
    timestamps: np.ndarray
    input_lengths: np.ndarray
    output_lengths: np.ndarray
    hash_ids: list[list[int]]

    def rows(self):
        for t, i, o, h in zip(self.timestamps, self.input_lengths, self.output_lengths,
                              self.hash_ids):
            yield {"timestamp": round(float(t), 6), "input_length": int(i),
                   "output_length": int(o), "hash_ids": h}


def needed(window: str) -> tuple[str, ...]:
    """Workload files that some stage uses for this window."""
    if window == "bursty":
        return ("baseline", "B")
    files = tuple(w for w in WORKLOADS if w not in CLOSED_LOOP)
    return files + (("baseline-low", "baseline-high") if window == "w0" else ())


def _blocks(length: int, block: int) -> int:
    return -(-int(length) // block)


def assign_groups(inp: np.ndarray, share: float, pcfg: dict[str, Any],
                  rng: np.random.Generator) -> np.ndarray:
    """System prompt number per request, or -1. Only longer prompts can carry one."""
    eligible = np.flatnonzero(inp > pcfg["prefix_tokens"])
    want = round(share * len(inp))
    if want > len(eligible):
        raise ValueError(
            f"share={share} needs {want} requests longer than the shared prefix, "
            f"but only {len(eligible)} exist; lower prefix.share or prefix_tokens")
    # One permutation per window: higher sharing is a superset of lower sharing.
    order = rng.permutation(eligible)
    weights = 1 / np.arange(1, pcfg["num_groups"] + 1) ** pcfg["zipf_s"]
    group_for_all = rng.choice(pcfg["num_groups"], size=len(inp), p=weights / weights.sum())
    groups = np.full(len(inp), -1)
    groups[order[:want]] = group_for_all[order[:want]]
    return groups


def make_hash_ids(inp: np.ndarray, groups: np.ndarray, pcfg: dict[str, Any]) -> list[list[int]]:
    block, pre = pcfg["block_tokens"], pcfg["prefix_tokens"] // pcfg["block_tokens"]
    nxt, result = _UNIQUE_BASE, []
    for length, g in zip(inp, groups):
        need = _blocks(length, block)
        shared = [int(g) * pre + j for j in range(pre)] if g >= 0 else []
        fresh = need - len(shared)
        result.append(shared + list(range(nxt, nxt + fresh)))
        nxt += fresh
    return result


def build(window: Window, pcfg: dict[str, Any], seed: int) -> dict[str, Workload]:
    """All request files for one window (C is absent because it reuses the baseline)."""
    ts, inp, out = window.timestamps, window.input_lengths, window.output_lengths
    n = len(ts)
    block = pcfg["block_tokens"]

    def groups(share: float) -> np.ndarray:
        rng = np.random.default_rng([seed, zlib.crc32(window.name.encode())])
        return assign_groups(inp, share, pcfg, rng)

    mid, nobody = groups(pcfg["share"]), np.full(n, -1)
    base_ids = make_hash_ids(inp, mid, pcfg)
    mean_in = np.full(n, round(float(inp.mean())))
    mean_out = np.full(n, round(float(out.mean())))
    if mean_in[0] <= pcfg["prefix_tokens"]:
        raise ValueError("Average input is not longer than the shared prefix")

    return {
        "baseline": Workload(ts, inp, out, base_ids),
        # Same requests keep the same system prompt, so sharing is unchanged.
        "A": Workload(ts, mean_in, mean_out, make_hash_ids(mean_in, mid, pcfg)),
        "B": Workload(np.arange(n, dtype=float), inp, out, base_ids),
        "D": Workload(ts, inp, out, make_hash_ids(inp, nobody, pcfg)),
        "E": Workload(ts, inp, out, [list(range(_blocks(x, block))) for x in inp]),
        "baseline-low": Workload(ts, inp, out,
                                 make_hash_ids(inp, groups(pcfg["share_low"]), pcfg)),
        "baseline-high": Workload(ts, inp, out,
                                  make_hash_ids(inp, groups(pcfg["share_high"]), pcfg)),
    }


def workload_path(root: str | Path, window: str, workload: str) -> Path:
    return Path(root) / window / f"{'baseline' if workload in CLOSED_LOOP else workload}.jsonl"


def write(w: Workload, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        for row in w.rows():
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return sha256_file(path)


def read(path: str | Path) -> Workload:
    rows = [json.loads(line) for line in open(path)]
    return Workload(np.array([r["timestamp"] for r in rows]),
                    np.array([r["input_length"] for r in rows]),
                    np.array([r["output_length"] for r in rows]),
                    [r["hash_ids"] for r in rows])
