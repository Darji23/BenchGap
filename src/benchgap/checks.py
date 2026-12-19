"""Stop the build if a workload differs from the baseline in more than one way."""

from __future__ import annotations

import numpy as np

from .workloads import Workload

LENGTH_TOLERANCE = 0.005


class CheckError(ValueError):
    pass


def ideal_hit_rate(w: Workload, block: int = 16, cache_block: int = 64) -> float:
    """Share of input tokens an unlimited prefix cache could reuse.

    `block` is tokens per prefix id, `cache_block` is the server's cache block size.
    """
    per = cache_block // block
    seen: set[tuple[int, ...]] = set()
    hit = 0
    for ids, length in zip(w.hash_ids, w.input_lengths):
        # The server caches full blocks only and always computes at least one token.
        full, usable = int(length) // cache_block, (int(length) - 1) // cache_block
        matched, matching = 0, True
        for b in range(full):
            key = (b, *ids[b * per:(b + 1) * per])
            if matching and b < usable and key in seen:
                matched += 1
            else:
                matching = False
            seen.add(key)
        hit += matched * cache_block
    return hit / float(w.input_lengths.sum())


def check_workload(name: str, w: Workload, base: Workload, max_total: int, block: int) -> None:
    def fail(msg: str) -> None:
        raise CheckError(f"{name}: {msg}")

    n = len(base.timestamps)
    if not len(w.timestamps) == len(w.input_lengths) == len(w.output_lengths) == len(
            w.hash_ids) == n:
        fail(f"request count differs from the baseline's {n}")
    for label, a, b in (("input", w.input_lengths, base.input_lengths),
                        ("output", w.output_lengths, base.output_lengths)):
        if abs(a.mean() / b.mean() - 1) > LENGTH_TOLERANCE:
            fail(f"average {label} length {a.mean():.1f} != {b.mean():.1f}")
        if a.min() < 1:
            fail(f"{label} length below 1")
    if (w.input_lengths + w.output_lengths).max() > max_total:
        fail(f"a request exceeds {max_total} total tokens")
    if w.timestamps[0] != 0 or (np.diff(w.timestamps) < 0).any():
        fail("timestamps must start at 0 and never decrease")
    if abs(w.timestamps[-1] / (n - 1) - 1) > 1e-6:
        fail("average rate is not 1 request per second")
    for k, (ids, length) in enumerate(zip(w.hash_ids, w.input_lengths)):
        # With too few ids vLLM silently shortens the prompt.
        if len(ids) != -(-int(length) // block):
            fail(f"request {k} has {len(ids)} prefix ids for {length} tokens")


def check_all(workloads: dict[str, Workload], max_total: int, block: int,
              cache_block: int = 64) -> dict[str, float]:
    """Raise CheckError on any problem; return each workload's ideal cache hit rate."""
    base = workloads["baseline"]
    for name, w in workloads.items():
        check_workload(name, w, base, max_total, block)

    same = np.array_equal
    unchanged = {
        "A": ("timestamps",),
        "B": ("input_lengths", "output_lengths", "hash_ids"),
        "D": ("timestamps", "input_lengths", "output_lengths"),
        "E": ("timestamps", "input_lengths", "output_lengths"),
        "baseline-low": ("timestamps", "input_lengths", "output_lengths"),
        "baseline-high": ("timestamps", "input_lengths", "output_lengths"),
    }
    for name, fields in unchanged.items():
        for f in fields if name in workloads else ():
            a, b = getattr(workloads[name], f), getattr(base, f)
            if not (a == b if f == "hash_ids" else same(a, b)):
                raise CheckError(f"{name}: {f} changed, but only one thing may change")

    hit = {k: ideal_hit_rate(w, block, cache_block) for k, w in workloads.items()}
    if hit.get("D", 0) != 0:
        raise CheckError("D still shares prefixes")
    order = [hit[k] for k in ("D", "baseline-low", "baseline", "baseline-high", "E") if k in hit]
    if any(a >= b for a, b in zip(order, order[1:])):
        raise CheckError(f"prefix sharing is not ordered as intended: {hit}")
    if "A" in hit and abs(hit["A"] - hit["baseline"]) > 0.01:
        raise CheckError("A changed prefix sharing as well as lengths")
    return hit
