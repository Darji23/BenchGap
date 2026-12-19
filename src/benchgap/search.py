"""Find the highest load that meets the latency target.

1. Short runs double (or halve) the load to find the right neighbourhood. They are
   only a hint: no reported number relies on a short run.
2. Full-length runs step up or down until one passes and a higher one fails.
3. Bisect until the two are within the tolerance.
4. Repeat the passing load. If most repeats fail, step down and try again.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

# run(load, rep, coarse) -> metrics dict with at least "passed" and "achieved_rate"
RunFn = Callable[[float, int, bool], dict[str, Any]]


@dataclass
class SearchResult:
    status: str                     # ok | at_max_load | below_min_load
    limit: float | None             # highest confirmed load
    first_fail: float | None        # lowest load that failed
    capacity_rps: float | None      # requests/s: the load itself, or measured for users
    repeats: list[dict[str, Any]] = field(default_factory=list)
    runs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def find_capacity(run: RunFn, start: float, *, min_load: float, max_load: float,
                  tolerance: float = 0.05, step: float = 1.25, repeats: int = 3,
                  integer: bool = False, coarse: bool = True) -> SearchResult:
    seen: dict[tuple[float, int, bool], dict[str, Any]] = {}

    def tidy(x: float) -> float:
        x = min(max(x, min_load), max_load)
        return float(round(x)) if integer else float(f"{x:.4g}")

    def go(load: float, rep: int = 0, is_coarse: bool = False) -> bool:
        key = (load, rep, is_coarse)
        if key not in seen:
            seen[key] = run(load, rep, is_coarse)
        return bool(seen[key]["passed"])

    def done(status, lo=None, hi=None, reps=()):
        cap = None
        if lo is not None:
            rates = sorted(r["achieved_rate"] for r in reps if r["passed"])
            cap = rates[len(rates) // 2] if integer else lo
        return SearchResult(status, lo, hi, cap, list(reps), len(seen))

    x = tidy(start)
    if coarse:
        if go(x, 0, True):
            while x < max_load and go(tidy(x * 2), 0, True):
                x = tidy(x * 2)
        else:
            while x > min_load:
                x = tidy(x / 2)
                if go(x, 0, True):
                    break
        x = tidy(x * math.sqrt(2))

    lo = hi = None
    while lo is None or hi is None:
        if go(x):
            lo = x
            if hi is None:
                if x >= max_load:
                    break
                nxt = tidy(x * step)
                x = nxt if nxt > x else tidy(x + 1)
        else:
            hi = x
            if lo is None:
                if x <= min_load:
                    return done("below_min_load", None, hi)
                nxt = tidy(x / step)
                x = nxt if nxt < x else tidy(x - 1)

    def close(a: float, b: float) -> bool:
        return b / a <= 1 + tolerance or (integer and b - a <= 1)

    while hi is not None and not close(lo, hi):
        mid = tidy(math.sqrt(lo * hi))
        if not lo < mid < hi:
            break
        if go(mid):
            lo = mid
        else:
            hi = mid

    while True:
        outcomes = [go(lo, r) for r in range(repeats)]
        if 2 * sum(outcomes) > repeats:
            reps = [seen[(lo, r, False)] for r in range(repeats)]
            return done("ok" if hi is not None else "at_max_load", lo, hi, reps)
        hi = lo
        lower = tidy(lo / (1 + tolerance))
        if lower >= lo:
            lower = tidy(lo - 1) if integer else min_load
        if lower >= lo or lo <= min_load:
            return done("below_min_load", None, hi)
        lo = lower
