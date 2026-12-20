"""Which searches each stage runs, in what order, and where capacities are stored."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from .runner import Runner, Spec
from .search import SearchResult, find_capacity
from .workloads import CLOSED_LOOP, WORKLOADS

STAGES = ("pilot", "main", "windows", "sensitivity")


def stage_jobs(cfg: dict[str, Any], stage: str) -> list[tuple[str, str]]:
    """(workload, window) pairs, shuffled so slow drift does not hit one workload."""
    extra = [f"w{i}" for i in range(1, cfg["trace"]["num_windows"])]
    jobs = {
        "pilot": [("baseline", "w0"), ("C", "w0")],
        "main": [(w, "w0") for w in WORKLOADS],
        "windows": [(w, win) for win in extra for w in WORKLOADS],
        "sensitivity": [("baseline-low", "w0"), ("baseline-high", "w0"),
                        ("baseline", "bursty"), ("B", "bursty")],
    }[stage]
    if stage != "pilot":
        random.Random(f"{cfg['seed']}-{stage}").shuffle(jobs)
    return jobs


def capacity_file(results: str | Path, experiment: str, workload: str, window: str) -> Path:
    return Path(results) / "capacity" / experiment / f"{window}__{workload}.json"


def load_capacities(results: str | Path, experiment: str) -> dict[tuple[str, str], dict]:
    folder = Path(results) / "capacity" / experiment
    found = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    return {(c["workload"], c["window"]): c for c in found}


def search_one(cfg: dict[str, Any], runner: Runner, results: str | Path, workload: str,
               window: str) -> SearchResult:
    """Run one capacity search. Finished runs are reused, so this is safe to repeat."""
    s, total = cfg["search"], cfg["trace"]["num_requests"]
    closed = workload in CLOSED_LOOP

    def run(load: float, rep: int, coarse: bool) -> dict[str, Any]:
        n = total
        if coarse:
            # Closed loop drops two rounds of warm-up and still needs enough requests.
            n = min(total, max(s["coarse_requests"], 5 * int(load) if closed else 0))
        return runner.run(Spec(workload, window, load, n, rep))

    # Start from the same workload on w0, or from the baseline for its variants.
    known = load_capacities(results, cfg["experiment"])
    family = "baseline" if workload.startswith("baseline-") else workload
    hint = known.get((family, "w0")) if (workload, window) != (family, "w0") else None
    warm = hint is not None and hint["limit"] is not None

    start = hint["limit"] if warm else s["start_users" if closed else "start_rate"]
    coarse = not warm
    base = known.get(("baseline", window)) or known.get(("baseline", "w0"))
    if not warm and workload != "baseline" and base and base["capacity_rps"]:
        # The baseline shows where to look. Skipping the short runs saves GPU time.
        start, coarse = base["capacity_rps"], workload == "E"  # E can be far away
        if closed:
            # Little's law: users in the system = arrival rate x time each one spends.
            stay = [r["latency_mean_s"] for r in base["repeats"] if r.get("latency_mean_s")]
            start = start * sum(stay) / len(stay) if stay else s["start_users"]

    runner.log(f"{workload} / {window}")
    result = find_capacity(
        run, start,
        min_load=1 if closed else s["min_rate"],
        max_load=min(s["max_users"], total // 5) if closed else s["max_rate"],
        tolerance=s["tolerance"], step=s["bracket_step"], repeats=s["repeats"],
        integer=closed, coarse=coarse)

    file = capacity_file(results, cfg["experiment"], workload, window)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({
        "experiment": cfg["experiment"], "fingerprint": runner.fingerprint,
        "synthetic": runner.backend.synthetic, "workload": workload, "window": window,
        **result.to_dict()}, indent=1))
    cap = f"{result.capacity_rps:.3g} req/s" if result.capacity_rps else "none"
    users = f" with {result.limit:g} users" if closed and result.limit else ""
    runner.log(f"  => capacity {cap}{users} [{result.status}], {result.runs} runs\n")
    return result


def explain_runs(cfg: dict[str, Any], runner: Runner, results: str | Path,
                 only: str | None = None, only_window: str | None = None) -> None:
    """Run the baseline at the rate A, B and C claimed was fine.

    Comparing queues is only fair at the same request rate, and the baseline search
    may never have visited that rate.
    """
    total = cfg["trace"]["num_requests"]
    for (workload, window), cap in load_capacities(results, cfg["experiment"]).items():
        if only not in (None, workload) or only_window not in (None, window):
            continue
        if workload in ("A", "B", "C") and cap["capacity_rps"]:
            runner.run(Spec("baseline", window, float(f"{cap['capacity_rps']:.4g}"), total,
                            full=True))


def status_lines(cfg: dict[str, Any], results: str | Path) -> list[str]:
    """What is finished, part-way or not started, for every search in the experiment."""
    caps = load_capacities(results, cfg["experiment"])
    raw = Path(results) / "raw" / cfg["experiment"]
    lines = [f"Experiment: {cfg['experiment']}"]
    for stage in ("main", "windows", "sensitivity"):
        lines.append(f"\n{stage}")
        for workload, window in sorted(stage_jobs(cfg, stage), key=lambda j: (j[1], j[0])):
            cap = caps.get((workload, window))
            saved = len(list((raw / workload / window).glob("*.json.gz")))
            if cap and cap["capacity_rps"]:
                state = f"done: {cap['capacity_rps']:.3g} req/s [{cap['status']}]"
            elif cap:
                state = f"done: no capacity found [{cap['status']}]"
            else:
                state = f"part-way: {saved} runs saved" if saved else "not started"
            lines.append(f"  {workload:14} {window:7} {state}")
    return lines


def floor_check(cfg: dict[str, Any], runner: Runner, requests: int = 150) -> dict[str, Any]:
    """One user at a time, so there is no queue: the best latency this GPU can give."""
    s = runner.run(Spec("C", "w0", 1, requests))
    target = cfg["slo"]["ttft_p99_ms"]
    p99 = s.get("ttft_p99_ms", math.inf)
    runner.log(f"Unloaded p99 TTFT: {p99:.0f} ms, target: {target} ms")
    if p99 > target:
        runner.log("UNREACHABLE: the target fails with no load at all. Raise slo.ttft_p99_ms.")
    elif p99 > target / 2:
        runner.log("TIGHT: long prompts alone use over half the target, so capacity will be "
                   "noisy. Consider a target of at least twice the unloaded p99.")
    else:
        runner.log("OK: the target leaves room for queueing.")
    return s


def estimate_hours(cfg: dict[str, Any], rate: float) -> dict[str, float]:
    """Rough GPU hours per stage if every workload's capacity were `rate` requests/s."""
    s, n = cfg["search"], cfg["trace"]["num_requests"]
    bisect = math.ceil(math.log2(math.log(s["bracket_step"]) / math.log1p(s["tolerance"])))
    full = (n / rate + 60) / 3600          # a run that passes
    stopped = 0.35 * full                  # a failing run, usually cut short
    start = 4 / 60                         # starting vLLM for each command
    # One pass and one fail to bracket, half the bisection each way, then the repeats.
    search = start + (1 + bisect / 2 + s["repeats"] - 1) * full + (1 + bisect / 2) * stopped
    coarse = 4 * (s["coarse_requests"] / rate + 60) / 3600
    jobs = {st: len(stage_jobs(cfg, st)) for st in STAGES}
    return {"baseline": search + coarse,
            "C, A, B, D, E": 5 * search,
            "explain": start + 3 * full,
            "windows": jobs["windows"] * search,
            "sensitivity": jobs["sensitivity"] * search}
