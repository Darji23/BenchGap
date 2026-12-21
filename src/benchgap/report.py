"""Compare every shortcut with the baseline and say why they differ, if the data can."""

from __future__ import annotations

import csv
import math
import statistics as st
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from .experiment import load_capacities  # noqa: E402
from .runner import load_record, summarise_record  # noqa: E402
from .workloads import DESCRIPTIONS, WORKLOADS  # noqa: E402

HOURS_PER_MONTH = 730
# Recorded for every run. Only p99 time-to-first-token decides pass or fail.
USER_METRICS = ("ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p99_ms",
                "itl_p99_ms", "latency_mean_s", "latency_p99_s")
SERVER_METRICS = ("achieved_rate", "output_tokens_per_s", "queue_time_mean_ms",
                  "peak_kv_usage", "preemptions", "prefix_cache_hit_rate")
RUN_COLUMNS = ("workload", "window", "run", "num_requests", "load", "counts", "passed",
               "reasons", "stopped_early", "connection_dropped", "full", *USER_METRICS,
               *SERVER_METRICS, "warnings")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
SHORTCUTS = [w for w in WORKLOADS if w != "baseline"]


class ReportError(RuntimeError):
    pass


def all_runs(cfg, results) -> list[dict]:
    """Every saved run, short and broken ones included, each with its file name."""
    out = []
    for f in sorted((Path(results) / "raw" / cfg["experiment"]).rglob("*.json.gz")):
        rec = load_record(f)
        spec = rec["meta"]["spec"]
        out.append({"workload": spec["workload"], "window": spec["window"],
                    "run": f.name[:-len(".json.gz")], **summarise_record(rec, cfg)})
    return out


def counts(run: dict, cfg) -> bool:
    """Full length and not broken. Short runs only located the limit."""
    return (run["num_requests"] == cfg["trace"]["num_requests"]
            and not run["connection_dropped"])


def load_runs(cfg, results) -> dict[tuple[str, str], list[dict]]:
    """Full-length runs only; short runs are just search hints."""
    runs: dict[tuple[str, str], list[dict]] = {}
    for r in all_runs(cfg, results):
        if counts(r, cfg):  # a retry counts, not the broken run before it
            runs.setdefault((r["workload"], r["window"]), []).append(r)
    return runs


def final_runs(cap: dict, runs: list[dict]) -> list[dict]:
    """The passing repeats at the reported limit, recomputed from the raw files."""
    return [r for r in runs if r["load"] == cap["limit"] and r["passed"] and not r["full"]]


def in_progress(rows: list[dict]) -> float | None:
    """Average requests inside the server (Little's law: completed rate x time each)."""
    vals = [r["achieved_rate"] * r["latency_mean_s"] for r in rows
            if r.get("achieved_rate") and r.get("latency_mean_s")]
    return st.mean(vals) if vals else None


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return st.mean(vals) if vals else None


def baseline_near(base_runs: list[dict], rate: float) -> list[dict]:
    """Finished baseline runs at the load closest to `rate`, if within 15% of it."""
    near = [r for r in base_runs if r["achieved_rate"] and abs(r["load"] / rate - 1) <= 0.15]
    if not near:
        return []
    closest = min(abs(r["load"] - rate) for r in near)
    return [r for r in near if abs(r["load"] - rate) == closest]


def explain(workload: str, error: float, cap: dict, base: dict, base_runs: list[dict],
            tolerance: float) -> str:
    """Name a cause only if the server's own metrics moved in the matching direction."""
    if abs(math.log1p(error)) <= math.log1p(tolerance):
        return "no gap larger than the search tolerance"
    reps = cap["repeats"]
    if workload in ("D", "E"):
        mine, ref = _mean(reps, "prefix_cache_hit_rate"), _mean(base["repeats"],
                                                                "prefix_cache_hit_rate")
        if mine is not None and ref is not None and abs(mine - ref) > 0.02 and (
                (mine > ref) == (error > 0)):
            return f"cache hit rate {mine:.0%} vs {ref:.0%} in the baseline"
        return "unexplained: cache hit rate does not match the gap"
    # A, B and C should matter through queueing, so compare queues at a similar rate.
    ref_runs = baseline_near(base_runs, cap["capacity_rps"])
    if not ref_runs:
        return "unexplained: no baseline run at a similar request rate"
    mine, ref = _mean(reps, "queue_time_mean_ms"), _mean(ref_runs, "queue_time_mean_ms")
    if mine is None or ref is None:
        return "unexplained: the server reported no queue time"
    if abs(mine - ref) > max(1.0, 0.1 * ref) and (mine < ref) == (error > 0):
        return (f"mean queue time {mine:.0f} ms vs {ref:.0f} ms in the baseline "
                f"at {ref_runs[0]['load']:.3g} req/s")
    return "unexplained: queue time does not match the gap"


def gpus(load: float, capacity: float) -> int:
    return math.ceil(round(load / capacity, 9))


def build_rows(cfg, caps, runs) -> list[dict[str, Any]]:
    rep, rows = cfg["report"], []
    for (workload, window), cap in sorted(caps.items()):
        base, c = caps.get(("baseline", window)), cap["capacity_rps"]
        good = [r for r in cap["repeats"] if r["passed"]]
        row = {
            "workload": workload, "window": window, "status": cap["status"],
            "capacity_rps": c, "limit": cap["limit"], "first_fail": cap["first_fail"],
            "ttft_p99_ms_min": min((r["ttft_p99_ms"] for r in good), default=None),
            "ttft_p99_ms_max": max((r["ttft_p99_ms"] for r in good), default=None),
            "warnings": " ".join(sorted({w for r in cap["repeats"] for w in r["warnings"]})),
            # Real traffic at the rate this shortcut called safe (from the explain stage).
            **{f"baseline_at_rate_{k}": None for k in ("load", *USER_METRICS, *SERVER_METRICS)},
            "error": None, "gpus": None, "gpu_shortfall": None, "monthly_usd_gap": None,
            "cause": "",
        }
        # What users and the server saw at the limit: mean over the passing repeats.
        final = final_runs(cap, runs.get((workload, window), []))
        row.update({k: _mean(final, k) for k in (*USER_METRICS, *SERVER_METRICS)})
        row["requests_in_progress"] = in_progress(final)
        if c:
            row["gpus"] = gpus(rep["example_load_rps"], c)
            if base and base["capacity_rps"] and workload != "baseline":
                b = base["capacity_rps"]
                row["error"] = c / b - 1
                row["gpu_shortfall"] = gpus(rep["example_load_rps"], b) - row["gpus"]
                row["monthly_usd_gap"] = (row["gpu_shortfall"] * rep["gpu_hourly_usd"]
                                          * HOURS_PER_MONTH)
                ref = baseline_near(runs.get(("baseline", window), []), c)
                if workload in ("A", "B", "C") and ref:
                    row["baseline_at_rate_load"] = ref[0]["load"]
                    row.update({f"baseline_at_rate_{k}": _mean(ref, k)
                                for k in (*USER_METRICS, *SERVER_METRICS)})
                if workload in SHORTCUTS:
                    row["cause"] = explain(workload, row["error"], cap, base,
                                           runs.get(("baseline", window), []),
                                           cfg["search"]["tolerance"])
        rows.append(row)
    return rows


def _axes(ax, title: str, xlabel: str = "", grid: str = "x") -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _save(fig, path: Path, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.99, -0.02, "SIMULATED DATA - not a GPU measurement", ha="right",
                 va="top", color=RED, fontsize=9, fontweight="bold")
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _label(w: str) -> str:
    return "Baseline" if w == "baseline" else f"{w}: {DESCRIPTIONS[w]}"


def charts(cfg, rows, runs, out: Path, synthetic: bool) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    windows = {f"w{i}" for i in range(cfg["trace"]["num_windows"])}
    sets = {w: [r for r in rows if r["workload"] == w and r["window"] in windows
                and r["capacity_rps"]] for w in WORKLOADS}
    present = [w for w in WORKLOADS if sets[w]]
    made = []

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(present) + 1.4))
    for y, w in enumerate(present):
        vals = [r["capacity_rps"] for r in sets[w]]
        ax.plot([min(vals), max(vals)], [y, y], color=BLUE, linewidth=2, alpha=0.45)
        ax.scatter(vals, [y] * len(vals), s=42, color=BLUE, edgecolor="white", zorder=3)
        ax.annotate(f"{st.median(vals):.2f}", (max(vals), y), xytext=(9, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(present)), [_label(w) for w in present], color=INK)
    ax.set_ylim(len(present) - 0.5, -0.5)
    ax.set_xlim(left=0)
    ax.margins(x=0.12)
    _axes(ax, "Capacity per workload (one dot per trace window, label = median)",
          f"Requests/s with p99 time-to-first-token under {cfg['slo']['ttft_p99_ms']} ms")
    _save(fig, out / "capacity.png", synthetic)
    made.append("capacity.png")

    err = {w: [r["error"] for r in sets[w] if r["error"] is not None] for w in SHORTCUTS}
    err = {w: e for w, e in err.items() if e}
    if err:
        fig, ax = plt.subplots(figsize=(8, 0.6 * len(err) + 1.4))
        for y, (w, e) in enumerate(err.items()):
            mid = st.median(e) * 100
            ax.barh(y, mid, height=0.5, color=RED if mid > 0 else BLUE)
            ax.plot([min(e) * 100, max(e) * 100], [y, y], color=INK, linewidth=1.5)
            edge = max(max(e) * 100, 0) if mid >= 0 else min(min(e) * 100, 0)
            ax.annotate(f"{mid:+.0f}%", (edge, y), xytext=(7 if mid >= 0 else -7, 0),
                        textcoords="offset points", va="center",
                        ha="left" if mid >= 0 else "right", color=INK)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(range(len(err)), [_label(w) for w in err], color=INK)
        ax.set_ylim(len(err) - 0.5, -0.5)
        ax.margins(x=0.18)
        _axes(ax, "Benchmark error (bar = median, line = range across windows)",
              "Capacity compared with the baseline, %.  Right = too optimistic, "
              "you buy too few GPUs")
        _save(fig, out / "benchmark_error.png", synthetic)
        made.append("benchmark_error.png")

    def curve(w):
        pts: dict[float, list[float]] = {}
        for r in runs.get((w, "w0"), []):
            if r.get("ttft_p99_ms"):
                pts.setdefault(r["load"], []).append((r["achieved_rate"] if w == "C"
                                                      else r["load"], r["ttft_p99_ms"]))
        return sorted((st.median(x for x, _ in v), st.median(y for _, y in v))
                      for v in pts.values())

    shown = [w for w in SHORTCUTS if curve(w)]
    if shown and curve("baseline"):
        fig, axes = plt.subplots(1, len(shown), figsize=(3.1 * len(shown), 3.3), sharex=True,
                                 sharey=True, squeeze=False)
        for ax, w in zip(axes[0], shown):
            ax.plot(*zip(*curve("baseline")), color=BLUE, linewidth=2, marker="o",
                    markersize=5, label="Baseline")
            ax.plot(*zip(*curve(w)), color=ORANGE, linewidth=2, marker="o", markersize=5,
                    label="Shortcut")
            ax.axhline(cfg["slo"]["ttft_p99_ms"], color=MUTED, linewidth=1, linestyle="--")
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(which="minor", length=0)
            _axes(ax, f"Run {w}", "Requests/s", grid="y")
        axes[0][0].set_ylabel("p99 time-to-first-token, ms (log)", color=MUTED)
        axes[0][0].legend(frameon=False, fontsize=9, labelcolor=INK)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _save(fig, out / "latency_vs_rate.png", synthetic)
        made.append("latency_vs_rate.png")

    load, price = cfg["report"]["example_load_rps"], cfg["report"]["gpu_hourly_usd"]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(present) + 1.4))
    for y, w in enumerate(present):
        count = gpus(load, st.median(r["capacity_rps"] for r in sets[w]))
        ax.barh(y, count, height=0.5, color=INK if w == "baseline" else BLUE)
        ax.annotate(f"{count}  (${count * price * HOURS_PER_MONTH:,.0f}/month)", (count, y),
                    xytext=(7, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(present)), [_label(w) for w in present], color=INK)
    ax.set_ylim(len(present) - 0.5, -0.5)
    ax.margins(x=0.28)
    _axes(ax, f"GPUs each test would tell you to buy for {load:g} requests/s",
          f"GPUs, at an example price of ${price:.2f} per GPU-hour. Baseline = what you need")
    _save(fig, out / "gpus_needed.png", synthetic)
    return [*made, "gpus_needed.png"]


def _fmt(x, spec: str, none: str = "-") -> str:
    return none if x is None else format(x, spec)


def write_markdown(cfg, rows, runs, made, out: Path, synthetic: bool) -> None:
    lines = [f"# BenchGap report: {cfg['experiment']}", ""]
    if synthetic:
        lines += ["> **Simulated data from a toy server. These are not GPU measurements.**", ""]
    lines += [f"Target: p99 time-to-first-token under {cfg['slo']['ttft_p99_ms']} ms. "
              "Error = shortcut capacity / baseline capacity - 1, within the same trace window. "
              "Positive means the test is too optimistic.", "",
              "| Workload | Window | Capacity (req/s) | Error | GPUs for "
              f"{cfg['report']['example_load_rps']:g} req/s | GPUs short | Cause |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        cap = _fmt(r["capacity_rps"], ".3g")
        if r["status"] == "at_max_load":
            cap = f"at least {cap}"
        elif r["status"] == "below_min_load":
            cap = "below the search range"
        lines.append(f"| {r['workload']} | {r['window']} | {cap} | {_fmt(r['error'], '+.0%')} | "
                     f"{_fmt(r['gpus'], 'd')} | {_fmt(r['gpu_shortfall'], '+d')} | {r['cause']} |")
    def u(x, spec: str, unit: str = "") -> str:
        return "-" if x is None else f"{format(x, spec)}{unit}"
    f1, f0, pct = (lambda x: _fmt(x, ".1f")), (lambda x: _fmt(x, ".0f")), (lambda x: _fmt(x, ".0%"))
    secs = lambda ms: None if ms is None else ms / 1000  # noqa: E731
    lines += ["", "## What users see at each capacity", "",
              "Mean over the passing repeats at the reported limit. Only p99 time to first "
              "token decides pass or fail; the rest is recorded.", "",
              "| Workload | Window | First token p50 | p95 | p99 | Per token p50 | p99 | "
              "Longest gap between tokens, p99 | Whole answer, mean | p99 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['workload']} | {r['window']} | {u(r['ttft_p50_ms'], '.0f', ' ms')} | "
                     f"{u(r['ttft_p95_ms'], '.0f', ' ms')} | {u(r['ttft_p99_ms'], '.0f', ' ms')} | "
                     f"{u(r['tpot_p50_ms'], '.0f', ' ms')} | {u(r['tpot_p99_ms'], '.0f', ' ms')} | "
                     f"{u(r['itl_p99_ms'], '.0f', ' ms')} | {u(r['latency_mean_s'], '.1f', ' s')} | "
                     f"{u(r['latency_p99_s'], '.1f', ' s')} |")
    lines += ["", "## Inside the server at each capacity", "",
              "| Workload | Window | Completed req/s | Output tokens/s | Requests in progress, "
              "mean | Queue time, mean | Peak KV cache use | Preemptions per run | "
              "Prefix cache hit rate |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['workload']} | {r['window']} | {_fmt(r['achieved_rate'], '.2f')} | "
                     f"{f0(r['output_tokens_per_s'])} | {f0(r['requests_in_progress'])} | "
                     f"{u(r['queue_time_mean_ms'], '.1f', ' ms')} | {pct(r['peak_kv_usage'])} | "
                     f"{f1(r['preemptions'])} | {pct(r['prefix_cache_hit_rate'])} |")
    real = [r for r in rows if r["baseline_at_rate_load"] is not None]
    if real:
        lines += ["", "## Real traffic at the rate each shortcut called safe", "",
                  "The baseline workload, run in full at that rate (the explain stage).", "",
                  "| Shortcut | Window | Rate sent | Completed req/s | First token p50 | p99 | "
                  "Per token p50 | Whole answer, mean | Queue time, mean | Peak KV cache use | "
                  "Preemptions |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in real:
            g = lambda k: r[f"baseline_at_rate_{k}"]  # noqa: E731
            lines.append(
                f"| {r['workload']} | {r['window']} | {g('load'):.3g} req/s | "
                f"{_fmt(g('achieved_rate'), '.2f')} | {u(secs(g('ttft_p50_ms')), '.1f', ' s')} | "
                f"{u(secs(g('ttft_p99_ms')), '.1f', ' s')} | {u(g('tpot_p50_ms'), '.0f', ' ms')} | "
                f"{u(g('latency_mean_s'), '.1f', ' s')} | {u(secs(g('queue_time_mean_ms')), '.1f', ' s')} | "
                f"{pct(g('peak_kv_usage'))} | {f0(g('preemptions'))} |")
    warned = [r for r in rows if r["warnings"]]
    if warned:
        lines += ["", "**Warnings.** The load generator may have limited these runs, so their "
                  "latency can be wrong: " + ", ".join(
                      f"{r['workload']}/{r['window']} ({r['warnings']})" for r in warned)]
    lines += ["", "## Every full-length run", "",
              "Short runs only located the limit and are left out; runs that only lost a "
              "connection were repeated. Runs stopped early show no server figures, "
              "because they cover only part of the test. All runs, with every metric, are in `runs.csv`.", "",
              "| Workload | Window | Run | Verdict | First token p50 | p99 | Per token p50 | "
              "Completed req/s | Queue time, mean | Preemptions |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in runs if counts(r, cfg)),
                    key=lambda r: (WORKLOADS.index(r["workload"]) if r["workload"] in WORKLOADS
                                   else 99, r["window"], r["full"], r["load"], r["rep"])):
        verdict = ("stopped early: p99 could no longer pass" if r["stopped_early"] else
                   "pass" if r["passed"] else "fail: " + ", ".join(r["reasons"]))
        if r["full"]:
            verdict += " (explain)"
        # A run stopped early measured the server for only part of the test.
        partial = r["stopped_early"]
        lines.append(f"| {r['workload']} | {r['window']} | {r['run']} | {verdict} | "
                     f"{u(r.get('ttft_p50_ms'), '.0f', ' ms')} | {u(r.get('ttft_p99_ms'), '.0f', ' ms')} | "
                     f"{u(r.get('tpot_p50_ms'), '.0f', ' ms')} | {_fmt(r.get('achieved_rate') or None, '.2f')} | "
                     f"{'-' if partial else u(r.get('queue_time_mean_ms'), '.1f', ' ms')} | "
                     f"{'-' if partial else f0(r.get('preemptions'))} |")
    lines += ["", *[f"![{m}](charts/{m})" for m in made], ""]
    out.write_text("\n".join(lines))


def build_report(cfg: dict[str, Any], results: str | Path) -> Path:
    results = Path(results)
    caps = load_capacities(results, cfg["experiment"])
    if not caps:
        raise ReportError(f"no capacities for '{cfg['experiment']}' in {results}; run a search")
    if len({(c["fingerprint"], c["synthetic"]) for c in caps.values()}) > 1:
        raise ReportError("capacities come from different settings; do not compare them")
    synthetic = next(iter(caps.values()))["synthetic"]
    every = all_runs(cfg, results)
    runs: dict[tuple[str, str], list[dict]] = {}
    for r in every:
        if counts(r, cfg):  # a retry counts, not the broken run before it
            runs.setdefault((r["workload"], r["window"]), []).append(r)
    rows = build_rows(cfg, caps, runs)
    with open(results / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ["synthetic", *RUN_COLUMNS], extrasaction="ignore")
        writer.writeheader()
        writer.writerows({"synthetic": synthetic, **r, "counts": counts(r, cfg),
                          "reasons": " ".join(r["reasons"]),
                          "warnings": " ".join(r["warnings"])} for r in every)
    with open(results / "summary.csv", "w", newline="") as f:
        fields = ["synthetic", *rows[0]]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows({"synthetic": synthetic, **r} for r in rows)
    made = charts(cfg, rows, runs, results / "charts", synthetic)
    path = results / "report.md"
    write_markdown(cfg, rows, [r for v in runs.values() for r in v], made, path, synthetic)
    return path
