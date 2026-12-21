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
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
SHORTCUTS = [w for w in WORKLOADS if w != "baseline"]


class ReportError(RuntimeError):
    pass


def load_runs(cfg, results) -> dict[tuple[str, str], list[dict]]:
    """Full-length runs only; short runs are just search hints."""
    runs: dict[tuple[str, str], list[dict]] = {}
    for f in sorted((Path(results) / "raw" / cfg["experiment"]).rglob("*.json.gz")):
        rec = load_record(f)
        spec = rec["meta"]["spec"]
        if spec["num_requests"] == cfg["trace"]["num_requests"]:
            summary = summarise_record(rec, cfg)
            if not summary["connection_dropped"]:  # the retry counts, not the broken run
                runs.setdefault((spec["workload"], spec["window"]), []).append(summary)
    return runs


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
            "queue_time_mean_ms": _mean(good, "queue_time_mean_ms"),
            "prefix_cache_hit_rate": _mean(good, "prefix_cache_hit_rate"),
            "peak_kv_usage": _mean(good, "peak_kv_usage"),
            "preemptions": _mean(good, "preemptions"),
            # What users would see at this load, beyond the first token.
            "tpot_p50_ms": _mean(good, "tpot_p50_ms"),
            "tpot_p99_ms": _mean(good, "tpot_p99_ms"),
            "latency_mean_s": _mean(good, "latency_mean_s"),
            "output_tokens_per_s": _mean(good, "output_tokens_per_s"),
            "warnings": " ".join(sorted({w for r in cap["repeats"] for w in r["warnings"]})),
            # Real traffic at the rate this shortcut called safe (from the explain stage).
            "baseline_at_rate_load": None, "baseline_at_rate_ttft_p99_ms": None,
            "baseline_at_rate_queue_time_mean_ms": None, "baseline_at_rate_preemptions": None,
            "error": None, "gpus": None, "gpu_shortfall": None, "monthly_usd_gap": None,
            "cause": "",
        }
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
                    row.update(baseline_at_rate_load=ref[0]["load"],
                               baseline_at_rate_ttft_p99_ms=_mean(ref, "ttft_p99_ms"),
                               baseline_at_rate_queue_time_mean_ms=_mean(ref, "queue_time_mean_ms"),
                               baseline_at_rate_preemptions=_mean(ref, "preemptions"))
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


def write_markdown(cfg, rows, made, out: Path, synthetic: bool) -> None:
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
    lines += ["", "**Beyond the first token**, at each capacity: time per output token "
              "(median and p99) and the average time for a whole answer. These are recorded, "
              "not part of the target.", "",
              "| Workload | Window | Per token, median | Per token, p99 | Whole answer |",
              "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['workload']} | {r['window']} | {_fmt(r['tpot_p50_ms'], '.0f')} ms | "
                     f"{_fmt(r['tpot_p99_ms'], '.0f')} ms | {_fmt(r['latency_mean_s'], '.1f')} s |")
    real = [r for r in rows if r["baseline_at_rate_ttft_p99_ms"] is not None]
    if real:
        lines += ["", "**Real traffic at the rate each shortcut called safe** (explain stage).", "",
                  "| Shortcut | Window | Rate | p99 first token | Mean queue time | Preemptions |",
                  "|---|---|---|---|---|---|"]
        for r in real:
            secs = lambda ms: None if ms is None else ms / 1000  # noqa: E731
            lines.append(
                f"| {r['workload']} | {r['window']} | {r['baseline_at_rate_load']:.3g} req/s | "
                f"{_fmt(secs(r['baseline_at_rate_ttft_p99_ms']), '.1f')} s | "
                f"{_fmt(secs(r['baseline_at_rate_queue_time_mean_ms']), '.1f')} s | "
                f"{_fmt(r['baseline_at_rate_preemptions'], '.0f')} |")
    warned = [r for r in rows if r["warnings"]]
    if warned:
        lines += ["", "**Warnings.** The load generator may have limited these runs, so their "
                  "latency can be wrong: " + ", ".join(
                      f"{r['workload']}/{r['window']} ({r['warnings']})" for r in warned)]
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
    runs = load_runs(cfg, results)
    rows = build_rows(cfg, caps, runs)
    with open(results / "summary.csv", "w", newline="") as f:
        fields = ["synthetic", *rows[0]]
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows({"synthetic": synthetic, **r} for r in rows)
    made = charts(cfg, rows, runs, results / "charts", synthetic)
    path = results / "report.md"
    write_markdown(cfg, rows, made, path, synthetic)
    return path
