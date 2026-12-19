"""Command line: fetch, build, check, estimate, preflight, floor, search, report, demo, mock-check."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import workloads as wl
from .checks import CheckError, check_all
from .config import ConfigError, load_config
from .experiment import (STAGES, estimate_hours, explain_runs, floor_check, search_one,
                         stage_jobs)
from .runner import RunError, Runner, SimBackend, VllmBench
from .server import Server, ServerError, preflight
from .trace import fetch_trace, load_trace, select_windows


def build_workloads(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    fetch_trace(cfg["trace"])
    windows = select_windows(*load_trace(cfg["trace"]), cfg["trace"])
    manifest: dict[str, Any] = {"seed": cfg["seed"], "windows": {}}
    for w in windows:
        files = wl.build(w, cfg["prefix"], cfg["seed"])
        # Check everything, including files no stage needs, then write the needed ones.
        hit = check_all(files, cfg["trace"]["max_total_tokens"], cfg["prefix"]["block_tokens"],
                        cfg["server"]["block_size"])
        manifest["windows"][w.name] = {
            "start_index": w.start_index, "span_hours": round(w.span_hours, 2),
            "burstiness_cv": round(w.burstiness, 4), "peak_ratio": round(w.peak_ratio, 2),
            "mean_input": round(float(w.input_lengths.mean()), 1),
            "mean_output": round(float(w.output_lengths.mean()), 1),
            "files": {name: {"sha256": wl.write(x, wl.workload_path(root, w.name, name)),
                             "ideal_cache_hit_rate": round(hit[name], 4)}
                      for name, x in files.items() if name in wl.needed(w.name)}}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def print_manifest(m: dict[str, Any]) -> None:
    print(f"{'window':8}{'span h':>8}{'burst CV':>10}{'peak':>7}{'in':>8}{'out':>8}"
          "   ideal cache hit rate")
    for name, w in m["windows"].items():
        hits = "  ".join(f"{k} {v['ideal_cache_hit_rate']:.0%}" for k, v in w["files"].items())
        print(f"{name:8}{w['span_hours']:8.1f}{w['burstiness_cv']:10.2f}{w['peak_ratio']:7.1f}"
              f"{w['mean_input']:8.0f}{w['mean_output']:8.0f}   {hits}")


def verify_files(cfg: dict[str, Any], root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text())
    for name, w in manifest["windows"].items():
        files = {}
        for kind, meta in w["files"].items():
            path = wl.workload_path(root, name, kind)
            if wl.sha256_file(path) != meta["sha256"]:
                raise CheckError(f"{path} changed since it was built")
            files[kind] = wl.read(path)
        check_all(files, cfg["trace"]["max_total_tokens"], cfg["prefix"]["block_tokens"],
                  cfg["server"]["block_size"])
    print_manifest(manifest)
    print("All checks passed.")


def cmd_gpu(cfg, a) -> None:
    root = Path(a.workloads)
    verify_files(cfg, root)
    env = preflight(cfg["server"])
    log = Path(a.results) / "logs" / f"server-{time.strftime('%Y%m%d-%H%M%S')}.log"
    with Server(cfg, log) as server:
        runner = Runner(cfg, VllmBench(cfg, server, env), a.results, root)
        if a.cmd == "floor":
            floor_check(cfg, runner)
        elif a.stage == "explain":
            explain_runs(cfg, runner, a.results)
        else:
            for job in stage_jobs(cfg, a.stage) if a.stage else [(a.workload, a.window)]:
                search_one(cfg, runner, a.results, *job)


def cmd_demo(cfg, a) -> None:
    """Whole pipeline against the toy simulator, no GPU."""
    from .report import build_report

    cfg = copy.deepcopy(cfg)
    cfg["experiment"] = "demo-simulated"
    out = Path(a.results) / "demo"
    shutil.rmtree(out, ignore_errors=True)
    runner = Runner(cfg, SimBackend(), out, a.workloads)
    for stage in STAGES:
        for workload, window in stage_jobs(cfg, stage):
            search_one(cfg, runner, out, workload, window)
    explain_runs(cfg, runner, out)
    print(f"Simulated report: {build_report(cfg, out)}")


def cmd_mock_check(cfg, a) -> None:
    """Real `vllm bench serve` + real HTTP, against a server whose limit is known."""
    from .mock_server import known_limit

    cfg = copy.deepcopy(cfg)
    out = Path(a.results) / "mock"
    shutil.rmtree(out, ignore_errors=True)
    cfg["experiment"] = "mock-check"
    cfg["server"].update(mode="external", base_url=f"http://127.0.0.1:{a.port}")
    cfg["search"].update(start_rate=a.service_rate / 3, repeats=1, coarse_requests=200)
    proc = subprocess.Popen([sys.executable, "-m", "benchgap.mock_server", "--port",
                             str(a.port), "--service-rate", str(a.service_rate),
                             "--model", cfg["model"]["name"]])
    try:
        server = Server(cfg)
        for _ in range(50):
            if proc.poll() is not None:
                raise ServerError("the mock server did not start; is the port in use?")
            if server.healthy():
                break
            time.sleep(0.2)
        runner = Runner(cfg, VllmBench(cfg, server, {}, synthetic=True), out, a.workloads)
        found = search_one(cfg, runner, out, "B", "w0").capacity_rps
    finally:
        proc.terminate()
        proc.wait()
    truth = known_limit(a.service_rate, cfg["trace"]["num_requests"],
                        cfg["slo"]["ttft_p99_ms"] / 1000)
    off = (found or 0) / truth - 1
    print(f"Known limit {truth:.2f} req/s, found {found or 0:.2f} req/s ({off:+.1%})")
    if abs(off) > 0.05:
        raise RunError("the search missed the known limit by more than 5%")
    print("Mock check passed.")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="benchgap", description=__doc__)
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--workloads", default="data/workloads")
    p.add_argument("--results", default="results")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download BurstGPT and verify its checksum")
    sub.add_parser("build", help="write all workload files and check them")
    sub.add_parser("check", help="verify existing workload files")
    sub.add_parser("preflight", help="check the GPU and vLLM version")
    e = sub.add_parser("estimate", help="rough GPU hours per stage")
    e.add_argument("--rate", type=float, required=True, help="expected capacity, requests/s")
    sub.add_parser("floor", help="latency with no load: is the target reachable at all?")
    s = sub.add_parser("search", help="find capacities on a real server")
    group = s.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=[*STAGES, "explain"])
    group.add_argument("--workload", choices=[*wl.WORKLOADS, "baseline-low", "baseline-high"])
    s.add_argument("--window", default="w0")
    sub.add_parser("report", help="write summary.csv, charts and report.md")
    sub.add_parser("demo", help="run everything on a toy simulator, no GPU")
    m = sub.add_parser("mock-check", help="test vllm bench + search against a known limit")
    m.add_argument("--port", type=int, default=8001)
    m.add_argument("--service-rate", type=float, default=50.0)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        cfg = load_config(a.config)
        if a.cmd == "fetch":
            print(f"Ready: {fetch_trace(cfg['trace'])}")
        elif a.cmd == "build":
            print_manifest(build_workloads(cfg, Path(a.workloads)))
            print("All checks passed.")
        elif a.cmd == "check":
            verify_files(cfg, Path(a.workloads))
        elif a.cmd == "preflight":
            print(json.dumps(preflight(cfg["server"]), indent=1))
        elif a.cmd == "estimate":
            hours = estimate_hours(cfg, a.rate)
            for k, v in hours.items():
                print(f"{k:12}{v:6.1f} h")
            print(f"{'total':12}{sum(hours.values()):6.1f} h")
        elif a.cmd in ("search", "floor"):
            cmd_gpu(cfg, a)
        elif a.cmd == "report":
            from .report import build_report
            print(f"Report: {build_report(cfg, a.results)}")
        elif a.cmd == "demo":
            cmd_demo(cfg, a)
        elif a.cmd == "mock-check":
            cmd_mock_check(cfg, a)
    except (CheckError, ConfigError, RunError, ServerError, FileNotFoundError, ValueError,
            RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
