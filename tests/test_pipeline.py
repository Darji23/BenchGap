import csv
import json
import socket
import sys
from pathlib import Path

import pytest

from benchgap import workloads as wl
from benchgap.experiment import explain_runs, floor_check, search_one, stage_jobs
from benchgap.report import ReportError, build_report, explain
from benchgap.runner import RunError, Runner, SimBackend, Spec, VllmBench
from benchgap.server import Server, ServerError, parse_prometheus, preflight

from conftest import make_window


@pytest.fixture
def small(cfg, tmp_path):
    cfg["trace"].update(num_requests=600, num_windows=1)
    cfg["search"]["coarse_requests"] = 200
    cfg["slo"]["ttft_p99_ms"] = 1500
    for name, w in wl.build(make_window(), cfg["prefix"], cfg["seed"]).items():
        wl.write(w, wl.workload_path(tmp_path / "wl", "w0", name))
    return cfg, tmp_path


def quiet(*_):
    pass


def test_pipeline_to_report(small):
    cfg, tmp = small
    runner = Runner(cfg, SimBackend(), tmp / "res", tmp / "wl", quiet)
    for job in stage_jobs(cfg, "main"):
        assert search_one(cfg, runner, tmp / "res", *job).status == "ok"
    explain_runs(cfg, runner, tmp / "res")
    report = build_report(cfg, tmp / "res").read_text()
    assert "Simulated data" in report and "no baseline run at a similar" not in report
    rows = {r["workload"]: r for r in csv.DictReader(open(tmp / "res/summary.csv"))}
    assert set(rows) == set(wl.WORKLOADS)
    assert rows["baseline"]["synthetic"] == "True"
    assert float(rows["D"]["error"]) < 0 < float(rows["E"]["error"])


def test_interrupted_search_resumes_from_saved_runs(small):
    cfg, tmp = small

    class Flaky(SimBackend):
        left = 4

        def execute(self, *a):
            if self.left == 0:
                raise KeyboardInterrupt
            self.left -= 1
            return super().execute(*a)

    with pytest.raises(KeyboardInterrupt):
        search_one(cfg, Runner(cfg, Flaky(), tmp / "res", tmp / "wl", quiet), tmp / "res",
                   "baseline", "w0")
    lines = []
    search_one(cfg, Runner(cfg, SimBackend(), tmp / "res", tmp / "wl", lines.append),
               tmp / "res", "baseline", "w0")
    assert sum("(cached)" in x for x in lines) == 4


def test_results_from_other_settings_are_refused(small):
    cfg, tmp = small
    spec = Spec("baseline", "w0", 1.0, 200)
    Runner(cfg, SimBackend(), tmp / "res", tmp / "wl", quiet).run(spec)
    cfg["model"]["dtype"] = "float16"
    with pytest.raises(RunError, match="different settings"):
        Runner(cfg, SimBackend(), tmp / "res", tmp / "wl", quiet).run(spec)


def test_report_without_results(cfg, tmp_path):
    with pytest.raises(ReportError):
        build_report(cfg, tmp_path)


def test_cause_needs_matching_evidence():
    def cap(hit):
        return {"capacity_rps": 2.0, "repeats": [{"prefix_cache_hit_rate": hit}]}
    assert explain("E", 0.5, cap(0.9), cap(0.2), [], 0.05).startswith("cache hit rate")
    assert explain("E", 0.5, cap(0.2), cap(0.2), [], 0.05).startswith("unexplained")
    assert explain("E", 0.5, cap(0.1), cap(0.2), [], 0.05).startswith("unexplained")
    assert explain("E", 0.03, cap(0.9), cap(0.2), [], 0.05).startswith("no gap")


def test_prometheus_sums_over_labels():
    text = '# HELP x y\nvllm:a_total{engine="0",m="q w"} 2.0\nvllm:a_total{engine="1"} 3\nb 1e3\n'
    assert parse_prometheus(text) == {"vllm:a_total": 5.0, "b": 1000.0}


@pytest.fixture
def managed(small, monkeypatch):
    """A managed server whose `vllm` is tests/fake_vllm.py."""
    cfg, tmp = small
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        cfg["server"]["port"] = s.getsockname()[1]
    cfg["server"].update(expected_gpu=None, startup_timeout_s=30)
    script = Path(__file__).with_name("fake_vllm.py")
    monkeypatch.setenv("BENCHGAP_VLLM_BIN", f"{sys.executable} {script}")
    return cfg, tmp


def test_managed_server_open_and_closed_loop(managed):
    cfg, tmp = managed
    env = preflight(cfg["server"])
    assert env["vllm"] == "0.35.0"
    with Server(cfg, tmp / "server.log") as server:
        runner = Runner(cfg, VllmBench(cfg, server, env), tmp / "res", tmp / "wl", quiet)
        opened = runner.run(Spec("B", "w0", 80.0, 200))
        assert opened["passed"] and opened["cache_reset"]
        assert opened["achieved_rate"] == pytest.approx(80, rel=0.1)
        closed = runner.run(Spec("C", "w0", 4, 200))
        # Closed loop saturates the 100 req/s worker but the queue stays at 4.
        assert closed["achieved_rate"] == pytest.approx(100, rel=0.15) and closed["passed"]
        assert floor_check(cfg, runner, 50)["passed"]
        # A crashed test must never be recorded as a capacity failure.
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("FAKE_BENCH_CRASH", "1")
            with pytest.raises(RunError, match="boom"):
                runner.run(Spec("B", "w0", 10.0, 200))
        assert len(list((tmp / "res").rglob("rps10*"))) == 0
    assert not server.healthy()


def test_preflight_rejects_wrong_gpu_and_version(managed, monkeypatch):
    cfg, _ = managed
    monkeypatch.setattr("benchgap.server.gpu_info", lambda: [{"name": "NVIDIA L40S"}])
    cfg["server"]["expected_gpu"] = "L4"
    with pytest.raises(ServerError, match="expected one L4"):
        preflight(cfg["server"])
    monkeypatch.setattr("benchgap.server.gpu_info", lambda: [{"name": "NVIDIA L4"}])
    assert preflight(cfg["server"])["gpus"]
    cfg["server"]["version"] = "0.1.0"
    with pytest.raises(ServerError, match="expected vLLM"):
        preflight(cfg["server"])


def test_bench_command_flags(cfg, monkeypatch):
    monkeypatch.setenv("BENCHGAP_VLLM_BIN", "vllm")
    b = VllmBench(cfg, Server(cfg), {})
    opened = b.command(Spec("B", "w0", 4.0, 2000), Path("x"), Path("/t/r.json"))
    closed = b.command(Spec("C", "w0", 16, 2000), Path("x"), Path("/t/r.json"))
    assert opened[opened.index("--timed-trace-sec-multiplier") + 1] == "0.25"
    assert "--max-concurrency" not in opened
    assert "--no-self-timed" in closed and closed[closed.index("--max-concurrency") + 1] == "16"
    assert json.dumps(opened)
