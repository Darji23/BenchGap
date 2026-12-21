import csv
import json
import socket
import sys
from pathlib import Path

import pytest

from benchgap import workloads as wl
from benchgap.experiment import explain_runs, floor_check, search_one, stage_jobs
from benchgap.report import ReportError, build_report, explain
from benchgap.cli import main, parser
from benchgap.runner import Pause, RunError, Runner, SimBackend, Spec, VllmBench
from benchgap.server import Server, ServerError, count_slower, parse_prometheus, preflight

from conftest import ROOT, make_window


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
    assert "What users see" in report and "called safe" in report and "Every full-length run" in report
    assert (tmp / "res/runs.csv").exists()
    assert rows["B"]["baseline_at_rate_load"] and rows["B"]["tpot_p50_ms"]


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


def test_max_runs_pauses_and_continues(small):
    cfg, tmp = small
    for _ in range(30):
        runner = Runner(cfg, SimBackend(), tmp / "res", tmp / "wl", quiet, max_runs=2)
        try:
            result = search_one(cfg, runner, tmp / "res", "baseline", "w0")
            break
        except Pause:
            assert runner.new_runs == 2
    whole = search_one(cfg, Runner(cfg, SimBackend(), tmp / "other", tmp / "wl", quiet),
                       tmp / "other", "baseline", "w0")
    assert result.capacity_rps == whole.capacity_rps


def test_notebook_commands_parse():
    """Every !python line in the notebook must be a valid command."""
    nb = json.loads((ROOT / "notebooks/colab_run.ipynb").read_text())
    fill = {"$TTFT_MS": "800", "$WORKLOAD": "A", "$WINDOW": "w1"}
    seen = 0
    for cell in nb["cells"]:
        for line in cell["source"]:
            if line.startswith("!python -m benchgap"):
                args = [fill.get(x, x) for x in line.split()[3:]]
                parsed = parser().parse_args(args)
                assert parsed.config == "configs/experiment.yaml"
                assert "--ttft-ms" not in args or parsed.ttft_ms == 800
                seen += 1
    assert seen >= 15


def test_settings_work_before_and_after_the_command():
    assert parser().parse_args(["--results", "x", "status"]).results == "x"
    assert parser().parse_args(["status", "--results", "x"]).results == "x"


def test_new_target_is_a_new_experiment(tmp_path, capsys):
    base = ["--config", str(ROOT / "configs/experiment.yaml"), "--results", str(tmp_path)]
    assert main([*base, "status", "--ttft-ms", "800"]) == 0
    out = capsys.readouterr().out
    assert "-ttft800" in out and "not started" in out
    main([*base, "status", "--ttft-ms", "500"])
    assert "-ttft" not in capsys.readouterr().out


def test_histogram_count_is_never_too_high():
    text = "".join(f'm_bucket{{engine="{e}",le="{le}"}} {n}\n' for e in (0, 1)
                   for le, n in (("0.5", 5), ("1.0", 8), ("2.5", 9), ("+Inf", 10)))
    assert count_slower(text, "m", 1.0) == 4
    assert count_slower(text, "m", 0.8) == 4      # rounds up to the 1.0 edge
    assert count_slower(text, "m", 60) == 0
    assert count_slower("", "m", 1.0) == 0


def test_hopeless_run_stops_early_but_explain_runs_do_not(managed):
    cfg, tmp = managed
    cfg["slo"]["ttft_p99_ms"] = 500
    with Server(cfg, tmp / "server.log") as server:
        runner = Runner(cfg, VllmBench(cfg, server, {}), tmp / "res", tmp / "wl", quiet)
        # 120/s offered to a 100/s worker: the queue passes 500 ms about half-way.
        s = runner.run(Spec("B", "w0", 120.0, 600))
        assert not s["passed"] and s["reasons"] == ["ttft_p99"]
        full = runner.run(Spec("B", "w0", 120.0, 600, full=True))
        assert not full["passed"] and full["ttft_p99_ms"] > 500
        # The abandoned work of the stopped run must not leak into the next one.
        assert runner.run(Spec("B", "w0", 50.0, 200))["passed"]


def test_shortcuts_start_near_the_baseline(small):
    cfg, tmp = small
    lines = []
    runner = Runner(cfg, SimBackend(), tmp / "res", tmp / "wl", lines.append)
    base = search_one(cfg, runner, tmp / "res", "baseline", "w0").capacity_rps
    for w in ("B", "C"):
        lines.clear()
        assert search_one(cfg, runner, tmp / "res", w, "w0").status == "ok"
        assert not any("-n200-" in x for x in lines)   # no short runs
    assert base


def _lose_connections(times, error="aiohttp.client_exceptions.ServerDisconnectedError: x"):
    """A backend whose first `times` runs each lose one request."""
    class Dropping(SimBackend):
        calls = 0

        def execute(self, spec, path):
            raw, server = super().execute(spec, path)
            self.calls += 1
            if self.calls <= times:
                raw = {**raw, "failed": 1, "ok": [False, *raw["ok"][1:]],
                       "error_samples": [error]}
            return raw, server
    return Dropping()


def test_dropped_connection_is_retried_and_the_broken_file_kept(small):
    cfg, tmp = small
    root = tmp / "wl"
    backend, spec = _lose_connections(1), Spec("baseline", "w0", 0.5, 300)
    first = Runner(cfg, backend, tmp / "r", root, log=quiet).run(spec)
    assert first["passed"] and backend.calls == 2
    files = sorted(p.name for p in (tmp / "r").rglob("*.json.gz"))
    assert files == [f"{spec.key}-retry1.json.gz", f"{spec.key}.json.gz"]
    again = Runner(cfg, backend, tmp / "r", root, log=quiet).run(spec)
    assert again["passed"] and backend.calls == 2  # both files reused


def test_connections_that_keep_dropping_stop_the_search(small):
    cfg, tmp = small
    root = tmp / "wl"
    with pytest.raises(RunError, match="lost connections"):
        Runner(cfg, _lose_connections(99), tmp / "r", root, log=quiet).run(
            Spec("baseline", "w0", 0.5, 300))


def test_errors_from_the_server_still_count_as_a_failure(small):
    cfg, tmp = small
    root = tmp / "wl"
    backend = _lose_connections(1, error="Service Unavailable")
    s = Runner(cfg, backend, tmp / "r", root, log=quiet).run(
        Spec("baseline", "w0", 0.5, 300))
    assert s["reasons"] == ["failed_requests"] and backend.calls == 1
