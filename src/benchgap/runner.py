"""Execute one load test and store its raw result exactly once."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import tempfile
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from . import metrics
from .config import fingerprint
from .server import Monitor, Server, ServerError, vllm_command
from .simulator import ToyServer, simulate
from .trace import sha256_file
from .workloads import CLOSED_LOOP, Workload, read, workload_path


MAX_RETRIES = 2  # extra attempts when a run only lost a connection


class RunError(RuntimeError):
    """The test itself broke. This is never treated as 'the server is too slow'."""


class Pause(Exception):
    """The --max-runs limit was reached. Everything so far is saved."""


@dataclass(frozen=True)
class Spec:
    workload: str
    window: str
    load: float        # requests/s, or number of users for closed-loop workloads
    num_requests: int
    rep: int = 0
    full: bool = False  # never stop early; used when the slow run itself is of interest

    @property
    def closed(self) -> bool:
        return self.workload in CLOSED_LOOP

    @property
    def key(self) -> str:
        unit = "users" if self.closed else "rps"
        return f"{unit}{self.load:g}-n{self.num_requests}-r{self.rep}{'-full' if self.full else ''}"


class Backend(Protocol):
    synthetic: bool
    env: dict[str, Any]

    def execute(self, spec: Spec, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return (raw result, server metrics)."""


class SimBackend:
    """In-process toy server. Every result it makes is marked synthetic."""

    synthetic = True

    def __init__(self, toy: ToyServer | None = None, noise: float = 0.02):
        self.toy, self.noise = toy or ToyServer(), noise
        self.env = {"simulator": asdict(self.toy)}
        self._files: dict[Path, Workload] = {}

    def execute(self, spec: Spec, path: Path):
        w = self._files.setdefault(path, read(path))
        return simulate(w, self.toy, noise=self.noise, num=spec.num_requests,
                        seed=zlib.crc32(f"{spec.workload}{spec.window}{spec.key}".encode()),
                        **({"users": int(spec.load)} if spec.closed else {"rate": spec.load}))


class VllmBench:
    """Drives a real HTTP server with `vllm bench serve`."""

    def __init__(self, cfg: dict[str, Any], server: Server, env: dict[str, Any],
                 synthetic: bool = False):
        self.cfg, self.server, self.env, self.synthetic = cfg, server, env, synthetic

    def command(self, spec: Spec, path: Path, out: Path) -> list[str]:
        m = self.cfg["model"]
        cmd = [
            *vllm_command(), "bench", "serve", "--backend", "openai",
            "--base-url", self.server.base_url, "--endpoint", "/v1/completions",
            "--model", m["name"],
            "--dataset-name", "timed_trace", "--dataset-path", str(path),
            "--timed-trace-chunk-hash-size", str(self.cfg["prefix"]["block_tokens"]),
            "--num-prompts", str(spec.num_requests),  # the default would cut the trace short
            "--temperature", "0", "--seed", "0", "--disable-tqdm",
            "--ready-check-timeout-sec", "60",
            "--save-result", "--save-detailed",
            "--result-dir", str(out.parent), "--result-filename", out.name,
        ]
        if spec.closed:
            # Ignore the trace's timing; a new request starts when one finishes.
            return cmd + ["--no-self-timed", "--request-rate", "inf",
                          "--max-concurrency", str(int(spec.load))]
        # The trace averages 1 request/s, so dividing time by the rate gives the rate.
        return cmd + ["--timed-trace-sec-multiplier", repr(1 / spec.load)]

    def timeout(self, spec: Spec) -> float:
        limit = self.cfg["search"]["run_timeout_s"]
        # A slow arrival rate needs a long run; that alone is not a failure.
        return limit if spec.closed else max(limit, 1.5 * spec.num_requests / spec.load + 600)

    @property
    def target_s(self) -> float:
        return self.cfg["slo"]["ttft_p99_ms"] / 1000

    def _wait(self, proc: subprocess.Popen, spec: Spec, slow_before: float) -> tuple[int, bool]:
        """Wait for the client. Returns (exit code, stopped early).

        Once more than 1% of ALL requests have missed the target, p99 must fail
        whatever happens next, so the rest of the run would only cost GPU time.
        """
        # Allow for the client's warm-up request and the rounds dropped in closed loop.
        allowed = 0.01 * spec.num_requests + 2 + (2 * spec.load if spec.closed else 0)
        deadline = time.time() + self.timeout(spec)
        while True:
            try:
                return proc.wait(5), False
            except subprocess.TimeoutExpired:
                if time.time() > deadline:
                    raise
            if not spec.full and (self.server.slow_first_tokens(self.target_s) - slow_before
                                  > allowed):
                return 0, True

    def execute(self, spec: Spec, path: Path):
        if not self.server.healthy():
            if not self.server.managed:
                raise RunError(f"{self.server.base_url} is not reachable")
            self.server.stop()
            self.server.start()
        self.server.wait_idle()
        was_reset = self.server.reset_cache()
        slow_before = self.server.slow_first_tokens(self.target_s)
        # vLLM derives prompt text from Python's hash(). Seed 0 repeats the same text.
        # Without a cache reset, fresh text stops one run from warming the next.
        hash_seed = 0 if was_reset else zlib.crc32(f"{spec}{time.time()}".encode())
        env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            with open(Path(tmp) / "log.txt", "w+") as log:
                proc = subprocess.Popen(self.command(spec, path, out), stdout=log,
                                        stderr=subprocess.STDOUT, env=env)
                monitor = Monitor(self.server, proc.pid)
                monitor.start()
                timed_out = False
                try:
                    code, stopped = self._wait(proc, spec, slow_before)
                except subprocess.TimeoutExpired:
                    timed_out, code, stopped = True, 0, False
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                    seen = monitor.finish()
                log.seek(0)
                tail = log.read()[-3000:]
            seen["cache_reset"] = was_reset
            if stopped:
                return {"stopped_early": True}, seen
            if timed_out:
                return {"timeout": True}, seen
            if code or not out.exists():
                raise RunError(f"vllm bench failed (exit {code}) for {spec}:\n{tail}")
            raw = metrics.slim(json.loads(out.read_text()))
        if not self.server.healthy():
            raise RunError(f"the server died during {spec}; see {self.server.log_path}")
        return raw, seen


class Runner:
    """Skips finished runs, so an interrupted session continues where it stopped."""

    def __init__(self, cfg: dict[str, Any], backend: Backend, results: str | Path,
                 workloads: str | Path, log: Callable[[str], None] = print,
                 max_runs: int | None = None):
        self.max_runs, self.new_runs = max_runs, 0
        self.cfg, self.backend, self.log = cfg, backend, log
        self.workloads = Path(workloads)
        self.raw_dir = Path(results) / "raw" / cfg["experiment"]
        self.fingerprint = fingerprint(cfg)
        self._shas: dict[Path, str] = {}

    def _sha(self, path: Path) -> str:
        if path not in self._shas:
            self._shas[path] = sha256_file(path)
        return self._shas[path]

    def run(self, spec: Spec) -> dict[str, Any]:
        """Run one load test, or reuse it. Repeats a test that only lost a connection.

        The broken file is kept, and the new attempt is saved next to it.
        """
        for attempt in range(MAX_RETRIES + 1):
            summary = self._run_once(spec, f"{spec.key}{f'-retry{attempt}' if attempt else ''}")
            if not summary["connection_dropped"]:
                return summary
            self.log("    A dropped connection, not a slow server. This test does not count.")
        raise RunError(f"{spec.workload}/{spec.window} {spec.key} lost connections "
                       f"{MAX_RETRIES + 1} times. Look at the vLLM log before going on.")

    def _run_once(self, spec: Spec, name: str) -> dict[str, Any]:
        path = workload_path(self.workloads, spec.window, spec.workload)
        if not path.exists():
            raise RunError(f"{path} is missing; run `benchgap build` first")
        file = self.raw_dir / spec.workload / spec.window / f"{name}.json.gz"
        identity = {"fingerprint": self.fingerprint, "workload_sha256": self._sha(path),
                    "synthetic": self.backend.synthetic}
        if file.exists():
            record = load_record(file)
            if {k: record["meta"][k] for k in identity} != identity:
                raise RunError(f"{file} was made with different settings. Change 'experiment' "
                               "in the config instead of mixing results.")
            cached = True
        else:
            if self.max_runs is not None and self.new_runs >= self.max_runs:
                raise Pause
            if not self.backend.synthetic:
                about = ("" if spec.closed else
                         f", at least {spec.num_requests / spec.load / 60:.0f} min")
                self.log(f"  {time.strftime('%H:%M')} running {spec.workload}/{spec.window} "
                         f"{name}: {spec.num_requests} requests{about} ...")
            raw, server = self.backend.execute(spec, path)
            self.new_runs += 1
            record = {"meta": {**identity, "spec": asdict(spec), "env": self.backend.env,
                               "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                               }, "raw": raw, "server": server}
            save_record(file, record)
            cached = False
        summary = summarise_record(record, self.cfg, read(path).timestamps)
        verdict = "pass" if summary["passed"] else "FAIL " + ",".join(summary["reasons"])
        warn = f"  warning: {','.join(summary['warnings'])}" if summary["warnings"] else ""
        if record["raw"].get("stopped_early"):
            self.log(f"  {spec.workload}/{spec.window} {name}: FAIL, stopped early because "
                     f"p99 can no longer pass{' (cached)' if cached else ''}")
            return summary
        self.log(f"  {spec.workload}/{spec.window} {name}: "
                 f"p99 TTFT {summary.get('ttft_p99_ms', float('nan')):.0f} ms, "
                 f"{summary['achieved_rate']:.2f} req/s  {verdict}"
                 f"{' (cached)' if cached else ''}{warn}")
        return summary


def save_record(file: Path, record: dict[str, Any]) -> None:
    """Write via a temporary name so a disconnect cannot leave half a file."""
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_name(file.name + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(record, f, separators=(",", ":"))
    tmp.replace(file)


def load_record(file: Path) -> dict[str, Any]:
    with gzip.open(file, "rt") as f:
        return json.load(f)


def summarise_record(record: dict[str, Any], cfg: dict[str, Any],
                     timestamps=None) -> dict[str, Any]:
    spec = Spec(**record["meta"]["spec"])
    scheduled = None
    if timestamps is not None and not spec.closed:
        scheduled = timestamps[:spec.num_requests] / spec.load
    s = metrics.summarise(record["raw"], target_ms=cfg["slo"]["ttft_p99_ms"], load=spec.load,
                          users=int(spec.load) if spec.closed else None, scheduled=scheduled)
    server = {k: v for k, v in record["server"].items() if k != "timeline"}
    if (server.get("client_cpu_p95") or 0) > 90:
        s["warnings"] = [*s["warnings"], "client_cpu"]
    s["connection_dropped"] = metrics.connection_dropped(record["raw"], s["reasons"])
    return {**s, **server, "rep": spec.rep, "num_requests": spec.num_requests,
            "full": spec.full, "stopped_early": bool(record["raw"].get("stopped_early"))}


__all__ = ["Pause", "Runner", "RunError", "ServerError", "SimBackend", "Spec", "VllmBench",
           "load_record", "summarise_record"]
