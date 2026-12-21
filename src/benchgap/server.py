"""Start or connect to an inference server, and observe it while a test runs."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import psutil


class ServerError(RuntimeError):
    pass


def vllm_command() -> list[str]:
    """The vllm executable: $BENCHGAP_VLLM_BIN, next to this Python, or on PATH."""
    if env := os.environ.get("BENCHGAP_VLLM_BIN"):
        return shlex.split(env)
    beside = Path(sys.executable).with_name("vllm")
    if beside.exists():
        return [str(beside)]
    if found := shutil.which("vllm"):
        return [found]
    raise ServerError("vllm not found; install it or set BENCHGAP_VLLM_BIN")


def gpu_info() -> list[dict[str, str]]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    keys = ("name", "memory", "driver")
    return [dict(zip(keys, (x.strip() for x in line.split(",")))) for line in
            out.strip().splitlines()]


def preflight(scfg: dict[str, Any]) -> dict[str, Any]:
    """Refuse to run on the wrong GPU or vLLM version. Returns facts to store with results."""
    info: dict[str, Any] = {"cpus": os.cpu_count(), "python": sys.version.split()[0],
                            "gpus": gpu_info()}
    if scfg["mode"] == "managed":
        want = scfg.get("expected_gpu")
        names = [g["name"] for g in info["gpus"]]
        # Whole-word match, so "L4" does not accept an "L40S".
        if want and (len(names) != 1 or not re.search(rf"\b{re.escape(want)}\b", names[0])):
            raise ServerError(f"expected one {want} GPU, found {names or 'none'}")
        # Other lines, such as warnings, can surround the version.
        out = subprocess.run([*vllm_command(), "--version"], capture_output=True, text=True)
        found = re.findall(r"\d+\.\d+\.\d+\S*", out.stdout)
        info["vllm"] = found[-1] if found else "unknown"
        if scfg.get("version") and info["vllm"].split("+")[0] != scfg["version"]:
            raise ServerError(f"expected vLLM {scfg['version']}, found {info['vllm']}")
    return info


def parse_prometheus(text: str) -> dict[str, float]:
    """Sum every sample by metric name, ignoring labels."""
    totals: dict[str, float] = defaultdict(float)
    for line in text.splitlines():
        m = re.match(r"([A-Za-z_:][\w:]*)(?:\{.*\})?\s+(\S+)", line)
        if m and not line.startswith("#"):
            try:
                totals[m[1]] += float(m[2])
            except ValueError:
                pass
    return dict(totals)


def count_slower(text: str, metric: str, seconds: float) -> float:
    """Observations in a Prometheus histogram that are certainly above `seconds`.

    Uses the first bucket edge at or above it, so the answer is never too high.
    """
    buckets: dict[float, float] = defaultdict(float)
    for m in re.finditer(rf'^{re.escape(metric)}_bucket\{{(.*)\}}\s+(\S+)', text, re.M):
        if le := re.search(r'\ble="([^"]+)"', m[1]):
            buckets[float(le[1])] += float(m[2])
    if not buckets:
        return 0.0
    edge = min(x for x in buckets if x >= seconds)
    return buckets[max(buckets)] - buckets[edge]


class Server:
    """A vLLM process we own ('managed') or any OpenAI-compatible URL ('external')."""

    def __init__(self, cfg: dict[str, Any], log_path: Path | None = None):
        self.cfg, self.s, self.model = cfg, cfg["server"], cfg["model"]
        self.managed = self.s["mode"] == "managed"
        self.base_url = (f"http://{self.s['host']}:{self.s['port']}" if self.managed
                         else self.s["base_url"].rstrip("/"))
        self.log_path = log_path or Path("vllm_server.log")
        self.proc: subprocess.Popen | None = None

    def command(self) -> list[str]:
        s, m = self.s, self.model
        cmd = [*vllm_command(), "serve", m["name"], "--host", s["host"],
               "--port", str(s["port"]), "--dtype", m["dtype"],
               "--max-model-len", str(s["max_model_len"]),
               "--gpu-memory-utilization", str(s["gpu_memory_utilization"]),
               "--block-size", str(s["block_size"]), "--enable-prefix-caching",
               "--seed", "0"]
        if m.get("revision"):
            cmd += ["--revision", m["revision"], "--tokenizer-revision", m["revision"]]
        return cmd + [str(a) for a in s.get("extra_args") or []]

    def _request(self, path: str, method: str = "GET", timeout: float = 10) -> str:
        req = urllib.request.Request(self.base_url + path, method=method)
        if key := os.environ.get("OPENAI_API_KEY"):
            req.add_header("Authorization", f"Bearer {key}")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()

    def healthy(self) -> bool:
        try:
            self._request("/health" if self.managed else "/v1/models")
            return True
        except (urllib.error.URLError, OSError):
            return False

    def start(self) -> None:
        if not self.managed:
            if not self.healthy():
                raise ServerError(f"{self.base_url} is not reachable")
            return
        if self.healthy():
            raise ServerError(f"something is already running at {self.base_url}; stop it first")
        # Dev mode adds /reset_prefix_cache. It is safe only because we bind to localhost.
        # vLLM closes idle connections after 5 s, but its load tester reuses them for 60 s.
        # A request sent just as one closes is lost, so let the client close them instead.
        env = {**os.environ, "VLLM_SERVER_DEV_MODE": "1", "PYTHONHASHSEED": "0",
               "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": "300"}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as log:
            self.proc = subprocess.Popen(self.command(), stdout=log, stderr=log, env=env,
                                         start_new_session=True)
        print(f"Starting vLLM with {self.model['name']}. The first start in a session downloads "
              f"the model and can take 10 minutes or more.\nFull log: {self.log_path}", flush=True)
        began = last_note = time.time()
        deadline = began + self.s["startup_timeout_s"]
        while not self.healthy():
            if time.time() - last_note >= 30:
                last_note = time.time()
                lines = self.log_path.read_text(errors="replace").split("\n")
                latest = next((x.split("\r")[-1].strip() for x in reversed(lines) if x.strip()), "")
                print(f"  still starting, {last_note - began:.0f} s: {latest[:150]}", flush=True)
            if self.proc.poll() is not None or time.time() > deadline:
                why = "exited" if self.proc.poll() is not None else "did not become ready"
                self.stop()
                raise ServerError(f"vLLM {why}; last log lines:\n" + "\n".join(
                    self.log_path.read_text(errors="replace").splitlines()[-25:]))
            time.sleep(2)
        print(f"vLLM is ready after {time.time() - began:.0f} s.", flush=True)

    def stop(self) -> None:
        if self.proc is None:
            return
        # vLLM has worker processes; stop only the ones this object started.
        try:
            parent = psutil.Process(self.proc.pid)
            procs = [*parent.children(recursive=True), parent]
        except psutil.NoSuchProcess:
            procs = []
        for p in procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        for p in psutil.wait_procs(procs, timeout=20)[1]:
            p.kill()
        self.proc.wait()
        self.proc = None

    def __enter__(self) -> "Server":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def metrics(self) -> dict[str, float]:
        if not self.s.get("metrics_path"):
            return {}
        try:
            return parse_prometheus(self._request(self.s["metrics_path"], timeout=5))
        except (urllib.error.URLError, OSError):
            return {}

    def slow_first_tokens(self, seconds: float) -> float:
        """How many requests, since the server started, waited longer than `seconds`."""
        if not self.s.get("metrics_path"):
            return 0.0
        try:
            text = self._request(self.s["metrics_path"], timeout=5)
        except (urllib.error.URLError, OSError):
            return 0.0
        return count_slower(text, "vllm:time_to_first_token_seconds", seconds)

    def wait_idle(self, timeout: float = 300) -> None:
        """Wait until work left by a previous (possibly killed) run has drained."""
        deadline = time.time() + timeout
        while True:
            m = self.metrics()
            if m.get("vllm:num_requests_running", 0) + m.get("vllm:num_requests_waiting", 0) == 0:
                return
            if time.time() > deadline:
                raise ServerError("server still busy; cannot start a clean run")
            time.sleep(1)

    def reset_cache(self) -> bool:
        """Empty the prefix cache. False if this server has no way to do it."""
        if not self.s.get("reset_path"):
            return False
        for _ in range(30):
            body = self._request(self.s["reset_path"], method="POST")
            # vLLM answers 200 with success=false while blocks are still in use.
            try:
                success = json.loads(body).get("success", True)
            except (ValueError, AttributeError):
                success = True
            if success:
                return True
            time.sleep(1)
        raise ServerError("the prefix cache could not be reset")


class Monitor:
    """Samples server gauges and CPU once a second during a run."""

    def __init__(self, server: Server, client_pid: int, interval: float = 1.0):
        self.server, self.interval = server, interval
        self.client = psutil.Process(client_pid)
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _client_cpu(self) -> float:
        try:
            return self.client.cpu_percent()
        except psutil.Error:
            return 0.0

    def _loop(self) -> None:
        psutil.cpu_percent()
        self._client_cpu()
        while not self._stop.wait(self.interval):
            m = self.server.metrics()
            self.samples.append({
                "t": time.perf_counter(),
                "waiting": m.get("vllm:num_requests_waiting", 0.0),
                "running": m.get("vllm:num_requests_running", 0.0),
                "kv_usage": m.get("vllm:kv_cache_usage_perc", 0.0),
                "cpu": psutil.cpu_percent(),
                "client_cpu": self._client_cpu(),
            })

    def start(self) -> None:
        self.before = self.server.metrics()
        self._thread.start()

    def finish(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join()
        after = self.server.metrics()

        def delta(name: str) -> float | None:
            if name not in after:
                return None
            return after[name] - self.before.get(name, 0.0)

        def ratio(a: float | None, b: float | None, scale: float = 1.0) -> float | None:
            return a / b * scale if a is not None and b else None

        # Client start-up (imports, building prompts) uses a full core but is not the test.
        busy = [s for s in self.samples if s["waiting"] + s["running"] > 0]
        busy = busy or self.samples[len(self.samples) // 2:]

        def stat(key: str, fn) -> float | None:
            return float(fn([s[key] for s in busy])) if busy else None

        def p95(x: list[float]) -> float:
            return sorted(x)[int(0.95 * (len(x) - 1))]

        have = bool(after)
        return {
            "prefix_cache_hit_rate": ratio(delta("vllm:prefix_cache_hits_total"),
                                           delta("vllm:prefix_cache_queries_total")),
            "queue_time_mean_ms": ratio(delta("vllm:request_queue_time_seconds_sum"),
                                        delta("vllm:request_queue_time_seconds_count"), 1000),
            "preemptions": delta("vllm:num_preemptions_total"),
            "peak_waiting": stat("waiting", max) if have else None,
            "peak_running": stat("running", max) if have else None,
            "peak_kv_usage": stat("kv_usage", max) if have else None,
            "cpu_p95": stat("cpu", p95),
            "client_cpu_p95": stat("client_cpu", p95),
            "timeline": self.samples,
        }
