import numpy as np
import pytest

from benchgap.metrics import slim, summarise
from benchgap.mock_server import known_limit
from benchgap.search import find_capacity
from benchgap.simulator import ToyServer, simulate
from benchgap.workloads import Workload


def fake(limit, calls=None):
    def run(load, rep, coarse):
        if calls is not None:
            calls.append((load, rep, coarse))
        return {"passed": load <= limit, "achieved_rate": load * 0.9}
    return run


@pytest.mark.parametrize("limit", [0.07, 0.9, 1.0, 7.3, 101.0])
@pytest.mark.parametrize("start", [0.5, 4.0])
def test_finds_limit_within_tolerance(limit, start):
    r = find_capacity(fake(limit), start, min_load=0.02, max_load=256)
    assert r.status == "ok"
    assert limit / 1.0501 <= r.capacity_rps <= limit < r.first_fail


@pytest.mark.parametrize("limit", [1, 2, 3, 17, 90])
def test_integer_search(limit):
    r = find_capacity(fake(limit), 8, min_load=1, max_load=400, integer=True)
    assert r.limit <= limit and (limit - r.limit <= 1 or limit / r.limit <= 1.05)
    assert r.capacity_rps == pytest.approx(r.limit * 0.9)


def test_misleading_short_runs_do_not_change_the_answer():
    def run(load, rep, coarse):
        return {"passed": load <= (40 if coarse else 5), "achieved_rate": load}
    r = find_capacity(run, 1, min_load=0.02, max_load=256)
    assert 5 / 1.0501 <= r.capacity_rps <= 5


def test_lucky_pass_is_stepped_down():
    # 10 passes once, then fails when repeated; 9 and below always pass.
    def run(load, rep, coarse):
        return {"passed": load <= 9 or (load <= 10 and rep == 0), "achieved_rate": load}
    r = find_capacity(run, 4, min_load=0.02, max_load=256)
    assert r.capacity_rps <= 9 and r.status == "ok"
    assert sum(x["passed"] for x in r.repeats) >= 2


def test_search_bounds():
    assert find_capacity(fake(1e9), 1, min_load=0.02, max_load=64).status == "at_max_load"
    r = find_capacity(fake(0), 1, min_load=0.02, max_load=64)
    assert r.status == "below_min_load" and r.capacity_rps is None


def test_same_load_never_runs_twice():
    calls = []
    find_capacity(fake(7.3, calls), 1, min_load=0.02, max_load=256)
    assert len(calls) == len(set(calls))


def test_toy_server_limit_is_recovered():
    n, rate = 2000, 20.0
    w = Workload(np.arange(n, dtype=float), np.full(n, 10), np.full(n, 1),
                 [[k] for k in range(n)])
    toy = ToyServer(slots=10**4, prefill_tps=1e12, overhead_s=1 / rate, itl_s=0)

    def run(load, rep, coarse):
        raw, _ = simulate(w, toy, rate=load)
        return summarise(raw, target_ms=500, load=load)
    got = find_capacity(run, 3, min_load=0.02, max_load=256).capacity_rps
    assert got == pytest.approx(known_limit(rate, n, 0.5), rel=0.05)


def raw(ttft, start=None, lat=None, failed=0):
    n = len(ttft)
    return {"duration": float(n), "completed": n, "failed": failed, "ok": [True] * n,
            "start_times": list(range(n)) if start is None else start, "ttfts": list(ttft),
            "latencies": lat or [t + 1 for t in ttft], "output_lens": [11] * n}


def test_pass_fail_reasons():
    ok = [0.1] * 2000
    assert summarise(raw(ok), target_ms=500, load=1)["passed"]
    assert summarise(raw([0.1] * 1900 + [2] * 100), target_ms=500, load=1)["reasons"] == [
        "ttft_p99", "queue_growing"]
    assert "failed_requests" in summarise(raw(ok, failed=1), target_ms=500, load=1)["reasons"]
    assert summarise({"timeout": True}, target_ms=500, load=1)["reasons"] == ["timeout"]


def test_late_queue_growth_fails_even_when_p99_passes():
    s = summarise(raw([0.1] * 1985 + [3.0] * 15), target_ms=500, load=1)
    assert s["ttft_p99_ms"] < 500 and s["reasons"] == ["queue_growing"]


def test_closed_loop_drops_warmup_and_measures_rate():
    users, n = 10, 1000
    start = [0.0] * users + [1 + k * 0.5 for k in range(n - users)]
    s = summarise(raw([5.0] * users + [0.1] * (n - users), start), target_ms=500, load=users,
                  users=users)
    assert s["passed"] and s["achieved_rate"] == pytest.approx(2.0)


def test_slow_client_is_flagged():
    sched = np.arange(1000.0)
    late = sched + np.linspace(0, 3, 1000) + 50
    s = summarise(raw([0.1] * 1000, late.tolist()), target_ms=500, load=1, scheduled=sched)
    assert s["warnings"] == ["client_lag"]


def test_slim_counts_requests_without_tokens_as_failed():
    r = {"duration": 1, "completed": 1, "failed": 0, "ttfts": [0.1, 0.0], "errors": ["", ""],
         "start_times": [0, 1], "latencies": [1, 0], "input_lens": [1, 1],
         "output_lens": [2, 0], "itls": [[0.02], []], "generated_texts": ["x", ""]}
    s = slim(r)
    assert s["failed"] == 1 and "generated_texts" not in s and s["itl_ms"]["p99"] == 20
