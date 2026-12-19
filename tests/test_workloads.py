import numpy as np
import pytest

from benchgap import workloads as wl
from benchgap.checks import CheckError, check_all, ideal_hit_rate
from benchgap.config import ConfigError, fingerprint, load_config
from benchgap.trace import burst_stats, load_trace, normalise, select_windows

from conftest import ROOT, make_window


def built(cfg, window):
    return wl.build(window, cfg["prefix"], cfg["seed"])


def test_all_checks_pass_and_each_run_changes_one_thing(cfg, window):
    hit = check_all(built(cfg, window), 4096, 16)
    assert hit["D"] == 0 and hit["E"] > 0.8


def test_same_seed_gives_identical_files(cfg, window, tmp_path):
    a = wl.write(built(cfg, window)["baseline"], tmp_path / "a.jsonl")
    b = wl.write(built(cfg, window)["baseline"], tmp_path / "b.jsonl")
    assert a == b
    cfg["seed"] += 1
    assert wl.write(built(cfg, window)["baseline"], tmp_path / "c.jsonl") != a


def test_round_trip(cfg, window, tmp_path):
    w = built(cfg, window)["baseline"]
    wl.write(w, tmp_path / "a.jsonl")
    r = wl.read(tmp_path / "a.jsonl")
    assert r.hash_ids == w.hash_ids and np.allclose(r.timestamps, w.timestamps, atol=1e-6)


def test_too_few_prefix_ids_is_caught(cfg, window):
    files = built(cfg, window)
    files["D"].hash_ids[7] = files["D"].hash_ids[7][:-1]
    with pytest.raises(CheckError, match="prefix ids"):
        check_all(files, 4096, 16)


def test_changing_a_second_thing_is_caught(cfg, window):
    files = built(cfg, window)
    files["D"].timestamps = files["B"].timestamps
    with pytest.raises(CheckError, match="only one thing"):
        check_all(files, 4096, 16)


def test_average_length_mismatch_is_caught(cfg, window):
    files = built(cfg, window)
    files["A"].output_lengths = files["A"].output_lengths + 20
    with pytest.raises(CheckError, match="average output"):
        check_all(files, 4096, 16)


def test_hit_rate_counts_full_cache_blocks_only():
    w = wl.Workload(np.arange(2.0), np.array([100, 100]), np.array([1, 1]),
                    [list(range(7)), list(range(7))])
    assert ideal_hit_rate(w, 16, 64) == 64 / 200
    assert ideal_hit_rate(w, 16, 16) == 96 / 200


def test_hit_rate_always_leaves_a_token_to_compute():
    w = wl.Workload(np.arange(2.0), np.array([64, 64]), np.array([1, 1]), [[0, 1, 2, 3]] * 2)
    assert ideal_hit_rate(w, 16, 64) == 0


def test_burstiness_ignores_time_scale():
    ts = make_window().timestamps
    assert burst_stats(ts) == pytest.approx(burst_stats(ts * 37))
    assert normalise(ts * 37)[-1] == pytest.approx(len(ts) - 1)


def test_windows_do_not_overlap(cfg):
    rng = np.random.default_rng(1)
    n = 12000
    t = {**cfg["trace"], "num_requests": 1000}
    ws = select_windows(np.cumsum(rng.gamma(0.5, 10, n)), np.full(n, 500), np.full(n, 100), t)
    assert [w.name for w in ws] == ["w0", "w1", "w2", "bursty"]
    starts = sorted(w.start_index for w in ws)
    assert min(np.diff(starts)) >= 1000
    assert ws[-1].burstiness > ws[0].burstiness


def test_trace_filters(cfg, tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type\n"
                 "1,m,10,5,15,Conversation log\n2,m,10,0,10,Conversation log\n"
                 "3,m,10,5,15,API log\n4,m,4000,500,4500,Conversation log\n")
    ts, i, o = load_trace({**cfg["trace"], "path": p})
    assert ts.tolist() == [1.0] and i.tolist() == [10] and o.tolist() == [5]


def test_fingerprint_tracks_only_what_matters(cfg):
    before = fingerprint(cfg)
    cfg["server"]["port"], cfg["search"]["max_rate"] = 9999, 1
    cfg["report"]["gpu_hourly_usd"] = 5
    assert fingerprint(cfg) == before
    cfg["model"]["dtype"] = "float16"
    assert fingerprint(cfg) != before


def test_incomplete_config_is_rejected(tmp_path):
    (tmp_path / "c.yaml").write_text("seed: 1\n")
    with pytest.raises(ConfigError, match="missing"):
        load_config(tmp_path / "c.yaml")
    assert load_config(ROOT / "configs/external.yaml")["server"]["mode"] == "external"
