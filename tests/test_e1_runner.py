"""The E1 runner behind `python -m prefixadv.experiments experiments/configs/e1.yaml --run`: slice
loading, capacities as multiples of a slice's peak, the run mapping, and the PrefixSim series
(against fake binaries)."""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from reference import RefFIFO, RefLRU
from test_lcp import _write
from test_prefixsim_io import calls, flag, write_fake_bin

from prefixadv import experiments, trace_io
from prefixadv.analysis import e1
from prefixadv.analysis.concurrency import suggest_capacity
from prefixadv.policies import base
from prefixadv.policies.base import register

register("t_runner_lru")(RefLRU)
register("t_runner_fifo")(RefFIFO)

KEYS = {"experiment", "trace", "policy", "capacity", "compute_saving", "hit_ratio", "reuse", "source",
        "cost_model", "multiple"}
READ_TRACE = {"tick_seconds": 0.001, "intern": True, "ticks_per_token": 30, "base": 1}
# lines 4 and 5 use blocks the first three never touch
LINES = [
    {"timestamp": 0.0, "hash_ids": [11, 12], "output_length": 2},
    {"timestamp": 0.01, "hash_ids": [11, 13], "output_length": 2},
    {"timestamp": 0.02, "hash_ids": [11, 12, 14], "output_length": 2},
    {"timestamp": 0.03, "hash_ids": [21, 22], "output_length": 2},
    {"timestamp": 0.04, "hash_ids": [23], "output_length": 2},
]


def write_jsonl(path: Path, lines: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def tiny(tmp_path: Path) -> Path:
    return write_jsonl(tmp_path / "traces" / "tiny.jsonl", LINES)


def peak_of_first(tmp_path: Path, n: int) -> int:
    _, seq = trace_io.read_trace(write_jsonl(tmp_path / "peak" / "head.jsonl", LINES[:n]),
                                 **READ_TRACE)
    return suggest_capacity(seq)


def run_mapping(trace: Path, **extra: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "slices": [{"name": "tiny", "path": str(trace), "requests": 3}],
        "multiples": [0.5, 1, 2],
        "read_trace": dict(READ_TRACE),
        "policies": ["t_runner_lru"],
    }
    run.update(extra)
    return run


def config(tmp_path: Path, run: dict[str, Any]) -> experiments.Config:
    return experiments.Config("E1", tmp_path / "out" / "e1.jsonl", [], run=run)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- capacities and PrefixSim rows ----------------------------------------------------------


def test_capacities_are_rounded_multiples_of_the_peak() -> None:
    assert e1.capacities(100, [0.5, 1, 2, 4]) == [50, 100, 200, 400]
    assert e1.capacities(10, [0.04, 0.26]) == [1, 3]
    assert e1.capacities(3, [8, 1]) == [24, 3]


RESULT = {"algo": "lru", "cache_size": 64, "cost_model": "uniform", "compute_saving_ratio": 0.25,
          "block_hit_ratio": 0.5, "n_unexpected_eviction": 0, "n_req_skipped": 3}


def test_prefixsim_row() -> None:
    row = e1.prefixsim_row("tiny[:3]", RESULT)
    assert row == {"experiment": "E1", "trace": "tiny[:3]", "policy": "lru (PrefixSim)",
                   "capacity": 64, "compute_saving": 0.25, "hit_ratio": 0.5,
                   "source": "prefixsim", "cost_model": "uniform"}
    assert type(row["capacity"]) is int and type(row["compute_saving"]) is float


def test_prefixsim_row_rejects_unexpected_evictions() -> None:
    with pytest.raises(ValueError, match="n_unexpected_eviction"):
        e1.prefixsim_row("tiny[:3]", {**RESULT, "n_unexpected_eviction": 2})


# --- load_slice -----------------------------------------------------------------------------


def test_load_slice_jsonl_takes_the_first_requests(tmp_path: Path) -> None:
    trace = tiny(tmp_path)
    before = sorted(os.listdir(trace.parent))
    uni, seq = e1.load_slice(trace, 3, **READ_TRACE)
    assert len(seq) == 3
    assert [r.start for r in seq] == [0, 10, 20]
    assert [r.end - r.start for r in seq] == [61, 61, 61]
    assert set(uni.parent) == {b for r in seq for b in r.blocks}
    assert sorted(os.listdir(trace.parent)) == before


def test_load_slice_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    trace = tmp_path / "blank.jsonl"
    trace.write_text("\n".join(json.dumps(r) for r in LINES[:2]) + "\n\n"
                     + "\n".join(json.dumps(r) for r in LINES[2:]) + "\n")
    _, seq = e1.load_slice(trace, 3, **READ_TRACE)
    assert [r.start for r in seq] == [0, 10, 20]


def test_load_slice_jsonl_shorter_than_requested(tmp_path: Path) -> None:
    _, seq = e1.load_slice(tiny(tmp_path), 10, **READ_TRACE)
    assert len(seq) == 5


def test_load_slice_jsonl_goes_through_read_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got: list[tuple[int, dict[str, Any]]] = []
    real = trace_io.read_trace

    def spy(path, **kw):  # type: ignore[no-untyped-def]
        got.append((len(Path(path).read_text().splitlines()), kw))
        return real(path, **kw)

    monkeypatch.setattr(trace_io, "read_trace", spy)
    e1.load_slice(tiny(tmp_path), 2, **READ_TRACE)
    assert got == [(2, READ_TRACE)]


def test_load_slice_lcp_reads_with_a_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path / "t.lcp", [(0, 2_000, [1, 2]), (1_000, 3_000, [1, 3]),
                                       (2_000, 4_000, [4])], n_unique=4)
    got: list[dict[str, Any]] = []
    real = trace_io.read_lcp

    def spy(path, **kw):  # type: ignore[no-untyped-def]
        got.append(kw)
        return real(path, **kw)

    monkeypatch.setattr(trace_io, "read_lcp", spy)
    _, seq = e1.load_slice(path, 2, tick_us=1_000)
    assert [r.blocks for r in seq] == [(1, 2), (1, 3)]
    assert got == [{"tick_us": 1_000, "limit": 2}]


def test_load_slice_lcp_zst_goes_to_read_lcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got: list[tuple[str, dict[str, Any]]] = []
    result = (object(), [])

    def spy(path, **kw):  # type: ignore[no-untyped-def]
        got.append((str(path), kw))
        return result

    monkeypatch.setattr(trace_io, "read_lcp", spy)
    assert e1.load_slice(tmp_path / "t.lcp.zst", 7, tick_us=1_000) == result
    assert got == [(str(tmp_path / "t.lcp.zst"), {"tick_us": 1_000, "limit": 7})]


def test_load_slice_rejects_other_suffixes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=re.escape(".jsonl, .lcp or .lcp.zst")):
        e1.load_slice(tmp_path / "t.csv", 3)


# --- run_config -----------------------------------------------------------------------------


def test_run_config_writes_ours_rows(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = config(tmp_path, run_mapping(tiny(tmp_path)))
    e1.run_config(cfg)
    rows = read_rows(cfg.results)
    peak = peak_of_first(tmp_path, 3)
    assert [r["multiple"] for r in rows] == [0.5, 1, 2]
    assert [r["capacity"] for r in rows] == [max(1, round(m * peak)) for m in (0.5, 1, 2)]
    for r in rows:
        assert set(r) == KEYS
        assert (r["experiment"], r["trace"], r["policy"]) == ("E1", "tiny[:3]", "t_runner_lru")
        assert (r["source"], r["cost_model"]) == ("ours", "uniform")
    assert capsys.readouterr().out == ""


def test_run_config_rows_match_run_e1(tmp_path: Path) -> None:
    cfg = config(tmp_path, run_mapping(tiny(tmp_path)))
    e1.run_config(cfg)
    uni, seq = trace_io.read_trace(write_jsonl(tmp_path / "head" / "h.jsonl", LINES[:3]),
                                   **READ_TRACE)
    caps = [max(1, round(m * suggest_capacity(seq))) for m in (0.5, 1, 2)]
    want = e1.run_e1("t_runner_lru", "tiny[:3]", uni, seq, caps)
    got = [{k: r[k] for k in want[0]} for r in read_rows(cfg.results)]
    assert got == want


def test_run_config_orders_slices_policies_multiples(tmp_path: Path) -> None:
    trace = tiny(tmp_path)
    run = run_mapping(
        trace,
        slices=[{"name": "zeta", "path": str(trace), "requests": 3},
                {"name": "alpha", "path": str(trace), "requests": 5}],
        policies=["t_runner_lru", "t_runner_fifo"],
        multiples=[2, 0.5, 1],
    )
    cfg = config(tmp_path, run)
    e1.run_config(cfg)
    got = [(r["trace"], r["policy"], r["multiple"]) for r in read_rows(cfg.results)]
    assert got == [
        (t, p, m)
        for t in ("zeta[:3]", "alpha[:5]")
        for p in ("t_runner_lru", "t_runner_fifo")
        for m in (2, 0.5, 1)
    ]


def test_run_config_passes_the_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seeds: list[int] = []
    real = e1.run_e1

    def spy(*args, **kw):  # type: ignore[no-untyped-def]
        seeds.append(kw.get("seed", 0))
        return real(*args, **kw)

    monkeypatch.setattr(e1, "run_e1", spy)
    e1.run_config(config(tmp_path, run_mapping(tiny(tmp_path), seed=7)))
    assert seeds == [7]


def test_run_config_relative_path_is_from_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny(tmp_path)
    monkeypatch.chdir(tmp_path)
    cfg = config(tmp_path, run_mapping(Path("traces/tiny.jsonl")))
    e1.run_config(cfg)
    assert len(read_rows(cfg.results)) == 3


def test_run_config_is_deterministic_and_overwrites(tmp_path: Path) -> None:
    cfg = config(tmp_path, run_mapping(tiny(tmp_path)))
    cfg.results.parent.mkdir(parents=True)
    cfg.results.write_text(json.dumps({"experiment": "E1", "stale": True}) + "\n")
    e1.run_config(cfg)
    first = cfg.results.read_bytes()
    assert b"stale" not in first
    e1.run_config(cfg)
    assert cfg.results.read_bytes() == first
    assert len(read_rows(cfg.results)) == 3


def test_run_config_defaults_to_every_registered_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "_REGISTRY", {"t_lru": RefLRU})
    monkeypatch.setattr(base, "_load_builtin_policies", lambda: None)
    run = run_mapping(tiny(tmp_path))
    del run["policies"]
    cfg = config(tmp_path, run)
    e1.run_config(cfg)
    assert {r["policy"] for r in read_rows(cfg.results)} == {"t_lru"}


def test_run_config_with_no_policies_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "_REGISTRY", {})
    monkeypatch.setattr(base, "_load_builtin_policies", lambda: None)
    run = run_mapping(tiny(tmp_path))
    del run["policies"]
    cfg = config(tmp_path, run)
    with pytest.raises(ValueError, match="no policies registered"):
        e1.run_config(cfg)
    assert not cfg.results.exists()


def _without(key: str) -> Any:
    def edit(run: dict[str, Any]) -> None:
        del run[key]
    return edit


def _set(key: str, value: Any) -> Any:
    def edit(run: dict[str, Any]) -> None:
        run[key] = value
    return edit


def _slice(key: str, value: Any = None, delete: bool = False) -> Any:
    def edit(run: dict[str, Any]) -> None:
        if delete:
            del run["slices"][0][key]
        else:
            run["slices"][0][key] = value
    return edit


def _clear(run: dict[str, Any]) -> None:
    run.clear()


BAD_RUNS = [
    (_clear, "E1 needs a 'run' mapping"),
    (_without("slices"), "run: missing key 'slices'"),
    (_set("x", 1), "run: unknown key 'x'"),
    (_set("slices", []), "run: 'slices' must be a non-empty list"),
    (_set("slices", {"name": "tiny"}), "run: 'slices' must be a non-empty list"),
    (_slice("path", delete=True), "slice 1: missing key 'path'"),
    (_slice("x", 1), "slice 1: unknown key 'x'"),
    (_slice("requests", 0), "slice 1: 'requests' must be a positive integer"),
    (_slice("requests", "3"), "slice 1: 'requests' must be a positive integer"),
    (_slice("path", "trace.csv"), "expected .jsonl, .lcp or .lcp.zst"),
    (_set("multiples", []), "run: 'multiples' must be a non-empty list of positive numbers"),
    (_set("multiples", [0]), "run: 'multiples' must be a non-empty list of positive numbers"),
    (_set("multiples", [1, -2]), "run: 'multiples' must be a non-empty list of positive numbers"),
    (_set("multiples", 2), "run: 'multiples' must be a non-empty list of positive numbers"),
    (_set("read_trace", [1]), "run: 'read_trace' must be a mapping"),
    (_set("read_lcp", [1]), "run: 'read_lcp' must be a mapping"),
    (_set("read_lcp", {"tick_us": 1000, "limit": 5}), "run: 'read_lcp' must not set 'limit'"),
    (_set("policies", ["t_runner_lru", "nope"]), "run: unknown policy 'nope'"),
    (_set("policies", []), "no policies registered"),
    (_set("seed", "x"), "run: 'seed' must be an integer"),
    (_set("reuse", "later"), "run: 'reuse' must be one of"),
    (lambda run: run.update(reuse="delayed", prefixsim={"bin": "b", "algos": ["lru"]}),
     "PrefixSim has no delayed reuse"),
    (_set("prefixsim", {"bin": "bin"}), "run.prefixsim: missing key 'algos'"),
    (_set("prefixsim", {"bin": "bin", "algos": ["lru"], "x": 1}),
     "run.prefixsim: unknown key 'x'"),
]


@pytest.mark.parametrize(("edit", "message"), BAD_RUNS)
def test_bad_run_mapping_fails_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit: Any, message: str
) -> None:
    run = copy.deepcopy(run_mapping(tiny(tmp_path)))
    edit(run)
    cfg = config(tmp_path, run)
    cfg.results.parent.mkdir(parents=True)
    cfg.results.write_text("old\n")

    def no_read(*args, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("a trace was read before the run mapping was validated")

    monkeypatch.setattr(trace_io, "read_trace", no_read)
    monkeypatch.setattr(trace_io, "read_lcp", no_read)
    with pytest.raises(ValueError, match=re.escape(message)):
        e1.run_config(cfg)
    assert cfg.results.read_text() == "old\n"


def test_bad_later_slice_fails_before_any_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace = tiny(tmp_path)
    run = run_mapping(trace, slices=[{"name": "a", "path": str(trace), "requests": 3},
                                     {"name": "b", "path": str(trace), "requests": 0}])
    monkeypatch.setattr(trace_io, "read_trace", lambda *a, **k: pytest.fail("read too early"))
    with pytest.raises(ValueError, match=re.escape("slice 2: 'requests' must be a positive")):
        e1.run_config(config(tmp_path, run))


# --- the PrefixSim series -------------------------------------------------------------------


def test_run_config_without_prefixsim_binaries_skips_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nobin"
    missing.mkdir()
    cfg = config(tmp_path, run_mapping(tiny(tmp_path),
                                       prefixsim={"bin": str(missing), "algos": ["lru"]}))
    e1.run_config(cfg)
    assert {r["source"] for r in read_rows(cfg.results)} == {"ours"}
    out, err = capsys.readouterr()
    assert out == ""
    assert any("PrefixSim" in line and str(missing) in line for line in err.splitlines())


def test_run_config_adds_prefixsim_rows(tmp_path: Path) -> None:
    bin_dir, log, seen = write_fake_bin(tmp_path)
    trace = tiny(tmp_path)
    run = run_mapping(
        trace,
        slices=[{"name": "tiny", "path": str(trace), "requests": 3},
                {"name": "all", "path": str(trace), "requests": 5}],
        prefixsim={"bin": str(bin_dir), "algos": ["lru", "fifo"]},
    )
    cfg = config(tmp_path, run)
    e1.run_config(cfg)
    rows = read_rows(cfg.results)
    assert all(set(r) == KEYS for r in rows)
    assert [(r["trace"], r["source"], r["policy"]) for r in rows] == [
        (t, src, p)
        for t in ("tiny[:3]", "all[:5]")
        for src, ps in (("ours", ["t_runner_lru"] * 3),
                        ("prefixsim", ["lru (PrefixSim)", "fifo (PrefixSim)"] * 3))
        for p in ps
    ]
    for t in ("tiny[:3]", "all[:5]"):
        ours = [(r["capacity"], r["multiple"]) for r in rows
                if r["trace"] == t and r["source"] == "ours"]
        ps = [(r["capacity"], r["multiple"]) for r in rows
              if r["trace"] == t and r["source"] == "prefixsim"]
        assert ps == [c for c in ours for _ in range(2)]
    for r in rows:
        if r["source"] == "prefixsim":
            assert (r["compute_saving"], r["hit_ratio"], r["cost_model"]) == (0.5, 0.5, "uniform")
    sims = calls(log, "prefixsim")
    assert {flag(a, "--cost-model") for a in sims} == {"uniform"}
    assert {flag(a, "--algo") for a in sims} == {"lru,fifo"}
    assert len(seen.read_text().splitlines()) == 5  # the last slice converted holds 5 requests


def test_main_reports_a_failing_prefixsim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bin_dir, _, _ = write_fake_bin(tmp_path, exit_code=3)
    raw = {
        "experiment": "E1",
        "results": str(tmp_path / "out" / "e1.jsonl"),
        "figures": [{"kind": "saving_vs_capacity", "output": str(tmp_path / "f.pdf")}],
        "run": run_mapping(tiny(tmp_path), prefixsim={"bin": str(bin_dir), "algos": ["lru"]}),
    }
    path = tmp_path / "e1.yaml"
    path.write_text(yaml.safe_dump(raw))
    code = experiments.main([str(path), "--run"])
    _, err = capsys.readouterr()
    assert code == 1
    assert err.startswith("error:")
    assert not (tmp_path / "out" / "e1.jsonl").exists()


def test_run_config_passes_reuse(tmp_path: Path) -> None:
    run = run_mapping(tiny(tmp_path))
    run.pop("prefixsim", None)
    run["reuse"] = "delayed"
    cfg = config(tmp_path, run)
    e1.run_config(cfg)
    assert {r["reuse"] for r in read_rows(cfg.results)} == {"delayed"}
