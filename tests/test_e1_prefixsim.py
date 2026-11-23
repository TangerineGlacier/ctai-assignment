"""Tests for scripts/e1_prefixsim.py: RESULT-line parsing and E1 row building, on prefixsim
output captured from a real run, so neither the binary nor data/ is needed."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "e1_prefixsim.py"
_spec = importlib.util.spec_from_file_location("e1_prefixsim", _PATH)
e1p = importlib.util.module_from_spec(_spec)
sys.modules["e1_prefixsim"] = e1p
_spec.loader.exec_module(e1p)

# prefixsim --trace data/madsys/freeinference.lcp.zst --cache-size 4k --algo belady
CAPTURED = """\
\x1b[33m[WARN]  11-23-2026 14:57:37 main.cpp:406  (tid=140517015515072): the trace's largest \
request has 16374 blocks, more than the cache (4096), so it is loaded into memory to recompute \
next access without the requests that will be skipped
\x1b[0mtrace data/madsys/freeinference.lcp.zst: 327548 requests, 656240179 block accesses, \
format lcp, block-id prefix
cache size 4096 blocks, cost model uniform

belady                   block hit ratio 0.6440   compute saving 0.6440
RESULT trace=data/madsys/freeinference.lcp.zst algo=belady cache_size=4096 cost_model=uniform \
block_id=prefix n_req=263992 n_req_skipped=63556 n_blocks=162392645 block_hit_ratio=0.644035 \
compute_saving_ratio=0.644035 n_eviction=57801999 n_self_eviction=0 n_unexpected_eviction=0 \
n_unobserved_eviction_round=0
TIME elapsed_s=99.68 max_rss_kb=11570732
"""


def test_parse_results_reads_only_result_lines_and_converts_numbers():
    (res,) = e1p.parse_results(CAPTURED)
    assert res["algo"] == "belady"
    assert res["cache_size"] == 4096 and isinstance(res["cache_size"], int)
    assert res["compute_saving_ratio"] == pytest.approx(0.644035)
    assert res["n_req_skipped"] == 63556
    assert res["cost_model"] == "uniform"


def test_parse_results_keeps_colons_and_commas_in_values():
    (res,) = e1p.parse_results("RESULT algo=lru cost_model=linear:865,2 cache_size=8\n")
    assert res["cost_model"] == "linear:865,2"


def test_e1_row_has_the_schema_and_names_prefixsim():
    (res,) = e1p.parse_results(CAPTURED)
    row = e1p.e1_row("freeinference", res)
    assert row == {
        "experiment": "E1",
        "trace": "freeinference",
        "policy": "belady (PrefixSim)",
        "capacity": 4096,
        "compute_saving": pytest.approx(0.644035),
        "hit_ratio": pytest.approx(0.644035),
        "source": "prefixsim",
        "cost_model": "uniform",
    }


def test_e1_row_refuses_an_untrustworthy_run():
    bad = CAPTURED.replace("n_unexpected_eviction=0", "n_unexpected_eviction=3")
    with pytest.raises(ValueError):
        e1p.e1_row("freeinference", e1p.parse_results(bad)[0])


# --- running: one failed run must not stop the others ----------------------------------------


def test_run_all_keeps_going_after_a_failed_run():
    jobs = [("a", "uniform", 4096, "lru"), ("a", "uniform", 8192, "lru"), ("b", "uniform", 4096, "fifo")]
    ran = []

    def fake_run(job):
        ran.append(job)
        if job == jobs[1]:
            raise RuntimeError("prefixsim ran out of memory")
        return Path("log"), 1.0

    failed = e1p.run_all(jobs, fake_run, workers=2)
    assert sorted(ran) == sorted(jobs)  # every job was tried
    assert failed == [jobs[1]]


def test_run_all_with_no_failures_returns_nothing_failed():
    assert e1p.run_all([("a", "uniform", 1, "lru")], lambda j: (Path("log"), 0.0), workers=1) == []


def test_run_all_does_not_swallow_other_errors():
    def broken(job):
        raise KeyError("a bug, not a failed run")

    with pytest.raises(KeyError):
        e1p.run_all([("a", "uniform", 1, "lru")], broken, workers=1)
