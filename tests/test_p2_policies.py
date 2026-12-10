"""analysis/p2_policies.py: simulated policy misses inside E5's P2 windows."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from prefixadv.analysis import p2_policies, trace_match
from prefixadv.analysis.trace_match import Trace


def _trace(requests: list[tuple[int, list[int]]]) -> Trace:
    """Sequential requests (start t, end t + 1) of (session, chain)."""
    return Trace(
        [np.array(chain, dtype=np.int64) for _, chain in requests],
        list(range(len(requests))),
        [t + 1 for t in range(len(requests))],
        [session for session, _ in requests],
    )


def _stale_hot() -> Trace:
    # Session 0 makes [1, 2] hot (5 uses), then sessions 1 and 2 alternate on [3, 4] and [5, 6]:
    # 4 distinct blocks that fit in K = 4, next to 2 hot idle blocks, so F + H = 6 > K.
    hot = [(0, [1, 2])] * 5
    return _trace(hot + [(1, [3, 4]), (2, [5, 6])] * 3)


def test_lfu_repeats_inside_a_p2_match_and_lru_does_not():
    trace = _stale_hot()
    matches, controls = p2_policies.p2_windows(trace.blocks, trace.sessions, 4, 6, 4)
    assert matches == [5] and controls == []
    record = np.ones(len(trace.blocks), dtype=bool)
    sums = {
        policy: p2_policies.window_sums(
            trace.blocks, p2_policies.admissions(policy, trace, 4, record), matches, 6
        )
        for policy in ("lfu", "lru")
    }
    assert sums["lru"]["repeats"] == 0 and sums["lru"]["misses"] == 4  # each block once
    assert sums["lfu"]["repeats"] > 0  # LFU keeps [1, 2] and evicts the run's own blocks
    assert sums["lfu"]["distinct"] == 4 and sums["lfu"]["accesses"] == 12


def test_window_sums_counts_repeats_per_window():
    chains = [np.array([1, 2]), np.array([1, 3]), np.array([4])]
    admitted = {0: np.array([1, 2]), 1: np.array([1, 3]), 2: np.array([4])}
    got = p2_policies.window_sums(chains, admitted, [0], 2)
    assert got == {"windows": 1, "requests": 2, "accesses": 4, "distinct": 3, "misses": 4,
                   "repeats": 1}  # fmt: skip
    # a block admitted again in a later window is not a repeat of the earlier one
    assert p2_policies.window_sums(chains, admitted, [0, 2], 1)["repeats"] == 0


@pytest.mark.parametrize("seed", range(6))
def test_matches_are_the_ones_trace_match_counts(seed):
    rng = random.Random(seed)
    chains, sessions, paths = [], [], {}
    for _ in range(120):
        s = rng.choice([0, 1, 2]) if rng.random() < 0.7 else rng.randrange(3, 8)
        head = paths.setdefault(s, [100 * s + 1])
        paths[s] = head + [head[-1] + 1] if rng.random() < 0.4 else head
        chains.append(np.array(paths[s], dtype=np.int64))
        sessions.append(s)
    for capacity in (4, 8, 16):
        for window, count in ((4, 2), (8, 4)):
            matches, controls = p2_policies.p2_windows(chains, sessions, capacity, window, count)
            counted = trace_match.p2_measures(chains, sessions, capacity, window, count, 10)
            assert len(matches) == counted["matches"]
            spans = [set(range(s, s + window)) for s in matches + controls]
            assert all(a.isdisjoint(b) for i, a in enumerate(spans) for b in spans[i + 1 :])


@dataclass
class Config:
    run: dict
    results: Path
    experiment: str = "E5"


def test_run_config_and_figure(tmp_path, monkeypatch):
    trace = _stale_hot()
    monkeypatch.setattr(p2_policies, "load_lcp", lambda *a, **k: trace)
    monkeypatch.setattr(p2_policies, "peak_pinned", lambda t: 4)
    run = {"slices": [{"name": "toy", "path": "toy.lcp", "requests": 11}], "multiples": [1],
           "p2": {"windows": [6], "counts": [4]}, "policies": ["lfu", "lru"]}  # fmt: skip
    config = Config(run, tmp_path / "e5_p2_policies.jsonl")
    p2_policies.run_config(config)
    rows = [__import__("json").loads(line) for line in config.results.open()]
    assert {(r["policy"], r["kind"]) for r in rows} == {
        (p, k) for p in ("lfu", "lru") for k in ("match", "control")
    }
    assert all(r["trace"] == "toy[:11]" and r["capacity"] == 4 for r in rows)
    fig = p2_policies.PLOTS["e5_p2_policies"](rows)
    assert fig.axes[0].get_title().startswith("toy")
    with pytest.raises(Exception, match="unknown"):
        p2_policies.run_config(Config({**run, "policies": ["nope"]}, config.results))
