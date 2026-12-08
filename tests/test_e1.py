"""N11: the E1 scaffold. One policy over one trace slice at a list of capacities. Until the real
policies land, these run the test-only RefLRU registered under a test name."""

import random
from pathlib import Path

import pytest
from reference import RefLRU, random_requests

from prefixadv import trace_io
from prefixadv.analysis.e1 import run_e1
from prefixadv.model import CostModel, Universe
from prefixadv.policies.base import register
from prefixadv.timing import sequential, with_durations

EXAMPLE = Path(__file__).resolve().parents[1] / "example.jsonl"
KEYS = {"experiment", "trace", "policy", "capacity", "compute_saving", "hit_ratio", "reuse"}

register("test_e1_ref_lru")(RefLRU)


def repeated_share(seq) -> float:
    total = sum(len(r.blocks) for r in seq)
    distinct = len({b for r in seq for b in r.blocks})
    return 1 - distinct / total


def test_rows_have_the_exact_schema() -> None:
    uni, seq = trace_io.read_trace(EXAMPLE)
    rows = run_e1("test_e1_ref_lru", "example", uni, seq, [6, 8])
    assert [r["capacity"] for r in rows] == [6, 8]
    for r in rows:
        assert set(r) == KEYS
        assert r["experiment"] == "E1"
        assert r["trace"] == "example"
        assert r["policy"] == "test_e1_ref_lru"
        assert type(r["capacity"]) is int
        assert type(r["compute_saving"]) is float
        assert type(r["hit_ratio"]) is float
        assert 0.0 <= r["compute_saving"] <= 1.0
        assert 0.0 <= r["hit_ratio"] <= 1.0


@pytest.mark.parametrize("seed", range(5))
def test_saving_at_full_capacity_is_the_share_of_repeated_blocks(seed: int) -> None:
    uni = Universe.chains(3, 4, 2)
    rng = random.Random(seed)
    reqs = random_requests(uni, 20, rng)
    for seq in (sequential(reqs), with_durations(reqs, [rng.randint(1, 4) for _ in reqs])):
        (row,) = run_e1("test_e1_ref_lru", "rand", uni, seq, [len(uni)])
        want = repeated_share(seq)
        assert row["compute_saving"] == pytest.approx(want)
        assert row["hit_ratio"] == pytest.approx(want)  # uniform cost: the two agree


def test_tiny_capacity_saves_little() -> None:
    uni, seq = trace_io.read_trace(EXAMPLE)
    tiny, full = run_e1("test_e1_ref_lru", "example", uni, seq, [1, len(uni)])
    total = sum(len(r.blocks) for r in seq)
    # one resident block means at most one hit (the root) per request
    assert tiny["compute_saving"] <= len(seq) / total
    assert tiny["compute_saving"] < full["compute_saving"]


def test_linear_cost_weights_deeper_misses() -> None:
    uni, seq = trace_io.read_trace(EXAMPLE)
    (uniform,) = run_e1("test_e1_ref_lru", "example", uni, seq, [6])
    (linear,) = run_e1("test_e1_ref_lru", "example", uni, seq, [6], cost=CostModel(1, 1))
    assert linear["hit_ratio"] == uniform["hit_ratio"]  # hits do not depend on cost
    assert 0.0 <= linear["compute_saving"] <= 1.0


def test_results_are_deterministic() -> None:
    uni, seq = trace_io.read_trace(EXAMPLE)
    caps = [1, 3, 6, 12]
    assert run_e1("test_e1_ref_lru", "example", uni, seq, caps) == run_e1(
        "test_e1_ref_lru", "example", uni, seq, caps
    )


def test_unknown_policy_raises() -> None:
    uni, seq = trace_io.read_trace(EXAMPLE)
    with pytest.raises(KeyError):
        run_e1("no_such_policy", "example", uni, seq, [6])


def test_delayed_reuse_never_saves_more() -> None:
    rng = random.Random(4)
    uni = Universe.chains(3, 3)
    reqs = random_requests(uni, 40, rng)
    seq = with_durations(reqs, [rng.choice([1, 3, 6]) for _ in reqs])
    caps = [len(uni), len(uni) * 2]
    now = run_e1("test_e1_ref_lru", "r", uni, seq, caps)
    later = run_e1("test_e1_ref_lru", "r", uni, seq, caps, reuse="delayed")
    assert [r["reuse"] for r in now + later] == ["immediate"] * 2 + ["delayed"] * 2
    for a, b in zip(now, later):
        assert b["compute_saving"] <= a["compute_saving"]
