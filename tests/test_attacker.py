"""E5's attacker models (plan M4): hand-checked small cases, the pin/capacity identity, the
threshold rows, the runner and figures, and user ids from lcp files."""

import json
import random
import struct
from fractions import Fraction
from pathlib import Path

import pytest

from prefixadv import trace_io
from prefixadv.analysis import attacker
from prefixadv.experiments import Config, ConfigError
from prefixadv.model import TimedRequest, Universe
from prefixadv.simulator import simulate
from prefixadv.trace_io import build_universe, write_trace

# blocks 1,2 then 3 then 1,2 again, one at a time
SEQ = [
    TimedRequest((1, 2), 0, 1, 0, 1),
    TimedRequest((3,), 10, 11, 0, 2),
    TimedRequest((1, 2), 20, 21, 0, 1),
]
UNI = build_universe(r.blocks for r in SEQ)


def _random_trace(seed: int) -> tuple[Universe, list[TimedRequest]]:
    rng = random.Random(seed)
    uni = Universe.chains(sessions=5, depth=3, shared=1)
    seq = []
    for i in range(40):
        path = uni.path(rng.randrange(len(uni)))
        seq.append(TimedRequest(path, 2 * i, 2 * i + rng.randint(1, 6)))
    return uni, seq


def test_fresh_chains_do_not_collide() -> None:
    uni, chains = attacker.fresh_chains(UNI, [2, 3])
    assert chains == [(4, 5), (6, 7, 8)]
    assert all(uni.is_path(c) for c in chains)
    assert len(uni) == len(UNI) + 5
    assert len(UNI) == 3  # the original is untouched


def test_eviction_attack_layout() -> None:
    _, attacked = attacker.eviction_attack(UNI, SEQ, requests=2, size=2)
    assert attacked[:3] == SEQ
    assert [(r.start, r.end, r.user) for r in attacked[3:]] == [(5, 6, 3), (15, 16, 3)]


def test_eviction_pressure_by_hand() -> None:
    # K = 3 holds both sessions: the victims pay 2 + 1 + 0 = 3 of 5 possible.
    victim = attacker.baseline(UNI, SEQ, 3, "lru")
    assert victim.cost == 3
    assert victim.ceiling == Fraction(2, 3)
    # one injected request of 2 blocks (at tick 10, after the victim there) evicts 2 then 1
    row = attacker.eviction_point(victim, requests=1, size=2)
    assert row["victim_cost"] == 5
    assert row["increase"] == pytest.approx(2 / 3)
    assert row["attacker_blocks"] == 2
    assert row["attacker_blocks_over_k"] == pytest.approx(2 / 3)
    assert row["victim_starts_over_capacity"] == 0 and row["overflow_blocks"] == 0


def test_attacker_overflow_is_flagged() -> None:
    victim = attacker.baseline(UNI, SEQ, 3, "lru")
    # 5 blocks at tick 10, where the victim's one block is still pinned: 2 slots are free, so 3
    # of the attacker's blocks are never cached, and no victim start is over capacity
    row = attacker.eviction_point(victim, requests=1, size=5)
    assert row["overflow_blocks"] == 3
    assert row["attacker_starts_over_capacity"] == 1
    assert row["victim_starts_over_capacity"] == 0


def test_pin_pressure_by_hand() -> None:
    victim = attacker.baseline(UNI, SEQ, 3, "lru")
    row = attacker.pin_point(victim, blocks=2, max_request=1)
    assert row["attacker_requests"] == 2 and row["attacker_blocks"] == 2
    # one slot left: (1, 2) overflows by one each time, and (3,) displaces block 1
    assert row["victim_cost"] == 5
    assert row["victim_overflow_blocks"] == 2
    assert row["victim_starts_over_capacity"] == 2
    assert row["hold_ticks"] == 23


@pytest.mark.parametrize("policy", ["lru", "lfu", "fifo"])
def test_pinning_is_a_smaller_cache(policy: str) -> None:
    for seed in range(5):
        uni, seq = _random_trace(seed)
        for blocks in (1, 4, 7):
            big = attacker.baseline(uni, seq, 12, policy)
            small = attacker.baseline(uni, seq, 12 - blocks, policy)
            row = attacker.pin_point(big, blocks, max_request=3)
            assert row["victim_cost"] == small.cost
            assert row["victim_overflow_blocks"] == small.overflow_blocks


def test_victim_cost_counts_originals_only() -> None:
    uni, seq = _random_trace(0)
    victim = attacker.baseline(uni, seq, 12, "lru")
    attacked_uni, attacked = attacker.eviction_attack(uni, seq, 5, 4)
    inst = attacker.Instance(attacked_uni, 12, attacker.CostModel())
    res = simulate(attacker.make_policy("lru"), attacked, inst, check=True)
    row = attacker.eviction_point(victim, 5, 4)
    assert row["victim_cost"] == res.cost - 5 * 4  # fresh attacker blocks always miss


def _point(n: int, cost: int) -> dict:
    return {
        "attacker_requests": n,
        "attacker_blocks": 10 * n,
        "attacker_blocks_over_k": n / 2,
        "victim_cost": cost,
        "baseline_cost": 100,
        "increase": (cost - 100) / 100,
        "victim_starts_over_capacity": 0,
        "attacker_starts_over_capacity": 0,
    }


def test_threshold_rows() -> None:
    points = [_point(1, 105), _point(4, 108), _point(2, 110)]
    hit = attacker.threshold_row(points, 0.10, Fraction(3, 10))
    assert hit["status"] == "reached"  # exactly 10% counts
    assert hit["attacker_requests"] == 2 and hit["below_attacker_requests"] == 1
    assert hit["falls_back"]  # 4 requests did less damage than 2
    missed = attacker.threshold_row(points, 0.25, Fraction(3, 10))
    assert missed["status"] == "not_reached" and "attacker_requests" not in missed
    assert attacker.threshold_row(points, 0.50, Fraction(3, 10))["status"] == "above_ceiling"


def test_request_counts_and_sizes() -> None:
    assert attacker.request_counts([0.1, 0.2, 1, 4], capacity=100, size=50) == [1, 2, 8]
    assert attacker.resolve_size("median", SEQ) == 2
    assert attacker.resolve_size("max", SEQ) == 2
    assert attacker.resolve_size(7, SEQ) == 7
    with pytest.raises(ValueError):
        attacker.resolve_size("p99", SEQ)


def _config(tmp_path: Path, **overrides: object) -> Config:
    _, seq = _random_trace(1)
    trace = tmp_path / "t.jsonl"
    write_trace(seq, trace)
    run = {
        "slices": [{"name": "toy", "path": str(trace), "requests": 30}],
        "multiples": [1, 2],
        "policies": ["lru", "lfu"],
        "blocks_over_k": [0.5, 1, 4],
        "pin_fractions": [0.25, 0.5],
        **overrides,
    }
    return Config("E5", tmp_path / "out.jsonl", [], run)


def test_runner_and_figures(tmp_path: Path) -> None:
    config = _config(tmp_path)
    attacker.run_config(config)
    rows = [json.loads(line) for line in config.results.read_text().splitlines()]
    assert all(r["experiment"] == "E5" and r["part"] == "attacker" for r in rows)
    thresholds = [r for r in rows if r["kind"] == "threshold"]
    # 2 capacities x 2 policies x (2 request sizes + pin) x 3 thresholds
    assert len(thresholds) == 36
    assert {r["status"] for r in thresholds} <= {"reached", "not_reached", "above_ceiling"}
    assert all(r["increase"] <= r["ceiling"] + 1e-12 for r in rows if r["kind"] == "point")
    for kind, plot in attacker.PLOTS.items():
        fig = plot(rows)
        fig.savefig(tmp_path / f"{kind}.png")
        assert (tmp_path / f"{kind}.png").stat().st_size > 0
        with pytest.raises(ValueError):
            plot(rows, where={"policy": "none"})


def test_slice_reader_override_gives_a_second_duration_model(tmp_path: Path) -> None:
    trace = tmp_path / "durations.jsonl"
    trace.write_text(
        "".join(
            json.dumps({"timestamp": i, "hash_ids": [i + 1], "output_length": 4}) + "\n"
            for i in range(12)
        )
    )
    sl = {"name": "a", "path": str(trace), "requests": 12}
    slow = {**sl, "name": "a-slow", "read": {"ticks_per_token": 2}}
    config = _config(
        tmp_path, slices=[sl, slow], multiples=[1], policies=["lru"],
        read_trace={"ticks_per_token": 1, "base": 1},
    )  # fmt: skip
    attacker.run_config(config)
    rows = [json.loads(line) for line in config.results.read_text().splitlines()]
    peaks = {r["trace"]: r["peak_pinned"] for r in rows}
    assert peaks["a-slow[:12]"] > peaks["a[:12]"]  # longer requests overlap more
    reads = {r["trace"]: r["read"] for r in rows}
    assert reads["a-slow[:12]"] == {"ticks_per_token": 2, "base": 1}
    assert reads["a[:12]"] == {"ticks_per_token": 1, "base": 1}


def test_runner_rejects_repeated_labels_and_limit(tmp_path: Path) -> None:
    sl = _config(tmp_path).run["slices"][0]
    for bad in ({"slices": [sl, sl]}, {"slices": [{**sl, "read": {"limit": 3}}]}):
        with pytest.raises(ConfigError):
            attacker.run_config(_config(tmp_path, **bad))


@pytest.mark.parametrize(
    "bad",
    [
        {"policies": ["nope"]},
        {"policies": ["uniform_random"]},
        {"pin_fractions": [1.5]},
        {"request_sizes": ["p99"]},
        {"typo": 1},
    ],
)
def test_runner_rejects_bad_config(tmp_path: Path, bad: dict) -> None:
    with pytest.raises(ConfigError):
        attacker.run_config(_config(tmp_path, **bad))


def test_read_lcp_keeps_user_id(tmp_path: Path) -> None:
    magic = 0x6C63700000000001
    stat = struct.pack("<4q", 1, 2, 2, 2)
    header = struct.pack("<2Q", magic, 1) + stat + b"\0" * (8192 - 24 - len(stat))
    header += struct.pack("<Q", magic)
    body = b""
    for block, user in ((1, 7), (2, 0)):
        # offset 40 is session_id, offset 44 is user_id
        body += struct.pack("<qqqqqIIIiiii", 0, 1000, 0, -1, -1, 5, user, 1, 0, 4, 0, 0)
        body += struct.pack("<Qq", block, 0)
    path = tmp_path / "t.lcp"
    path.write_bytes(header + body)
    _, seq = trace_io.read_lcp(path, tick_us=1000)
    assert [r.user for r in seq] == [7, 0]
