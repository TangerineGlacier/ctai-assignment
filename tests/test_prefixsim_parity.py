"""Tests for scripts/prefixsim_parity.py: the PrefixSim emulation, the JSONL export and the
RESULT-line parser. The script is not a package, so it is loaded from its path."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from prefixadv.model import TimedRequest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "prefixsim_parity.py"
_spec = importlib.util.spec_from_file_location("prefixsim_parity", _PATH)
parity = importlib.util.module_from_spec(_spec)
sys.modules["prefixsim_parity"] = parity  # dataclasses look their module up here
_spec.loader.exec_module(parity)


def T(blocks, start, end):
    return TimedRequest(tuple(blocks), start, end)


def test_sequential_no_pressure_counts_every_reuse():
    seq = [T([1, 2], 0, 1), T([1, 2, 3], 1, 2), T([1, 2], 2, 3)]
    got = parity.emulate_prefixsim(seq, capacity=8, policy="lru")
    assert (got.hits, got.misses, got.skipped) == (4, 3, 0)
    assert got.per_request_hits == [0, 2, 2]


def test_requests_are_served_in_completion_order():
    # B finishes first, so PrefixSim serves it first and A is credited with B's blocks.
    seq = [T([1, 2, 3], 0, 10), T([1, 2], 1, 3)]
    got = parity.emulate_prefixsim(seq, capacity=8, policy="lru")
    assert got.per_request_hits == [2, 0]  # file order


def test_oversized_request_is_skipped_and_excluded():
    seq = [T([1, 2, 3], 0, 1), T([1, 2], 1, 2)]
    got = parity.emulate_prefixsim(seq, capacity=2, policy="lru")
    assert (got.hits, got.misses, got.skipped) == (0, 2, 1)
    assert got.per_request_hits == [None, 0]


def test_fifo_can_evict_a_parent_and_count_the_orphan_as_a_hit():
    seq = [T([1], 0, 1), T([1, 2], 1, 2), T([1, 2, 3], 2, 3), T([9], 3, 4), T([1, 2], 4, 5)]
    got = parity.emulate_prefixsim(seq, capacity=3, policy="fifo")
    # [9] evicts block 1 (oldest); [1, 2] then misses 1 and hits 2 past the gap.
    assert got.per_request_hits == [0, 1, 2, 0, 1]


def test_lru_replays_deepest_first_so_the_root_is_most_recent():
    seq = [T([1, 2, 3], 0, 1), T([9], 1, 2), T([1, 2], 2, 3)]
    got = parity.emulate_prefixsim(seq, capacity=3, policy="lru")
    assert got.per_request_hits == [0, 0, 2]  # [9] evicted the deepest block, 3


def test_allocation_skips_the_requests_own_blocks():
    # Cache holds 1 (older) and 5 (newer). [1, 2] needs one slot: LRU tail is 1, but 1 is
    # the request's own block, so 5 goes instead.
    seq = [T([1], 0, 1), T([5], 1, 2), T([1, 2], 2, 3)]
    got = parity.emulate_prefixsim(seq, capacity=2, policy="lru")
    assert got.per_request_hits == [0, 0, 1]
    assert got.evictions == 1


def test_recompute_cost_uses_zero_based_positions():
    seq = [T([1, 2, 3], 0, 1)]
    got = parity.emulate_prefixsim(seq, capacity=8, policy="lru", cost=(1, 1))
    assert got.total_cost == 1 + 2 + 3
    assert got.recompute_cost == 6


def test_jsonl_is_sorted_by_completion_with_prefixsim_field_names(tmp_path):
    seq = [T([1, 2], 0, 10), T([1], 1, 3)]
    out = tmp_path / "t.jsonl"
    parity.write_prefixsim_jsonl(seq, out)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["timestamp"] for r in rows] == [3, 10]
    assert [r["timestamp_arrival"] for r in rows] == [1, 0]
    assert rows[1]["hash_ids"] == [2, 3]  # ids shifted by one, so none is 0


def test_parse_result_lines():
    text = (
        "lru  block hit ratio 0.5000\n"
        "RESULT trace=x.lcp.zst algo=lru cache_size=4 cost_model=uniform block_id=prefix "
        "n_req=3 n_req_skipped=1 n_blocks=8 block_hit_ratio=0.250000 "
        "compute_saving_ratio=0.250000 n_eviction=2 n_self_eviction=0 "
        "n_unexpected_eviction=0 n_unobserved_eviction_round=0\n"
    )
    got = parity.parse_results(text)
    assert got["lru"]["n_blocks"] == 8
    assert got["lru"]["n_req_skipped"] == 1
    assert got["lru"]["block_hit_ratio"] == pytest.approx(0.25)


# (hits, misses, skipped, recompute cost) per case for lru and fifo, as the PrefixSim binary
# reported them on 23 Nov (docs/prefixsim_parity.md). Pinning the emulation to them keeps the
# cross-check honest on a clone where the binary is not built.
BINARY = {
    "C1": ((5, 6, 0, 6), (5, 6, 0, 6)),
    "C2": ((4, 9, 0, 9), (3, 10, 0, 10)),
    "C3": ((5, 4, 0, 4), (4, 5, 0, 5)),
    "C4": ((2, 6, 0, 6), (2, 6, 0, 6)),
    "C5": ((2, 3, 0, 3), (2, 3, 0, 3)),
    "C6": ((2, 4, 0, 4), (2, 4, 0, 4)),
    "C7": ((2, 4, 0, 4), (2, 4, 0, 4)),
    "C8": ((0, 2, 2, 2), (0, 2, 2, 2)),
    "C9": ((5, 5, 0, 10), (5, 5, 0, 8)),
    "C10": ((29, 9, 0, 9), (28, 10, 0, 10)),
}


@pytest.mark.parametrize("case", parity.CASES, ids=lambda c: c.name)
def test_every_case_runs_and_the_emulation_matches_the_binary(case):
    for policy, want in zip(("lru", "fifo"), BINARY[case.name.split()[0]]):
        ours = parity.run_ours(case, policy)
        assert ours.block_hits + ours.block_misses == sum(len(r.blocks) for r in case.seq)
        emu = parity.emulate_prefixsim(case.seq, case.capacity, policy, case.cost)
        assert (emu.hits, emu.misses, emu.skipped, emu.recompute_cost) == want


def test_there_are_ten_cases_with_distinct_names():
    assert len({c.name for c in parity.CASES}) == len(parity.CASES) == 10
