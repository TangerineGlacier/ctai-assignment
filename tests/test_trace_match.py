import json
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from prefixadv import trace_io
from prefixadv.analysis import patterns, trace_match
from prefixadv.analysis.concurrency import suggest_capacity
from prefixadv.model import CostModel, Instance, TimedRequest, Universe

RULES = {"reuse_share": 0.3, "stalest_rate": 0.5, "min_switches": 5}


def chain(session: int, length: int = 4) -> np.ndarray:
    return np.arange(1, length + 1, dtype=np.int64) + 1000 * session


def p1(sessions: list[int], capacity: int, window: int = 40) -> dict:
    chains = [chain(s) for s in sessions]
    (reuse,) = trace_match.reuse_counts(chains, [capacity])
    sw = trace_match.switches(sessions)
    return trace_match.p1_measures(reuse, sessions, sw, window, **RULES)


def p2(sessions: list[int], capacity: int = 11, window: int = 20, count: int = 4) -> dict:
    chains = [chain(s) for s in sessions]
    return trace_match.p2_measures(chains, sessions, capacity, window, count, samples=10)


def random_tree(seed: int, requests: int = 700) -> list[np.ndarray]:
    """Random paths in a random prefix tree, with ids one per prefix."""
    rng = random.Random(seed)
    children: dict[int, list[int]] = {0: []}
    out = []
    for _ in range(requests):
        node, path = 0, []
        for _ in range(rng.randint(1, 12)):
            if not children[node] or rng.random() < 0.15:
                new = len(children)
                children[new] = []
                children[node].append(new)
            node = rng.choice(children[node])
            path.append(node)
        out.append(np.array(path, dtype=np.int64))
    return out


@pytest.mark.parametrize("seed", range(4))
def test_reuse_distances_match_the_e4_definition(seed):
    chains = random_tree(seed)  # 700 requests: several of the 256-wide buckets
    seq = [TimedRequest(tuple(c.tolist()), i, i + 1) for i, c in enumerate(chains)]
    got = [int(d) for out in trace_match.reuse_distances(chains) for d in out]
    assert got == patterns.reuse_distances(seq)


def test_stalest_switches_match_e4_when_every_session_stays_open():
    rng = random.Random(3)
    sessions = [rng.randrange(4) for _ in range(40)] + [0, 1, 2, 3]  # all open to the end
    universe = Universe.chains(4, 3, 0)
    leaves = sorted(b for b in universe.parent if not universe.children[b])
    seq = [TimedRequest(universe.path(leaves[s]), i, i + 1) for i, s in enumerate(sessions[:40])]
    expected = patterns.sequence_features(seq, Instance(universe, 8, CostModel()))
    sw = trace_match.switches(sessions)
    got = sw.stalest[:40].sum() / sw.counted[:40].sum()
    assert got == pytest.approx(expected["stalest_switch_rate"])


def test_closed_sessions_are_not_candidates():
    # session 9 asks once and never again: it must not count as the stalest
    sw = trace_match.switches([9, 1, 2, 3, 1, 2, 3])
    assert sw.counted.tolist() == [False] * 4 + [True] * 2 + [False]  # one candidate left
    assert sw.stalest.tolist() == [False] * 4 + [True] * 2 + [False]
    assert sw.staleness[4:6].tolist() == [1.0, 1.0]


def test_p1_found_on_a_round_robin_just_past_k():
    got = p1([i % 4 for i in range(80)], capacity=12)  # reuse distance 16, in (12, 18]
    assert got["windows"] == 2
    assert got["matches"] == got["request_matches"] == 2
    assert got["band_of_beyond"] == 1.0


def test_p1_absent_when_everything_fits_or_the_order_is_not_stalest():
    assert p1([i % 4 for i in range(80)], capacity=16)["matches"] == 0  # all hits
    back_and_forth = [0, 1, 2, 3, 2, 1] * 14  # reuse is mixed, switches go to the freshest
    got = p1(back_and_forth, capacity=12)
    assert got["matches"] == 0 and got["stale_windows"] == 0
    got = p1([0] * 80, capacity=12)  # one session: nothing to switch between
    assert got["eligible_windows"] == 0 and got["matches"] == 0


def test_p1_found_next_to_a_dormant_open_session():
    # 9 and 8 are idle longer than anyone in the round robin and return only much later
    quiet = list(range(100, 138))
    got = p1([9, 8] + quiet + [i % 4 for i in range(80)] + [9, 8], capacity=12)
    assert got["stalest_rate"] < 0.05  # slice-wide, the dormant sessions are the stalest
    assert got["window_stalest_rate"] == 1
    assert got["matches"] == 2


def test_p2_found_with_stale_hot_blocks_and_two_sessions():
    # session 0 becomes hot (4 blocks), then 1 and 2 alternate: F = 8 <= 11 < 8 + 4
    got = p2([0] * 5 + [1, 2] * 20)
    assert got["matches"] == got["alternating_matches"] == 2


def test_p2_absent_without_hot_blocks_or_with_three_sessions():
    assert p2([0] * 3 + [1, 2] * 20, count=50)["matches"] == 0  # nothing is hot
    assert p2([0] * 5 + [1, 2, 3] * 20, capacity=20)["matches"] == 0
    assert p2([0] * 5 + [1, 2] * 20, capacity=16)["matches"] == 0  # hot blocks do not crowd
    assert p2([0] * 5 + [1, 2] * 20, capacity=7)["matches"] == 0  # working set does not fit


def test_p2_matches_the_direct_definition():
    rng = random.Random(5)
    sessions = [0] * 6 + [rng.choice([1, 2]) if i % 30 < 24 else 3 for i in range(120)]
    chains = [chain(s) for s in sessions]
    window, capacity, count = 8, 12, 4
    expected, free = 0, 1
    for s in range(1, len(sessions) - window + 1):
        used = {b for c in chains[s : s + window] for b in c.tolist()}
        before = [b for c in chains[:s] for b in c.tolist()]
        hot = {b for b in set(before) if before.count(b) >= count} - used
        two = len(set(sessions[s : s + window])) == 2
        if s >= free and two and len(used) <= capacity < len(used) + len(hot):
            expected, free = expected + 1, s + window
    assert expected > 0
    assert p2(sessions, capacity, window, count)["matches"] == expected


def test_footprint_window_stops_when_the_cache_is_full():
    sessions = [0] * 6 + [1, 2, 3, 4] * 8
    got = trace_match.p2_footprint([chain(s) for s in sessions], sessions, 12, 4, samples=36)
    assert got["windows"] > 0
    assert 0 < got["sampled_hot_idle_over_k"] <= 1


def test_null_orders():
    sessions = [1, 1, 2, 3, 2, 1, 3, 3, 4]
    for kind in trace_match.NULLS:
        order = trace_match.null_order(sessions, kind, random.Random(0))
        assert sorted(order) == list(range(len(sessions)))
    order = trace_match.null_order(sessions, "interleaved", random.Random(0))
    for s in set(sessions):  # each session's requests keep their order
        mine = [i for i in order if sessions[i] == s]
        assert mine == sorted(mine)


def write_jsonl(path: Path) -> None:
    """Bailian-like records: raw per-block hashes, chats linked by parent, unsorted ids."""
    rng = random.Random(1)
    chats: dict[int, list[int]] = {}
    with path.open("w") as f:
        for i in range(120):
            parent = rng.choice(list(chats)) if chats and rng.random() < 0.5 else -1
            head = chats.get(parent, [rng.randrange(3)])
            chats[i] = head + [rng.randrange(5) for _ in range(rng.randint(1, 4))]
            rec = {
                "chat_id": i,
                "parent_chat_id": parent,
                "timestamp": i * 0.01,
                "output_length": rng.randrange(1, 40),
                "hash_ids": chats[i],
            }
            f.write(json.dumps(rec) + "\n")


def test_load_jsonl_agrees_with_trace_io(tmp_path):
    path = tmp_path / "t.jsonl"
    write_jsonl(path)
    read = {"tick_seconds": 0.001, "ticks_per_token": 3, "base": 1}
    _, seq = trace_io.read_trace(path, intern=True, **read)
    trace = trace_match.load_jsonl(path, 10_000, **read)
    assert [tuple(c.tolist()) for c in trace.blocks] == [r.blocks for r in seq]
    assert trace.starts == [r.start for r in seq] and trace.ends == [r.end for r in seq]
    assert trace_match.peak_pinned(trace) == suggest_capacity(seq)
    parents = [json.loads(line)["parent_chat_id"] for line in path.open()]
    for i, parent in enumerate(parents):
        assert trace.sessions[i] == (i if parent == -1 else trace.sessions[parent])


def write_lcp(path: Path, records: list[tuple[int, int, int, int, list[int]]]) -> None:
    header = bytearray(trace_io._LCP_HEADER)
    magic = trace_io.LCP_MAGIC.to_bytes(8, "little")
    header[:8], header[-8:] = magic, magic
    header[8:16] = (1).to_bytes(8, "little")  # record layout version 1, as in the real files
    body = b""
    for start, end, session, user, blocks in records:
        body += trace_io._LCP_REQ.pack(start, end, 0, -1, 0, session, user, len(blocks), 0, 0, 0, 0)
        body += b"".join(trace_io._LCP_BLOCK.pack(b, 0) for b in blocks)
    path.write_bytes(bytes(header) + body)


def test_load_lcp_reads_sessions_in_start_order(tmp_path):
    path = tmp_path / "t.lcp"
    write_lcp(path, [(2000, 3000, 7, 1, [1, 2]), (1000, 9000, 8, 1, [1, 3, 4])])
    trace = trace_match.load_lcp(path, 10, tick_us=1000)
    assert trace.starts == [1, 2] and trace.sessions == [8, 7]
    assert [c.tolist() for c in trace.blocks] == [[1, 3, 4], [1, 2]]
    assert trace_match.load_lcp(path, 10, session="user").sessions == [1, 1]
    write_lcp(path, [(0, 1, 1, 1, [1, 2]), (1, 2, 1, 1, [2])])  # 2 under two parents
    with pytest.raises(trace_io.ParentRuleError):
        trace_match.load_lcp(path, 10)


def test_load_lcp_rejects_a_truncated_record_or_a_bad_header(tmp_path):
    path = tmp_path / "t.lcp"
    write_lcp(path, [(0, 1, 1, 1, [1]), (1, 2, 1, 1, [1, 2])])
    data = path.read_bytes()
    path.write_bytes(data[:-50])  # the second record header is cut off
    with pytest.raises(ValueError, match="truncated request record"):
        trace_match.load_lcp(path, 10)
    path.write_bytes(data[:-8])  # its block entries are cut off
    with pytest.raises(ValueError, match="truncated"):
        trace_match.load_lcp(path, 10)
    path.write_bytes(data[: trace_io._LCP_HEADER - 8] + bytes(8) + data[trace_io._LCP_HEADER :])
    with pytest.raises(ValueError, match="bad magic"):
        trace_match.load_lcp(path, 10)
    path.write_bytes(data[:8] + (2).to_bytes(8, "little") + data[16:])
    with pytest.raises(ValueError, match="version 2"):
        trace_match.load_lcp(path, 10)


@pytest.mark.skipif(shutil.which("zstd") is None, reason="needs the zstd CLI")
def test_load_lcp_reports_a_damaged_zst_instead_of_a_short_trace(tmp_path):
    path = tmp_path / "t.lcp"
    write_lcp(path, [(i, i + 1, i, 1, [3 * i + 1, 3 * i + 2, 3 * i + 3]) for i in range(2000)])
    subprocess.run(["zstd", "-q", "-f", str(path)], check=True)
    zst = tmp_path / "t.lcp.zst"
    assert len(trace_match.load_lcp(zst, 10_000).blocks) == 2000
    assert len(trace_match.load_lcp(zst, 5).blocks) == 5  # stopping early is not an error
    data = zst.read_bytes()
    zst.write_bytes(data[: len(data) * 3 // 4])  # decompresses past the header, then fails
    with pytest.raises(ValueError, match="zstd failed|truncated"):
        trace_match.load_lcp(zst, 10_000)


def test_load_jsonl_rejects_fractional_ticks_like_trace_io(tmp_path):
    path = tmp_path / "t.jsonl"
    rec = {"chat_id": 0, "parent_chat_id": -1, "hash_ids": [1, 2], "timestamp": 3.4,
           "end_timestamp": 7}  # fmt: skip
    path.write_text(json.dumps(rec) + "\n")
    with pytest.raises(ValueError, match="whole number of ticks"):
        trace_io.read_trace(path)
    with pytest.raises(ValueError, match="line 1: timestamp must be a whole number of ticks"):
        trace_match.load_jsonl(path, 10)
    path.write_text(json.dumps({**rec, "timestamp": 3.0}) + "\n")  # a whole float is a tick
    trace = trace_match.load_jsonl(path, 10)
    assert (trace.starts, trace.ends) == ([3], [7])


@dataclass
class Config:
    run: dict
    results: Path
    experiment: str = "E5"


def test_run_config_and_plot(tmp_path):
    path = tmp_path / "t.jsonl"
    write_jsonl(path)
    run = {
        "slices": [{"name": "toy", "path": str(path), "requests": 100}],
        "multiples": [1, 2],
        "read_trace": {"tick_seconds": 0.001, "ticks_per_token": 3},
        "p1": {"windows": [20]},
        "p2": {"windows": [8], "counts": [2], "samples": 5},
        "seeds": 2,
    }
    config = Config(run, tmp_path / "out.jsonl")
    trace_match.run_config(config)
    first = config.results.read_text()
    rows = [json.loads(line) for line in first.splitlines()]
    assert len(rows) == 2 * 3  # per multiple: p1, p2 window, p2 footprint
    assert {r["experiment"] for r in rows} == {"E5"}
    assert all(r["part"] == "patterns" and r["status"] == "ok" for r in rows)
    trace_match.run_config(config)
    assert config.results.read_text() == first  # seeded
    figure = trace_match.PLOTS["e5_patterns"](rows)
    assert len(figure.axes) == 4


def test_no_multi_turn_sessions_is_undefined_not_zero():
    trace = trace_match.Trace(
        [chain(i) for i in range(30)], list(range(30)), list(range(1, 31)), list(range(30))
    )
    rows = list(trace_match.match_trace(trace, [1], p1={"windows": [10]}, seeds=1))
    assert {r["status"] for r in rows} == {"undefined"}
    for row in rows:
        assert row["observed"].get("matches") is None
        assert row["observed"].get("match_share") is None
    figure = trace_match.pattern_frequency(
        [{**r, "part": "patterns", "trace": "x", "session_key": "chat"} for r in rows]
    )
    assert figure.axes


def test_slices_may_differ_only_in_session_key_or_read_arguments(tmp_path):
    path = tmp_path / "t.jsonl"
    write_jsonl(path)
    lines = [json.loads(line) for line in path.open()]
    path.write_text("".join(json.dumps({**r, "user_id": r["chat_id"] % 3}) + "\n" for r in lines))
    one = {"name": "toy", "path": str(path), "requests": 100}
    run = {
        "slices": [one, {**one, "session": "user"}, {**one, "read": {"ticks_per_token": 1}}],
        "multiples": [1],
        "read_trace": {"tick_seconds": 0.001, "ticks_per_token": 3},
        "p1": {"windows": [20]},
        "p2": {"windows": [8], "counts": [2], "samples": 5},
        "seeds": 1,
    }
    config = Config(run, tmp_path / "out.jsonl")
    trace_match.run_config(config)
    rows = [json.loads(line) for line in config.results.read_text().splitlines()]
    assert len({(r["trace"], r["session_key"]) for r in rows}) == 3
    figure = trace_match.PLOTS["e5_patterns"](rows)
    assert len(figure.axes[0].get_xticklabels()) == 3
    with pytest.raises(Exception, match="share a label"):
        trace_match.run_config(Config({**run, "slices": [one, dict(one)]}, config.results))
