"""N3: trace_io. JSONL read/write, the parent-rule check, and seconds-to-ticks conversion."""

from pathlib import Path

import pytest

from prefixadv import cli, trace_io
from prefixadv.model import TimedRequest, Universe

EXAMPLE = Path(__file__).resolve().parents[1] / "example.jsonl"


# --- building the universe and the parent rule ------------------------------------------------


def test_build_universe_from_chains() -> None:
    uni = trace_io.build_universe([(0, 1, 2), (0, 1, 3), (4,)])
    assert uni.parent == {0: None, 1: 0, 2: 1, 3: 1, 4: None}
    assert uni.depth == {0: 1, 1: 2, 2: 3, 3: 3, 4: 1}


def test_parent_conflict_is_rejected() -> None:
    # block 1 is under 0 in one chain and under 2 in another
    with pytest.raises(trace_io.ParentRuleError):
        trace_io.build_universe([(0, 1), (2, 1)])


def test_root_conflict_is_rejected() -> None:
    # block 1 is a child of 0, then appears as a root
    with pytest.raises(trace_io.ParentRuleError):
        trace_io.build_universe([(0, 1), (1,)])


def test_empty_chain_is_rejected() -> None:
    with pytest.raises(ValueError):
        trace_io.build_universe([(0, 1), ()])


def test_repeated_chains_are_fine() -> None:
    uni = trace_io.build_universe([(0, 1), (0, 1), (0, 1)])
    assert uni.parent == {0: None, 1: 0}


# --- reading ----------------------------------------------------------------------------------


def test_example_matches_the_cli_reader() -> None:
    uni, seq = trace_io.read_trace(EXAMPLE)
    assert seq == cli.read_sequence(EXAMPLE, Universe.chains(3, 4))
    assert all(uni.is_path(r.blocks) for r in seq)


def test_end_defaults_to_one_tick_after_start(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 3, "hash_ids": [0, 1]}\n')
    _, seq = trace_io.read_trace(f)
    assert (seq[0].start, seq[0].end) == (3, 4)


def test_output_length_is_kept(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 0, "end_timestamp": 5, "hash_ids": [0], "output_length": 42}\n')
    _, seq = trace_io.read_trace(f)
    assert seq[0].output_length == 42


def test_seconds_are_converted_to_ticks(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 1.0, "end_timestamp": 1.6, "hash_ids": [0]}\n')
    _, seq = trace_io.read_trace(f, tick_seconds=0.5)
    assert (seq[0].start, seq[0].end) == (2, 3)


def test_fractional_ticks_are_rejected_without_a_tick_size(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 1.5, "hash_ids": [0]}\n')
    with pytest.raises(ValueError, match="line 1"):
        trace_io.read_trace(f)


def test_end_not_after_start_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 4, "end_timestamp": 4, "hash_ids": [0]}\n')
    with pytest.raises(ValueError):
        trace_io.read_trace(f)


@pytest.mark.parametrize(
    ("line", "error"),
    [('{"timestamp": 0}', "missing hash_ids"), ('{"hash_ids": [0]}', "missing timestamp"),
     ('{"timestamp": 0, ', "not valid JSON")],
)
def test_bad_records_name_the_line(tmp_path: Path, line: str, error: str) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 0, "hash_ids": [0]}\n' + line + "\n")
    with pytest.raises(ValueError, match=f"line 2: {error}"):
        trace_io.read_trace(f)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('\n{"timestamp": 0, "hash_ids": [0]}\n\n')
    _, seq = trace_io.read_trace(f)
    assert len(seq) == 1


# --- writing and round trips ------------------------------------------------------------------


def test_write_then_read_round_trips(tmp_path: Path) -> None:
    seq = [TimedRequest((0, 1), 0, 2, 7), TimedRequest((2,), 1, 2), TimedRequest((0, 3), 2, 5, 1)]
    f = tmp_path / "out.jsonl"
    trace_io.write_trace(seq, f)
    _, back = trace_io.read_trace(f)
    assert back == seq


def test_read_empty_file_is_rejected(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text("\n")
    with pytest.raises(ValueError):
        trace_io.read_trace(f)


# --- raw hash ids (Bailian) are interned into prefix-unique ids -------------------------------


def test_intern_gives_one_block_per_prefix() -> None:
    # raw id 2 appears under raw 1 and under raw 3: two different prefixes, two different blocks
    assert trace_io.intern_prefix_ids([(1, 2), (3, 2)]) == [(1, 2), (3, 4)]


def test_intern_keeps_shared_prefixes_shared() -> None:
    assert trace_io.intern_prefix_ids([(7, 8, 9), (7, 8)]) == [(1, 2, 3), (1, 2)]


def test_read_raw_trace_needs_intern(tmp_path: Path) -> None:
    f = tmp_path / "raw.jsonl"
    f.write_text(
        '{"timestamp": 0, "hash_ids": [1, 2]}\n{"timestamp": 1, "hash_ids": [3, 2]}\n'
    )
    with pytest.raises(trace_io.ParentRuleError):
        trace_io.read_trace(f)
    uni, seq = trace_io.read_trace(f, intern=True)
    assert [r.blocks for r in seq] == [(1, 2), (3, 4)]
    assert uni.parent == {1: None, 2: 1, 3: None, 4: 3}


def test_output_length_sets_the_duration_when_no_end_is_given(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text('{"timestamp": 0, "hash_ids": [0], "output_length": 5}\n')
    _, seq = trace_io.read_trace(f, ticks_per_token=2, base=1)
    assert (seq[0].start, seq[0].end) == (0, 11)
