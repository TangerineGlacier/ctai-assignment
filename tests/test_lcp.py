"""N2/N3: the Madsys lcp format (PrefixSim doc/lcp_format.md), read directly in Python.

The fixtures are built byte for byte from the spec, so these run without the real traces."""

import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from prefixadv import trace_io

MAGIC = 0x6C63700000000001
HEADER = 8192


def _header(n_req: int, n_block: int, n_unique: int) -> bytes:
    stat = struct.pack(
        "<11q",  # version, n_req, n_block, n_unique_block, n_session, n_user,
        1, n_req, n_block, n_unique, 1, 0,
        1, 0, 0, 16, 0,  # max_blocks_per_req, first/last complete, block_size, n_type
    )
    stat += b"\0" * 1024  # type_names
    stat += b"\0" * (8000 - len(stat))  # unused tail of the stat block
    h = struct.pack("<2Q", MAGIC, 1) + stat + struct.pack("<21Q", *([0] * 21)) + struct.pack("<Q", MAGIC)
    assert len(h) == HEADER
    return h


REC = struct.Struct("<qqqqqIIIiiii")  # 68 bytes
BLK = struct.Struct("<Qq")  # 16 bytes


def _record(start: int, complete: int, blocks: list[int]) -> bytes:
    rec = REC.pack(start, complete, 0, -1, -1, 1, 0, len(blocks), 0, 4, 0, 0)
    body = b"".join(BLK.pack(b, 0) for b in blocks)
    return rec + body


def _write(path: Path, reqs: list[tuple[int, int, list[int]]], n_unique: int) -> Path:
    n_block = sum(len(b) for _, _, b in reqs)
    data = _header(len(reqs), n_block, n_unique)
    data += b"".join(_record(s, c, b) for s, c, b in reqs)
    path.write_bytes(data)
    return path


THREE = [(0, 2_000, [1, 2]), (1_000, 3_000, [1, 3]), (2_000, 4_000, [4])]


def test_reads_requests_and_blocks(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.lcp", THREE[:2], n_unique=3)
    uni, seq = trace_io.read_lcp(f, tick_us=1_000)
    assert [(r.blocks, r.start, r.end, r.output_length) for r in seq] == [
        ((1, 2), 0, 2, 4), ((1, 3), 1, 3, 4)
    ]
    assert uni.parent == {1: None, 2: 1, 3: 1}


def test_limit_reads_only_the_first_requests(tmp_path: Path) -> None:
    # the header counts are for the whole file, so they are not checked under a limit
    f = _write(tmp_path / "t.lcp", THREE, n_unique=4)
    uni, seq = trace_io.read_lcp(f, tick_us=1_000, limit=2)
    assert [r.blocks for r in seq] == [(1, 2), (1, 3)]
    assert len(uni) == 3


def test_zero_length_request_gets_one_tick(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.lcp", [(5_000, 5_000, [1])], n_unique=1)
    _, seq = trace_io.read_lcp(f, tick_us=1_000)
    assert (seq[0].start, seq[0].end) == (5, 6)


def test_wrong_magic_is_rejected(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.lcp", [(0, 1_000, [1])], n_unique=1)
    raw = bytearray(f.read_bytes())
    raw[0] ^= 0xFF
    f.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="magic"):
        trace_io.read_lcp(f)


def test_request_count_must_match_the_header(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.lcp", [(0, 1_000, [1])], n_unique=1)
    raw = bytearray(f.read_bytes())
    # stat.n_req is the second i64 of the stat block, at offset 16 + 8
    struct.pack_into("<q", raw, 24, 2)
    f.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="n_req"):
        trace_io.read_lcp(f)


@pytest.mark.parametrize("first", [5, 0])
def test_block_ids_must_be_dense(tmp_path: Path, first: int) -> None:
    # ids must be assigned 1, 2, 3 in order of first appearance
    f = _write(tmp_path / "t.lcp", [(0, 1_000, [first])], n_unique=max(first, 1))
    with pytest.raises(ValueError, match="dense"):
        trace_io.read_lcp(f)


def test_truncated_file_is_rejected(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.lcp", [(0, 1_000, [1, 2])], n_unique=2)
    f.write_bytes(f.read_bytes()[:-5])
    with pytest.raises(ValueError):
        trace_io.read_lcp(f)


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd CLI not installed")
def test_reads_zstd_compressed_files(tmp_path: Path) -> None:
    plain = _write(tmp_path / "t.lcp", THREE, n_unique=4)
    zst = tmp_path / "t.lcp.zst"
    subprocess.run(["zstd", "-q", "-f", str(plain), "-o", str(zst)], check=True)
    assert trace_io.read_lcp(zst) == trace_io.read_lcp(plain)
    # stopping early kills zstd without that being reported as a zstd failure
    assert trace_io.read_lcp(zst, limit=1)[1] == trace_io.read_lcp(plain)[1][:1]
