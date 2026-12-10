"""Trace files: JSON Lines in, timed requests and a universe out (N3, plan §2.1, §3.2).

A record has `hash_ids` (the request's blocks, shallowest first), `timestamp`, and optionally
`end_timestamp` and `output_length`. Times are whole ticks, or seconds when `tick_seconds` is
given. Without an end, a request lasts one tick, or a duration from its output length (see
`read_trace`). The universe is built from the hash chains, and the parent rule is checked as it
is built: a block has one parent, and it is a root or it is not.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, BinaryIO

from prefixadv import durations
from prefixadv.model import BlockId, Request, TimedRequest, Universe


class ParentRuleError(ValueError):
    """Two chains disagree about where a block sits in the prefix tree."""


def build_universe(chains: Iterable[Request]) -> Universe:
    """The prefix tree formed by the chains. Each chain lists blocks shallowest first.

    Only parents need checking: once every block has one parent, its depth is fixed too."""
    parent: dict[BlockId, BlockId | None] = {}
    depth: dict[BlockId, int] = {}
    for n, chain in enumerate(chains, start=1):
        if not chain:
            raise ValueError(f"chain {n} is empty")
        prev: BlockId | None = None
        for d, b in enumerate(chain, start=1):
            if b in parent and parent[b] != prev:
                raise ParentRuleError(
                    f"block {b} has parent {parent[b]} and also parent {prev} (chain {n})"
                )
            parent[b] = prev
            depth[b] = d
            prev = b
    return Universe(parent, depth)


def to_ticks(seconds: float, tick_seconds: float) -> int:
    """Seconds to the nearest whole tick (half rounds up). Rounding, not flooring, because
    float seconds carry noise: 0.206 / 0.001 is 205.99999999999997."""
    return math.floor(seconds / tick_seconds + 0.5)


def _tick(value: Any, what: str, line: int, tick_seconds: float | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"line {line}: {what} must be a number, got {value!r}")
    if tick_seconds is None:
        if value != int(value):
            raise ValueError(f"line {line}: {what} must be a whole number of ticks, got {value!r}")
        return int(value)
    return to_ticks(value, tick_seconds)


def intern_prefix_ids(chains: Iterable[Sequence[int]]) -> list[Request]:
    """Give every (parent, raw id) pair its own dense id, parent 0 at the root (plan §2.1).

    Raw per-block hashes can repeat under different predecessors, so a raw id alone does not
    name a prefix. Interning keeps one block per prefix, as PrefixSim's converter does. Ids are
    assigned 1, 2, 3, ... in order of first appearance."""
    ids: dict[tuple[int, int], int] = {}
    out: list[Request] = []
    for chain in chains:
        parent = 0
        new: list[BlockId] = []
        for raw in chain:
            key = (parent, raw)
            if key not in ids:
                ids[key] = len(ids) + 1
            parent = ids[key]
            new.append(parent)
        out.append(tuple(new))
    return out


def read_trace(
    path: Path,
    tick_seconds: float | None = None,
    intern: bool = False,
    ticks_per_token: int | None = None,
    base: int = 1,
) -> tuple[Universe, list[TimedRequest]]:
    """Read a JSONL trace. Returns the universe its chains define and the timed requests.

    `intern=True` for traces whose hash ids are raw per-block hashes (Bailian). Without an
    `end_timestamp`, the request lasts `base + ticks_per_token * output_length` ticks when
    `ticks_per_token` is given, and one tick otherwise."""
    chains: list[Sequence[int]] = []
    times: list[tuple[int, int, int]] = []  # (start, end, output_length)
    with Path(path).open() as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"line {n}: not valid JSON ({e})") from e
            for field in ("hash_ids", "timestamp"):
                if field not in rec:
                    raise ValueError(f"line {n}: missing {field}")
            if not rec["hash_ids"]:
                raise ValueError(f"line {n}: hash_ids is empty")
            start = _tick(rec["timestamp"], "timestamp", n, tick_seconds)
            out_len = rec.get("output_length", 0)
            if "end_timestamp" in rec:
                end = _tick(rec["end_timestamp"], "end_timestamp", n, tick_seconds)
            elif ticks_per_token is not None:
                end = start + durations.from_output_length([out_len], ticks_per_token, base)[0]
            else:
                end = start + 1
            if end <= start:
                raise ValueError(f"line {n}: end ({end}) must be after start ({start})")
            chains.append(tuple(rec["hash_ids"]))
            times.append((start, end, out_len))
    if not chains:
        raise ValueError(f"{path} has no requests")

    blocks = intern_prefix_ids(chains) if intern else chains
    seq = [TimedRequest(b, s, e, o) for b, (s, e, o) in zip(blocks, times)]
    return build_universe(blocks), seq


# --- lcp, the binary format of PrefixSim and libCacheSim (plan §2.1) ------------------------------

LCP_MAGIC = 0x6C63700000000001
_LCP_HEADER = 8192
_LCP_REQ = struct.Struct("<qqqqqIIIiiii")  # 68 bytes: times, ids, n_blocks, lengths, turn, type
_LCP_BLOCK = struct.Struct("<Qq")  # 16 bytes: block id, next-access delta


def _open_lcp(path: Path) -> tuple[BinaryIO, subprocess.Popen[bytes] | None]:
    """A binary stream over the file. .zst files go through the zstd CLI so they stream."""
    if str(path).endswith(".zst"):
        proc = subprocess.Popen(["zstd", "-dc", "-q", str(path)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        return proc.stdout, proc
    return open(path, "rb"), None


def read_lcp(
    path: Path, tick_us: int = 1, limit: int | None = None
) -> tuple[Universe, list[TimedRequest]]:
    """Read an lcp (or .lcp.zst) trace, streaming. Times are microseconds, floored to ticks of
    `tick_us`. Block ids are already dense and positional, so the universe follows from the
    request chains. `TimedRequest.user` is the record's user_id, 0 when the trace has none.

    A request whose start and completion fall in the same tick lasts one tick, so ends always
    come after starts. `limit` reads only the first n requests, for trying things out; a full
    Madsys trace is hundreds of millions of block entries."""
    if tick_us < 1:
        raise ValueError(f"tick_us must be at least 1, got {tick_us}")
    stream, proc = _open_lcp(Path(path))
    read_to_end = False  # stays False if we stop at `limit` or on an error
    try:
        head = stream.read(_LCP_HEADER)
        if len(head) != _LCP_HEADER:
            raise ValueError(f"{path}: shorter than the {_LCP_HEADER}-byte header")
        start_magic, version = struct.unpack_from("<2Q", head, 0)
        end_magic = struct.unpack_from("<Q", head, _LCP_HEADER - 8)[0]
        if start_magic != LCP_MAGIC or end_magic != LCP_MAGIC:
            raise ValueError(f"{path}: bad magic, not an lcp file")
        if version != 1:
            raise ValueError(f"{path}: record layout version {version} is not supported")
        # the stat block starts at 16: version, n_req, n_block, n_unique_block, ...
        n_req, n_block, n_unique = struct.unpack_from("<3q", head, 24)

        seq: list[TimedRequest] = []
        seen_max = 0
        total_blocks = 0
        while limit is None or len(seq) < limit:
            rec_bytes = stream.read(_LCP_REQ.size)
            if not rec_bytes:
                break
            if len(rec_bytes) != _LCP_REQ.size:
                raise ValueError(f"{path}: truncated request record")
            # offsets 0, 8, ...: start, complete, 3 chat fields, session, user (44), n_blocks, ...
            start_us, complete_us, _, _, _, _, user, n_blocks, _, out_len, _, _ = _LCP_REQ.unpack(
                rec_bytes
            )
            body = stream.read(n_blocks * _LCP_BLOCK.size)
            if len(body) != n_blocks * _LCP_BLOCK.size:
                raise ValueError(f"{path}: truncated block entries")
            blocks: list[int] = []
            for b, _ in _LCP_BLOCK.iter_unpack(body):
                if not 1 <= b <= seen_max + 1:
                    raise ValueError(
                        f"{path}: block id {b} is not dense (expected 1..{seen_max + 1})"
                    )
                seen_max = max(seen_max, b)
                blocks.append(b)
            total_blocks += n_blocks
            start = start_us // tick_us
            end = max(complete_us // tick_us, start + 1)
            seq.append(TimedRequest(tuple(blocks), start, end, out_len, user))

        read_to_end = limit is None or len(seq) < limit
        if limit is None:
            if len(seq) != n_req:
                raise ValueError(f"{path}: header says n_req={n_req}, found {len(seq)}")
            if total_blocks != n_block:
                raise ValueError(f"{path}: header says n_block={n_block}, found {total_blocks}")
            if seen_max != n_unique:
                raise ValueError(f"{path}: header says n_unique_block={n_unique}, found {seen_max}")
            if stream.read(1):
                raise ValueError(f"{path}: trailing bytes after the last request")
    finally:
        if proc is not None and not read_to_end:
            proc.kill()  # before closing the pipe, so zstd dies by signal, not by an error
        stream.close()
        status = proc.wait() if proc is not None else 0
    # only a full read can blame zstd; otherwise we stopped it, or the real error is raised
    if read_to_end and status != 0:
        raise ValueError(f"zstd failed on {path} (exit status {status})")
    if not seq:
        raise ValueError(f"{path} has no requests")
    return build_universe(r.blocks for r in seq), seq


def write_trace(seq: Sequence[TimedRequest], path: Path) -> None:
    """Write requests as JSON Lines in the format read_trace expects."""
    with Path(path).open("w") as f:
        for r in seq:
            rec = {
                "timestamp": r.start,
                "end_timestamp": r.end,
                "hash_ids": list(r.blocks),
                "output_length": r.output_length,
            }
            f.write(json.dumps(rec) + "\n")
