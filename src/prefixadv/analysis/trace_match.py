"""E5, realism, first half: do the E4 patterns occur in real traces? (plan M4, section 8).

E4's patterns were read off 40-request sequences over four sessions. Here they are counted on
trace slices of thousands of requests, with K = multiple x the slice's peak pinned count
(`concurrency.suggest_capacity`). Requests are taken in start order and the cache is not
simulated: both patterns are properties of the request order. Sessions are the root of the
`parent_chat_id` chain (Bailian), or the lcp record's session id or user id (Madsys).

P1, reuse just past K (found against LRU, FIFO and cost_aware). A window of `window` requests
matches when both hold:
- at least `reuse_share` of its repeat block accesses have an LRU stack distance in (K, 1.5K]
  (the stack runs over the whole slice, not only the window);
- at least `stalest_rate` of its counted switches go to the stalest session, and there are at
  least `min_switches` of them. Switching is judged on the window's requests alone, as E4 judges
  a sequence: a switch is counted when the request returns to a session seen earlier in the
  window, other than the previous request's, and there is another such session to choose. The
  candidates are those that also have this or a later request in the window. (Judged over the
  whole slice instead, one dormant session that returns hours later would always be the
  stalest and would hide an exact round robin.)
`stalest_rate` and `staleness` are also reported slice-wide, over the *open* sessions (an
earlier and a later or this request anywhere in the slice); `window_*` are the in-window ones
that decide a match. In heavily interleaved traces few windows have `min_switches` counted
switches (`eligible_windows`), and the null orders fewer still.
The reuse condition alone is close to circular (it is LRU's near-miss mass). Because huge shared
prefixes are reused at tiny distances and dilute block shares, the share is also reported among
reuses beyond K, and per request (the distance of the deepest block seen before).

P2, stale hot blocks next to a two-session working set (found against LFU). Hot-idle blocks are
those with at least `count` accesses before the window and none inside it, H their number. A
window of `window` requests matches when it has exactly two sessions, its F distinct blocks fit
in K, and F > K - H. H counts every access since the slice began, while LFU forgets a block's
count on eviction, so H is an upper bound on what LFU could be holding. `window: "footprint"`
rows take, at sampled positions, the longest run of requests whose blocks fit in K, and report
H/K there.

Each measure is also computed on two kinds of reordered slice (K unchanged): "shuffled" puts
whole requests in a random order, "interleaved" randomises which session comes next but keeps
each session's requests in order.

`run_config` writes one row per (trace, multiple, pattern, window, count), `part: "patterns"`,
with `observed` and `null[kind][measure] = {mean, min, max}`. `status` "undefined" means the
slice has no session with two requests, so the session conditions cannot be evaluated (their
measures are null, not zero). `match_share` is matches over the number of disjoint windows.
"""

from __future__ import annotations

import json
import random
import struct
import time
from bisect import bisect_left, insort
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from prefixadv import durations, trace_io
from prefixadv.analysis.e1 import _is_int, _is_lcp, capacities
from prefixadv.analysis.plots import select

if TYPE_CHECKING:
    from prefixadv.experiments import Config

Chains = Sequence[np.ndarray]  # per request, its block ids shallowest first
NULLS = ("shuffled", "interleaved")
P1_DEFAULTS = {"windows": [40, 200], "reuse_share": 0.3, "stalest_rate": 0.5, "min_switches": 5}
P2_DEFAULTS = {"windows": [8, 20], "counts": [4, 16], "samples": 200}


# --- loading --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trace:
    """A slice in start order (file order on equal starts, rule 3). Block ids are dense, one
    per prefix, and each request is stored as an int64 array to keep long traces small."""

    blocks: list[np.ndarray]
    starts: list[int]
    ends: list[int]
    sessions: list[int]


def _in_start_order(
    blocks: list[np.ndarray], starts: list[int], ends: list[int], sessions: list[int]
) -> Trace:
    order = sorted(range(len(starts)), key=starts.__getitem__)  # stable
    return Trace(*([column[i] for i in order] for column in (blocks, starts, ends, sessions)))


def load_jsonl(
    path: Path,
    requests: int,
    *,
    session: str = "chat",
    tick_seconds: float | None = None,
    intern: bool = True,
    ticks_per_token: int | None = None,
    base: int = 1,
) -> Trace:
    """The first `requests` records of a JSONL trace, with `trace_io.read_trace`'s time rules.
    Ids are always interned per prefix (plan §2.1), which only renames ids that already are."""
    if not intern:
        raise ValueError("trace matching always interns prefix ids: drop 'intern: false'")
    ids: dict[int, int] = {}
    root: dict[int, int] = {}  # chat_id -> the first chat of its parent chain
    blocks, starts, ends, sessions = [], [], [], []
    with Path(path).open() as f:
        for line_no, line in enumerate(f, 1):
            if len(blocks) == requests:
                break
            if not line.strip():
                continue
            rec = json.loads(line)
            chain, parent = [], 0
            for raw in rec["hash_ids"]:
                if not 0 <= raw < 1 << 40:
                    raise ValueError(f"{path}: hash id {raw} is outside 0 .. 2^40")
                parent = ids.setdefault((parent << 40) | raw, len(ids) + 1)
                chain.append(parent)
            if not chain:
                raise ValueError(f"{path}: a request has no blocks")

            # trace_io's rule: without tick_seconds a time must already be a whole tick
            start = trace_io._tick(rec["timestamp"], "timestamp", line_no, tick_seconds)
            if "end_timestamp" in rec:
                end = trace_io._tick(rec["end_timestamp"], "end_timestamp", line_no, tick_seconds)
            elif ticks_per_token is not None:
                out_len = rec.get("output_length", 0)
                end = start + durations.from_output_length([out_len], ticks_per_token, base)[0]
            else:
                end = start + 1
            if end <= start:
                raise ValueError(f"{path}: a request ends ({end}) before it starts ({start})")
            if session == "chat":
                chat, before = rec["chat_id"], rec.get("parent_chat_id", -1)
                root[chat] = root.get(before, chat)
                sessions.append(root[chat])
            elif session == "user":
                sessions.append(rec["user_id"])
            else:
                raise ValueError(f"session must be 'chat' or 'user', got {session!r}")
            blocks.append(np.array(chain, dtype=np.int64))
            starts.append(start)
            ends.append(end)
    if not blocks:
        raise ValueError(f"{path} has no requests")
    return _in_start_order(blocks, starts, ends, sessions)


def load_lcp(path: Path, requests: int, *, session: str = "chat", tick_us: int = 1) -> Trace:
    """The first `requests` records of an lcp trace. "chat" sessions are the record's session
    id (every `parent_chat_id` link in freeinference stays inside one), "user" its user id.
    Times are read as in `trace_io.read_lcp`, and the parent rule is checked."""
    if session not in ("chat", "user"):
        raise ValueError(f"session must be 'chat' or 'user', got {session!r}")
    field = 5 if session == "chat" else 6
    entry = np.dtype([("block", "<u8"), ("next", "<i8")])
    blocks, starts, ends, sessions = [], [], [], []
    parent = np.full(1024, -1, dtype=np.int64)  # -1: not seen, 0: a root
    stream, proc = trace_io._open_lcp(Path(path))
    read_to_end = False  # stays False if we stop at `requests` or on an error
    try:
        header = stream.read(trace_io._LCP_HEADER)
        if len(header) != trace_io._LCP_HEADER:
            raise ValueError(f"{path}: not an lcp file (shorter than the header)")
        start_magic, version = struct.unpack_from("<2Q", header, 0)
        end_magic = struct.unpack_from("<Q", header, trace_io._LCP_HEADER - 8)[0]
        if start_magic != trace_io.LCP_MAGIC or end_magic != trace_io.LCP_MAGIC:
            raise ValueError(f"{path}: not an lcp file (bad magic)")
        if version != 1:
            raise ValueError(f"{path}: record layout version {version} is not supported")
        while len(blocks) < requests:
            head = stream.read(trace_io._LCP_REQ.size)
            if not head:
                read_to_end = True
                break
            if len(head) != trace_io._LCP_REQ.size:
                raise ValueError(f"{path}: truncated request record")
            record = trace_io._LCP_REQ.unpack(head)
            body = stream.read(record[7] * entry.itemsize)
            if len(body) != record[7] * entry.itemsize or not body:
                raise ValueError(f"{path}: truncated or empty request")
            chain = np.frombuffer(body, dtype=entry)["block"].astype(np.int64)
            top = int(chain.max())
            if top >= len(parent):
                grown = np.full(2 * top, -1, dtype=np.int64)
                grown[: len(parent)] = parent
                parent = grown
            above = np.concatenate(([0], chain[:-1]))
            new = parent[chain] == -1
            parent[chain[new]] = above[new]
            if not np.array_equal(parent[chain], above):
                raise trace_io.ParentRuleError(f"{path}: a block has two parents")
            start = record[0] // tick_us
            blocks.append(chain)
            starts.append(start)
            ends.append(max(record[1] // tick_us, start + 1))
            sessions.append(record[field])
    finally:
        if proc is not None and not read_to_end:
            proc.kill()  # before closing the pipe, so zstd dies by signal, not by an error
        stream.close()
        status = proc.wait() if proc is not None else 0
    # only a full read can blame zstd; otherwise we stopped it, or the real error is raised
    if read_to_end and status != 0:
        raise ValueError(f"zstd failed on {path} (exit status {status})")
    if not blocks:
        raise ValueError(f"{path} has no requests")
    return _in_start_order(blocks, starts, ends, sessions)


def universe_size(chains: Chains) -> int:
    """One more than the largest block id."""
    return max(int(c.max()) for c in chains) + 1


def peak_pinned(trace: Trace) -> int:
    """`concurrency.suggest_capacity` over arrays: the largest number of distinct blocks pinned
    at any start (ends before starts at equal ticks)."""
    pins = np.zeros(universe_size(trace.blocks), dtype=np.int32)
    ending = sorted(range(len(trace.ends)), key=trace.ends.__getitem__)
    done = distinct = peak = 0
    for chain, start in zip(trace.blocks, trace.starts):
        while done < len(ending) and trace.ends[ending[done]] <= start:
            gone = trace.blocks[ending[done]]
            pins[gone] -= 1
            distinct -= int(np.count_nonzero(pins[gone] == 0))
            done += 1
        distinct += int(np.count_nonzero(pins[chain] == 0))
        pins[chain] += 1
        peak = max(peak, distinct)
    return peak


# --- P1: reuse distance and switching -------------------------------------------------------


def reuse_distances(chains: Chains) -> Iterator[np.ndarray]:
    """Per request, the LRU stack distances of its blocks seen before, shallowest first. The
    same numbers as `patterns.reuse_distances`, for chains of a prefix tree.

    A request that uses a block uses all its ancestors, so the blocks whose last use is request
    j are always the deepest `left[j]` blocks of j. A block at depth d among them therefore has
    distance (blocks last used after j) + d - (length of j - left[j])."""
    last = np.full(universe_size(chains), -1, dtype=np.int64)  # block -> its last request
    n = len(chains)
    width = 256
    left = np.zeros(n, dtype=np.int64)
    sums = np.zeros(n // width + 1, dtype=np.int64)  # of `left`, in buckets of `width`
    length = np.array([len(c) for c in chains], dtype=np.int64)
    for t, chain in enumerate(chains):
        previous = last[chain]
        seen = previous >= 0
        out = np.empty(0, dtype=np.int64)
        if seen.any():
            js, where = np.unique(previous[seen], return_inverse=True)
            low = int(js[0]) // width
            later = np.zeros(t // width - low + 2, dtype=np.int64)  # sums of later buckets
            later[:-1] = np.cumsum(sums[low : t // width + 1][::-1])[::-1]
            after = np.array(
                [
                    later[j // width - low + 1] + left[j + 1 : (j // width + 1) * width].sum()
                    for j in js.tolist()
                ],
                dtype=np.int64,
            )
            depth = np.nonzero(seen)[0] + 1
            out = (after + left[js] - length[js])[where] + depth
            moved = np.bincount(where, minlength=len(js))
            left[js] -= moved
            np.subtract.at(sums, js // width, moved)
        yield out
        left[t] = len(chain)
        sums[t // width] += len(chain)
        last[chain] = t


@dataclass(frozen=True)
class Reuse:
    """Per request counts of one slice order at one capacity K."""

    repeats: np.ndarray  # blocks seen before
    beyond: np.ndarray  # of those, at distance > K
    band: np.ndarray  # of those, at distance in (K, 1.5K]
    deep_band: np.ndarray  # 1 if the deepest block seen before is in the band


def reuse_counts(chains: Chains, caps: Sequence[int]) -> list[Reuse]:
    n = len(chains)
    repeats = np.zeros(n, dtype=np.int64)
    counts = np.zeros((len(caps), 3, n), dtype=np.int64)  # beyond, band, deep band
    for t, d in enumerate(reuse_distances(chains)):
        if not len(d):
            continue
        repeats[t] = len(d)
        for i, k in enumerate(caps):
            over = d > k
            counts[i, 0, t] = over.sum()
            counts[i, 1, t] = (over & (2 * d <= 3 * k)).sum()
            counts[i, 2, t] = bool(k < d[-1] and 2 * d[-1] <= 3 * k)
    return [Reuse(repeats, *counts[i]) for i in range(len(caps))]


@dataclass(frozen=True)
class Switches:
    """Per request: whether it is a counted switch, whether it went to the stalest candidate,
    and its staleness (1 the stalest candidate, 0 the freshest). Sessions with many requests
    are returned to often and so are rarely stale, so judge staleness against the null orders,
    not against 0.5."""

    counted: np.ndarray
    stalest: np.ndarray
    staleness: np.ndarray


def switches(sessions: Sequence[int]) -> Switches:
    n = len(sessions)
    remaining = Counter(sessions)
    last: dict[int, int] = {}
    idle: list[int] = []  # the last request index of every open session, sorted
    counted, stalest = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    staleness = np.zeros(n)
    previous = None
    for t, s in enumerate(sessions):
        if s in last and s != previous:
            # the previous session is not a candidate; if still open it is the freshest
            others = len(idle) - bool(remaining[previous])
            if others > 1:
                rank = bisect_left(idle, last[s])  # candidates idle longer than s
                counted[t] = True
                stalest[t] = rank == 0
                staleness[t] = 1 - rank / (others - 1)
        if s in last:
            del idle[bisect_left(idle, last[s])]
        remaining[s] -= 1
        last[s] = t
        if remaining[s]:
            insort(idle, t)
        previous = s
    return Switches(counted, stalest, staleness)


def _ratio(a: float, b: float) -> float | None:
    return float(a) / float(b) if b else None


def window_switches(sessions: Sequence[int], window: int) -> Switches:
    """`switches` of each disjoint window on its own, concatenated (partial window dropped)."""
    n = len(sessions) // window * window
    parts = [switches(sessions[a : a + window]) for a in range(0, n, window)]
    if not parts:
        return Switches(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0))
    return Switches(
        *(
            np.concatenate([getattr(p, name) for p in parts])
            for name in ("counted", "stalest", "staleness")
        )
    )


def p1_measures(
    reuse: Reuse,
    sessions: Sequence[int],
    sw: Switches,
    window: int,
    *,
    reuse_share: float,
    stalest_rate: float,
    min_switches: int,
) -> dict[str, Any]:
    """P1 over the disjoint windows of one slice order (a last partial window is dropped).
    `sw` is `switches(sessions)`, reported slice-wide; matching uses `window_switches`."""
    windows = len(reuse.repeats) // window
    need_reuse, need_stale = Fraction(str(reuse_share)), Fraction(str(stalest_rate))

    def sums(x: np.ndarray) -> list[int]:
        return x[: windows * window].reshape(windows, window).sum(axis=1).tolist()

    def passes(part: Sequence[int], whole: Sequence[int], need: Fraction) -> np.ndarray:
        return np.array([w > 0 and Fraction(p, w) >= need for p, w in zip(part, whole)], bool)

    has_repeat = reuse.repeats > 0
    local = window_switches(sessions, window)
    counted = sums(local.counted)
    in_reuse = passes(sums(reuse.band), sums(reuse.repeats), need_reuse)
    in_request = passes(sums(reuse.deep_band), sums(has_repeat), need_reuse)
    eligible = np.array([c >= min_switches for c in counted], bool)
    in_stale = eligible & passes(sums(local.stalest), counted, need_stale)
    total = int(reuse.repeats.sum())
    switched = int(sw.counted.sum())
    return {
        "windows": windows,
        "eligible_windows": int(eligible.sum()),
        "reuse_windows": int(in_reuse.sum()),
        "request_reuse_windows": int(in_request.sum()),
        "stale_windows": int(in_stale.sum()),
        "matches": int((in_reuse & in_stale).sum()),
        "request_matches": int((in_request & in_stale).sum()),
        "match_share": _ratio((in_reuse & in_stale).sum(), windows),
        "repeat_accesses": total,
        "beyond_share": _ratio(reuse.beyond.sum(), total),
        "band_share": _ratio(reuse.band.sum(), total),
        "band_of_beyond": _ratio(reuse.band.sum(), reuse.beyond.sum()),
        "request_band_share": _ratio(reuse.deep_band.sum(), has_repeat.sum()),
        "switches": switched,
        "stalest_rate": _ratio(sw.stalest.sum(), switched),
        "staleness": _ratio(sw.staleness.sum(), switched),
        "window_switches": int(local.counted.sum()),
        "window_stalest_rate": _ratio(local.stalest.sum(), local.counted.sum()),
        "window_staleness": _ratio(local.staleness.sum(), local.counted.sum()),
    }


# --- P2: stale hot blocks next to two sessions ----------------------------------------------


class _Hot:
    """Access counts of the requests before a position that only moves forward."""

    def __init__(self, chains: Chains, count: int, size: int) -> None:
        self.chains, self.count = chains, count
        self.accesses = np.zeros(size, dtype=np.int64)
        self.hot = 0  # blocks with at least `count` accesses
        self.position = 0

    def advance(self, position: int) -> None:
        for chain in self.chains[self.position : position]:
            self.accesses[chain] += 1
            self.hot += int(np.count_nonzero(self.accesses[chain] == self.count))
        self.position = max(self.position, position)

    def window(self, used: np.ndarray) -> tuple[int, int]:
        """(F, H) for a window with these distinct blocks starting at the position."""
        return len(used), self.hot - int(np.count_nonzero(self.accesses[used] >= self.count))


def two_session_starts(sessions: Sequence[int], window: int) -> list[int]:
    """The positions s >= 1 whose next `window` requests belong to exactly two sessions."""
    inside: Counter[int] = Counter(sessions[1 : 1 + window])
    out = []
    for s in range(1, len(sessions) - window + 1):
        if len(inside) == 2:
            out.append(s)
        if s + window < len(sessions):
            inside[sessions[s]] -= 1
            if not inside[sessions[s]]:
                del inside[sessions[s]]
            inside[sessions[s + window]] += 1
    return out


def sample_positions(n: int, samples: int) -> list[int]:
    """Up to `samples` positions spread evenly over 1 .. n - 1."""
    return sorted({1 + i * (n - 1) // samples for i in range(samples)}) if n > 1 else []


def p2_measures(
    chains: Chains,
    sessions: Sequence[int],
    capacity: int,
    window: int,
    count: int,
    samples: int,
) -> dict[str, Any]:
    """P2 over one slice order. `matches` counts disjoint matching windows, taken greedily from
    the left; `alternating_matches` those whose session changes at least window / 2 times. The
    `sampled_*` measures ignore sessions: how full of stale hot blocks the cache could be, and
    how often the footprint condition alone holds."""
    n, size = len(chains), universe_size(chains)
    candidates = two_session_starts(sessions, window)
    hot = _Hot(chains, count, size)
    matches = alternating = fitting = free = 0
    for s in candidates:
        if s < free:
            continue
        hot.advance(s)
        used = np.unique(np.concatenate(chains[s : s + window]))
        f, h = hot.window(used)
        if f > capacity:
            continue
        fitting += 1
        if f + h > capacity:
            matches += 1
            changes = sum(a != b for a, b in zip(sessions[s : s + window], sessions[s + 1 : s + window]))  # fmt: skip
            alternating += 2 * changes >= window
            free = s + window
    hot = _Hot(chains, count, size)
    shares, crowded = [], []
    for s in sample_positions(n - window + 1, samples):
        hot.advance(s)
        f, h = hot.window(np.unique(np.concatenate(chains[s : s + window])))
        shares.append(min(h, capacity) / capacity)
        crowded.append(f <= capacity < f + h)
    windows = n // window
    return {
        "windows": windows,
        "two_session_starts": len(candidates),
        "two_session_fitting": fitting,
        "matches": matches,
        "alternating_matches": alternating,
        "match_share": _ratio(matches, windows),
        "sampled_hot_idle_over_k": _ratio(sum(shares), len(shares)),
        "sampled_crowded_share": _ratio(sum(crowded), len(crowded)),
    }


def p2_footprint(
    chains: Chains,
    sessions: Sequence[int],
    capacity: int,
    count: int,
    samples: int,
) -> dict[str, Any]:
    """At sampled positions, the longest run of requests whose distinct blocks fit in K: its
    length, its sessions and H/K, the hot blocks it never touches."""
    n, size = len(chains), universe_size(chains)
    hot = _Hot(chains, count, size)
    mark = np.zeros(size, dtype=bool)
    runs, shares, kinds = [], [], []
    for s in sample_positions(n, samples):
        hot.advance(s)
        taken: list[np.ndarray] = []
        distinct, e = 0, s
        while e < n:
            new = chains[e][~mark[chains[e]]]
            if distinct + len(new) > capacity:
                break
            mark[new] = True
            taken.append(new)
            distinct += len(new)
            e += 1
        if e == n or e == s:
            for new in taken:
                mark[new] = False
            continue  # the slice ended before the cache was full: not a whole window
        used = np.concatenate(taken)
        _, h = hot.window(used)
        mark[used] = False
        runs.append(e - s)
        shares.append(min(h, capacity) / capacity)
        kinds.append(len(set(sessions[s:e])))
    return {
        "windows": len(runs),
        "window_requests": _ratio(sum(runs), len(runs)),
        "window_sessions": _ratio(sum(kinds), len(runs)),
        "two_session_share": _ratio(sum(k == 2 for k in kinds), len(runs)),
        "sampled_hot_idle_over_k": _ratio(sum(shares), len(shares)),
    }


# --- null orders ----------------------------------------------------------------------------


def null_order(sessions: Sequence[int], kind: str, rng: random.Random) -> list[int]:
    """A reordering of the requests, as indices into the slice."""
    order = list(range(len(sessions)))
    if kind == "shuffled":
        rng.shuffle(order)
        return order
    if kind != "interleaved":
        raise ValueError(f"unknown null {kind!r}; known: {NULLS}")
    queues: dict[int, list[int]] = {}
    for i in reversed(order):
        queues.setdefault(sessions[i], []).append(i)
    labels = list(sessions)
    rng.shuffle(labels)
    return [queues[s].pop() for s in labels]


# --- the experiment -------------------------------------------------------------------------

Key = tuple[float, int, str, int | str, int | None]  # multiple, K, pattern, window, count


def measure(
    chains: Chains,
    sessions: Sequence[int],
    caps: Mapping[float, int],
    p1: Mapping[str, Any],
    p2: Mapping[str, Any],
) -> dict[Key, dict[str, Any]]:
    """Every pattern measure of one slice order, at every capacity."""
    out: dict[Key, dict[str, Any]] = {}
    sw = switches(sessions)
    rules = {k: p1[k] for k in ("reuse_share", "stalest_rate", "min_switches")}
    for (multiple, k), reuse in zip(caps.items(), reuse_counts(chains, list(caps.values()))):
        for window in p1["windows"]:
            out[multiple, k, "p1", window, None] = p1_measures(reuse, sessions, sw, window, **rules)
        for count in p2["counts"]:
            for window in p2["windows"]:
                out[multiple, k, "p2", window, count] = p2_measures(
                    chains, sessions, k, window, count, p2["samples"]
                )
            out[multiple, k, "p2", "footprint", count] = p2_footprint(
                chains, sessions, k, count, p2["samples"]
            )
    return out


# measures that say nothing when no session ever returns
_SESSION_MEASURES = {
    "p1": ("eligible_windows", "stale_windows", "matches", "request_matches", "match_share",
           "stalest_rate", "staleness", "window_switches", "window_stalest_rate",
           "window_staleness"),
    "p2": ("two_session_starts", "two_session_fitting", "matches", "alternating_matches",
           "match_share", "two_session_share"),
}  # fmt: skip


def _spread(draws: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for name in draws[0] if draws else ():
        xs = [d[name] for d in draws if d[name] is not None]
        out[name] = {"mean": sum(xs) / len(xs), "min": min(xs), "max": max(xs)} if xs else None
    return out


def match_trace(
    trace: Trace,
    multiples: Sequence[float],
    *,
    p1: Mapping[str, Any] | None = None,
    p2: Mapping[str, Any] | None = None,
    seeds: int = 10,
    seed: int = 0,
) -> Iterator[dict[str, Any]]:
    """The rows of one slice, without the trace's own labels."""
    p1 = {**P1_DEFAULTS, **(p1 or {})}
    p2 = {**P2_DEFAULTS, **(p2 or {})}
    peak = peak_pinned(trace)
    caps = dict(zip(multiples, capacities(peak, multiples)))
    per_session = Counter(trace.sessions)
    multi = sum(v > 1 for v in per_session.values())
    observed = measure(trace.blocks, trace.sessions, caps, p1, p2)
    nulls: dict[str, list[dict[Key, dict[str, Any]]]] = {}
    for kind in NULLS:
        rng = random.Random(f"{seed}/{kind}")
        nulls[kind] = []
        for _ in range(seeds):
            order = null_order(trace.sessions, kind, rng)
            nulls[kind].append(
                measure(
                    [trace.blocks[i] for i in order],
                    [trace.sessions[i] for i in order],
                    caps,
                    p1,
                    p2,
                )
            )
    for key, values in observed.items():
        multiple, capacity, pattern, window, count = key
        null = {kind: _spread([d[key] for d in draws]) for kind, draws in nulls.items()}
        if not multi:
            for name in _SESSION_MEASURES[pattern]:
                for block in (values, *null.values()):
                    if name in block:
                        block[name] = None
        yield {
            "multiple": multiple,
            "capacity": capacity,
            "peak_pinned": peak,
            "requests": len(trace.blocks),
            "block_accesses": sum(len(c) for c in trace.blocks),
            "sessions": len(per_session),
            "multi_request_sessions": multi,
            "pattern": pattern,
            "window": window,
            "count": count,
            "status": "ok" if multi else "undefined",
            "observed": values,
            "null": null,
            "seeds": seeds,
            "seed": seed,
            **({"thresholds": {k: v for k, v in p1.items() if k != "windows"}}
               if pattern == "p1" else {}),
        }  # fmt: skip


def _check_run(run: Mapping[str, Any]) -> None:
    from prefixadv.experiments import ConfigError, _keys  # experiments imports this module

    if not run:
        raise ConfigError("trace matching needs a 'run' mapping in its config")
    optional = {"read_trace", "read_lcp", "p1", "p2", "seeds", "seed"}
    _keys(dict(run), {"slices", "multiples"}, optional, "run")
    if not isinstance(run["slices"], list) or not run["slices"]:
        raise ConfigError("run: 'slices' must be a non-empty list")
    for i, sl in enumerate(run["slices"], start=1):
        if not isinstance(sl, dict):
            raise ConfigError(f"slice {i}: must be a mapping")
        _keys(sl, {"name", "path", "requests"}, {"read", "session"}, f"slice {i}")
        if not _is_int(sl["requests"]) or sl["requests"] < 1:
            raise ConfigError(f"slice {i}: 'requests' must be a positive integer")
        _is_lcp(Path(sl["path"]))
        if sl.get("session", "chat") not in ("chat", "user"):
            raise ConfigError(f"slice {i}: 'session' must be 'chat' or 'user'")
    labels = [(_label(sl), sl.get("session", "chat")) for sl in run["slices"]]
    if len(set(labels)) != len(labels):
        raise ConfigError(f"run: two slices share a label, rename one: {labels}")
    mults = run["multiples"]
    if (not isinstance(mults, list) or not mults
            or not all(isinstance(m, int | float) and m > 0 for m in mults)):  # fmt: skip
        raise ConfigError("run: 'multiples' must be a non-empty list of positive numbers")
    for key, defaults in (("p1", P1_DEFAULTS), ("p2", P2_DEFAULTS)):
        if not isinstance(run.get(key, {}), dict):
            raise ConfigError(f"run: {key!r} must be a mapping")
        _keys(dict(run.get(key, {})), set(), set(defaults), f"run.{key}")
    if not _is_int(run.get("seeds", 10)) or run.get("seeds", 10) < 1:
        raise ConfigError("run: 'seeds' must be a positive integer")
    if not _is_int(run.get("seed", 0)):
        raise ConfigError("run: 'seed' must be an integer")


def _label(sl: Mapping[str, Any]) -> str:
    """The slice's name in rows and figures; its own read arguments tell duration models apart."""
    own = "".join(f" {k}={v}" for k, v in sorted(sl.get("read", {}).items()))
    return f"{sl['name']}[:{sl['requests']}]{own}"


def run_config(config: Config) -> None:
    """Count both patterns as `config.run` describes: slices (name, path, requests, optional
    read arguments and session key), multiples, read_trace, read_lcp, p1, p2, seeds, seed."""
    run = config.run
    _check_run(run)
    config.results.parent.mkdir(parents=True, exist_ok=True)
    with config.results.open("w") as out:
        for sl in run["slices"]:
            began = time.perf_counter()
            path = Path(sl["path"])
            lcp = _is_lcp(path)
            read = {**run.get("read_lcp" if lcp else "read_trace", {}), **sl.get("read", {})}
            session = sl.get("session", "chat")
            loader = load_lcp if lcp else load_jsonl
            trace = loader(path, sl["requests"], session=session, **read)
            head = {
                "experiment": config.experiment,
                "part": "patterns",
                "trace": _label(sl),
                "session_key": session,
                "read": read,
            }
            for row in match_trace(
                trace,
                run["multiples"],
                p1=run.get("p1"),
                p2=run.get("p2"),
                seeds=run.get("seeds", 10),
                seed=run.get("seed", 0),
            ):
                out.write(json.dumps({**head, **row}) + "\n")
                out.flush()
            print(f"{head['trace']} ({session}): {time.perf_counter() - began:.1f}s", flush=True)


# --- the figure -----------------------------------------------------------------------------

_PANELS = (
    ("p1", "band_share", "P1 part: repeat accesses at distance in (K, 1.5K]"),
    ("p1", "window_stalest_rate", "P1 part: in-window switches to the stalest session"),
    ("p1", "match_share", "P1: share of windows matching both"),
    ("p2", "match_share", "P2: share of windows matching"),
)


def pattern_frequency(rows: Iterable[Mapping], where: Mapping[str, Any] | None = None) -> Figure:
    """Per trace, observed against the two null orders (mean, with the range over seeds). Drawn
    at one capacity multiple, P1 window, P2 window and P2 count: by default the smallest
    multiple, windows 40 and 20 and count 4 where present; `where` narrows the rows."""
    picked = select([r for r in rows if r.get("part") == "patterns"], where)
    if not picked:
        raise ValueError(f"no pattern rows match {dict(where or {})}")

    def prefer(values: Iterable[Any], want: Any) -> Any:
        found = set(values)
        return want if want in found else min(found, key=str)

    multiple = min(r["multiple"] for r in picked)
    picked = [r for r in picked if r["multiple"] == multiple]
    traces = list(dict.fromkeys((r["trace"], r["session_key"]) for r in picked))
    names = [t if key == "chat" else f"{t} by {key}" for t, key in traces]
    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, (pattern, name, title) in zip(fig.subplots(2, 2).flat, _PANELS):
        mine = [r for r in picked if r["pattern"] == pattern and r["window"] != "footprint"]
        if not mine:
            ax.set_visible(False)
            continue
        window = prefer((r["window"] for r in mine), 40 if pattern == "p1" else 20)
        mine = [r for r in mine if r["window"] == window]
        count = prefer((r["count"] for r in mine), 4)
        mine = [r for r in mine if r["count"] == count]
        by = {(r["trace"], r["session_key"]): r for r in mine}
        for offset, series in ((-0.27, "observed"), (0.0, "shuffled"), (0.27, "interleaved")):
            xs, heights, low, high = [], [], [], []
            for x, trace in enumerate(traces):
                row = by.get(trace)
                if row is None:
                    continue
                if series == "observed":
                    value = row["observed"][name]
                    spread = None if value is None else (value, value, value)
                else:
                    s = row["null"][series].get(name)
                    spread = None if s is None else (s["mean"], s["min"], s["max"])
                if spread is None:
                    if series == "shuffled":
                        ax.annotate("n/a", (x, 0), ha="center", va="bottom", fontsize="small")
                    continue
                xs.append(x + offset)
                heights.append(spread[0])
                low.append(max(0.0, spread[0] - spread[1]))
                high.append(max(0.0, spread[2] - spread[0]))
            ax.bar(xs, heights, width=0.27, yerr=[low, high], label=series, capsize=2)
        if not any(patch.get_height() for patch in ax.patches):  # empty axes must not mislead
            ax.text(0.5, 0.5, "zero in every trace and null order", transform=ax.transAxes,
                    ha="center", va="center", fontsize="small")  # fmt: skip
        elif pattern == "p2" and any(
            r["observed"]["matches"]
            and all(r["null"][kind]["two_session_starts"]["max"] == 0 for kind in NULLS)
            for r in mine
        ):
            ax.text(0.02, 0.95, "null orders form no two-session windows,\nso their zeros "
                    "only reflect session bursts", transform=ax.transAxes, va="top",
                    fontsize="x-small")  # fmt: skip
        detail = f"K = {multiple} x peak"
        if pattern == "p2":
            detail += f", window {window}, count {count}"
        elif name != "band_share":
            detail += f", window {window}"
        ax.set_title(f"{title}\n({detail})", fontsize="small")
        ax.set_xticks(range(len(traces)), names, rotation=25, ha="right", fontsize="x-small")
        ax.set_xlim(-0.5, len(traces) - 0.5)
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", alpha=0.3)
    fig.axes[0].legend(fontsize="small")
    return fig


PLOTS = {"e5_patterns": pattern_frequency}
