"""Replay ten small timed sequences in our simulator and in PrefixSim, and compare (N7).

    python scripts/prefixsim_parity.py

Three columns per case and policy:

- ours:      prefixadv.simulator.simulate with the registered "lru"/"fifo" policy, or the
             test-only RefLRU/RefFIFO stand-ins from tests/reference.py until those land;
- emulated:  a small Python model of PrefixSim's serve loop (src/simulator.cpp, doc/design.md);
- prefixsim: the real binary, when external/PrefixSim/_build/bin/prefixsim exists.

The script exits with status 1 if the real binary disagrees with the emulation on hits,
misses, skipped requests, recompute cost or evictions, because then the explanations in
docs/prefixsim_parity.md, which lean on the emulation, need revisiting. The emulation is only
that cross-check (and what the tests run on a clone without the binary); it is not a PrefixSim
reimplementation, so keep it to LRU, FIFO and what the binary reports.
See that doc for what each case is for and why the columns differ.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from prefixadv.model import CostModel, Instance, TimedRequest
from prefixadv.policies.base import Policy, available, make_policy
from prefixadv.simulator import SimResult, simulate
from prefixadv.trace_io import build_universe

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "external" / "PrefixSim" / "_build" / "bin"
OUT = ROOT / "experiments" / "results" / "prefixsim_parity"

# --- the ten cases -------------------------------------------------------------------------


def T(blocks: Sequence[int], start: int, end: int) -> TimedRequest:
    return TimedRequest(tuple(blocks), start, end)


def seq_of(paths: Sequence[Sequence[int]]) -> list[TimedRequest]:
    """One request at a time: request i runs over [i, i + 1)."""
    return [T(p, i, i + 1) for i, p in enumerate(paths)]


@dataclass(frozen=True)
class Case:
    name: str
    what: str
    capacity: int
    seq: list[TimedRequest]
    cost: tuple[int, int] = (1, 0)  # PrefixSim's linear:A,B, cost A + B*p at 0-based position p


def _mixed() -> list[TimedRequest]:
    """A seeded mix of overlapping requests over three sessions sharing a one-block root."""
    rng = random.Random(7)
    paths = [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 4], [0, 4, 5], [0, 4, 5, 6],
             [0, 7], [0, 7, 8], [0, 7, 8, 9]]  # fmt: skip
    out, start = [], 0
    for _ in range(14):
        start += rng.randint(0, 2)
        out.append(T(rng.choice(paths), start, start + rng.randint(1, 4)))
    return out


CASES = [
    Case("C1 sequential-fits", "no overlap, no eviction: a sanity check", 8,
         seq_of([[1, 2, 3], [1, 2, 4], [1, 2, 3], [5, 6]])),
    Case("C2 sequential-pressure", "no overlap, two sessions thrash a 4-block cache", 4,
         seq_of([[1, 2, 3], [4, 5], [1, 2, 3], [4, 5, 6], [1, 2]])),
    Case("C3 fifo-orphan", "FIFO evicts a root and keeps its children", 3,
         seq_of([[1], [1, 2], [1, 2, 3], [9], [1, 2]])),
    Case("C4 recency-at-completion", "a long request's blocks look old to us, new to PrefixSim",
         4, [T([1, 2], 0, 10), T([3, 4], 1, 2), T([5, 6], 11, 12), T([1, 2], 13, 14)]),
    Case("C5 served-at-completion", "B finishes before A, so PrefixSim credits A with B's blocks",
         8, [T([1, 2, 3], 0, 10), T([1, 2], 1, 3)]),
    Case("C6 arrives-before-registration", "B arrives while A is still running", 8,
         [T([1, 2, 3], 0, 10), T([1, 2, 4], 5, 15)]),
    Case("C7 concurrency-overflow", "in-flight pins fill our cache; PrefixSim has no in-flight",
         2, [T([1, 2], 0, 10), T([3, 4], 1, 2), T([3, 4], 3, 4)]),
    Case("C8 oversized-request", "a 3-block request in a 2-block cache", 2,
         seq_of([[1, 2, 3], [1, 2, 3], [1, 2]])),
    Case("C9 gap-hit-position-cost", "FIFO leaves a gap; position cost weighs where it is", 3,
         seq_of([[1], [1, 2], [1, 2, 3], [9], [1, 2, 3]]), cost=(1, 1)),
    Case("C10 mixed", "seeded overlapping mix over three sessions", 6, _mixed()),
]  # fmt: skip

# --- our side ------------------------------------------------------------------------------


def our_policy(name: str) -> Policy:
    """The registered policy, or the test-only stand-in until Tejas's policies land."""
    if name in available():
        return make_policy(name)
    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    from reference import RefFIFO, RefLRU

    return {"lru": RefLRU, "fifo": RefFIFO}[name]()


def our_cost_model(cost: tuple[int, int]) -> CostModel:
    """PrefixSim's A + B*p (0-based p) is our a + b*d (1-based d) with a = A - B, b = B."""
    a, b = cost
    return CostModel(a - b, b)


def run_ours(case: Case, policy: str) -> SimResult:
    uni = build_universe(r.blocks for r in case.seq)
    inst = Instance(uni, case.capacity, our_cost_model(case.cost))
    return simulate(our_policy(policy), case.seq, inst, check=True)


def our_per_request_hits(case: Case, res: SimResult) -> list[int]:
    """Leading hits per request, recovered from what each paid (every block costs >= 1)."""
    cm = our_cost_model(case.cost)
    out = []
    for r, paid in zip(case.seq, res.per_request_cost):
        n = len(r.blocks)
        out.append(
            next(h for h in range(n + 1) if sum(cm.cost(d) for d in range(h + 1, n + 1)) == paid)
        )
    return out


# --- PrefixSim, emulated -------------------------------------------------------------------


@dataclass
class Emulated:
    hits: int = 0
    misses: int = 0
    skipped: int = 0
    evictions: int = 0
    total_cost: int = 0
    recompute_cost: int = 0
    per_request_hits: list[int | None] = field(default_factory=list)  # file order


def emulate_prefixsim(
    seq: Sequence[TimedRequest], capacity: int, policy: str, cost: tuple[int, int] = (1, 0)
) -> Emulated:
    """PrefixSim's serve loop for LRU and FIFO, pinning on, deepest-first replay.

    Requests are served one at a time in completion order (ties in file order). Each is
    skipped if it has more distinct blocks than the cache; otherwise every resident block
    counts as a hit, wherever it sits (phase 1); the queue tail is evicted, stepping over the
    request's own blocks, until the misses fit (phase 2); then the blocks are touched
    deepest first, a hit moving to the head under LRU only, a miss inserted at the head."""
    a, b = cost
    out = Emulated(per_request_hits=[None] * len(seq))
    queue: OrderedDict[int, None] = OrderedDict()  # first = tail (next victim), last = head
    for i in sorted(range(len(seq)), key=lambda i: (seq[i].end, i)):
        blocks = seq[i].blocks
        alpha = set(blocks)
        if len(alpha) > capacity:
            out.skipped += 1
            continue
        hit = [blk in queue for blk in blocks]
        costs = [a + b * p for p in range(len(blocks))]
        out.hits += sum(hit)
        out.misses += len(blocks) - sum(hit)
        out.total_cost += sum(costs)
        out.recompute_cost += sum(c for c, h in zip(costs, hit) if not h)
        out.per_request_hits[i] = sum(hit)

        missing = {blk for blk, h in zip(blocks, hit) if not h}
        needed = len(missing) - (capacity - len(queue))
        while needed > 0:
            victim = next(blk for blk in queue if blk not in alpha)
            del queue[victim]
            out.evictions += 1
            needed -= 1
        for blk in reversed(blocks):
            if blk in queue:
                if policy == "lru":
                    queue.move_to_end(blk)
            else:
                queue[blk] = None
    return out


# --- PrefixSim, the real binary ------------------------------------------------------------


def write_prefixsim_jsonl(seq: Sequence[TimedRequest], path: Path) -> None:
    """PrefixSim's JSONL: `timestamp` is the completion time and `timestamp_arrival` the
    arrival (our write_trace uses `timestamp` for the start), sorted by completion as lcp
    requires. Block ids are shifted by one so none is 0."""
    with Path(path).open("w") as f:
        for i in sorted(range(len(seq)), key=lambda i: (seq[i].end, i)):
            r = seq[i]
            rec = {"timestamp": r.end, "timestamp_arrival": r.start,
                   "hash_ids": [blk + 1 for blk in r.blocks], "output_length": r.output_length}  # fmt: skip
            f.write(json.dumps(rec) + "\n")


def parse_results(text: str) -> dict[str, dict[str, float]]:
    """The RESULT lines of a prefixsim run, by algorithm."""
    out: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        if not line.startswith("RESULT "):
            continue
        kv = dict(re.findall(r"(\w+)=(\S+)", line))
        out[kv["algo"]] = {k: (float(v) if "." in v else int(v)) for k, v in kv.items()
                           if re.fullmatch(r"-?[\d.]+", v)}  # fmt: skip
    return out


def run_prefixsim(case: Case, slug: str) -> dict[str, dict[str, float]]:
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl, lcp = OUT / f"{slug}.jsonl", OUT / f"{slug}.lcp"
    write_prefixsim_jsonl(case.seq, jsonl)
    subprocess.run([BIN / "traceConvLLM", "--input", jsonl, "--output", lcp],
                   check=True, capture_output=True)  # fmt: skip
    a, b = case.cost
    cost = "uniform" if case.cost == (1, 0) else f"linear:{a},{b}"
    run = subprocess.run(
        [BIN / "prefixsim", "--trace", f"{lcp}.zst", "--cache-size", str(case.capacity),
         "--algo", "lru,fifo", "--cost-model", cost],
        check=True, capture_output=True, text=True,
    )  # fmt: skip
    return parse_results(run.stdout)


# --- report --------------------------------------------------------------------------------


def main() -> int:
    have_bin = (BIN / "prefixsim").exists() and (BIN / "traceConvLLM").exists()
    stand_in = [p for p in ("lru", "fifo") if p not in available()]
    print(f"our policies: {'stand-ins RefLRU/RefFIFO' if stand_in else 'registered lru/fifo'}"
          f"{' (provisional)' if stand_in else ''}")  # fmt: skip
    print(f"prefixsim binary: {'found' if have_bin else 'not built, column shows n/a'}\n")
    print(
        "| case | K | policy | ours h/m/ovf | ours hits per req | emulated h/m/skip "
        "| emulated hits per req | prefixsim h/m/skip | ours cost | emulated cost |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    disagree = []
    for case in CASES:
        real = run_prefixsim(case, case.name.split()[0]) if have_bin else {}
        for policy in ("lru", "fifo"):
            ours = run_ours(case, policy)
            emu = emulate_prefixsim(case.seq, case.capacity, policy, case.cost)
            per_emu = ",".join("-" if h is None else str(h) for h in emu.per_request_hits)
            per_ours = ",".join(map(str, our_per_request_hits(case, ours)))
            rcol = "n/a"
            if policy in real:
                r = real[policy]
                rh = round(r["block_hit_ratio"] * r["n_blocks"])
                rcost = round((1 - r["compute_saving_ratio"]) * emu.total_cost)
                got = (rh, r["n_blocks"] - rh, r["n_req_skipped"], rcost, r["n_eviction"])
                if got != (emu.hits, emu.misses, emu.skipped, emu.recompute_cost, emu.evictions):
                    disagree.append(f"{case.name} {policy}")
                rcol = f"{got[0]}/{got[1]}/{got[2]}"
            print(f"| {case.name} | {case.capacity} | {policy} "
                  f"| {ours.block_hits}/{ours.block_misses}/{ours.overflow_blocks} | {per_ours} "
                  f"| {emu.hits}/{emu.misses}/{emu.skipped} | {per_emu} | {rcol} "
                  f"| {ours.cost} | {emu.recompute_cost} |")  # fmt: skip
    if disagree:
        print("\nprefixsim disagrees with the emulation on: " + "; ".join(disagree))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
