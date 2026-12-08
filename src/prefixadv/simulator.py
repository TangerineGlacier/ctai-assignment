"""The event loop over request starts and ends (plan §2.2 rules 1-9, §3.2).

Concurrency lives here, not in policies: the simulator keeps the pin counts, so the leaf set
a policy sees already excludes every block an in-flight request is using.

`choose_victim` gets the cache's live leaf set, not a copy, so an eviction costs O(1) on top
of the policy's own choice however many leaves there are. A policy must only read it during
the call: never mutate it or keep a reference.

The `t` passed to policy hooks is the index of the current start event (plan §4), so all
blocks of one request share one access time. `on_end` gets the index of the latest start.

With `instance.holes` (stretch B, plan §2.7) any unpinned block may be evicted, and a request
pays for every block on its path that is not resident, wherever it sits. `on_start` still gets
the number of leading hits; each hit past the first miss is reported through `on_hit`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from prefixadv.cache import CacheError, PrefixCache
from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy
from prefixadv.timing import END, events


@dataclass
class SimResult:
    cost: int
    block_hits: int
    block_misses: int
    evictions: int
    overflow_blocks: int  # rule 9; always 0 on generated instances
    per_request_cost: list[int] = field(default_factory=list)  # in file order


def simulate(
    policy: Policy,
    seq: Sequence[TimedRequest],
    instance: Instance,
    seed: int = 0,
    check: bool = False,
) -> SimResult:
    """Run the policy over the timed sequence and return what it paid.

    With `check=True` every cache invariant of plan §9 is recomputed after every event.
    """
    if instance.reuse != "immediate":
        raise NotImplementedError("delayed reuse (version 2) is not implemented yet")
    if instance.holes and type(policy).on_hit is Policy.on_hit:
        raise NotImplementedError(
            f"policy {policy.name!r} does not support holes: it must define on_hit"
        )
    uni, cost_of, holes = instance.universe, instance.cost.cost, instance.holes
    depth = uni.depth
    for i, r in enumerate(seq):
        if not uni.is_path(r.blocks):
            raise ValueError(f"request {i} is not a root-to-block path: {r.blocks}")

    cache = PrefixCache(uni, instance.capacity, holes=instance.holes)
    policy.reset(instance, seed)
    pinned_by: dict[int, tuple[BlockId, ...]] = {}  # request index -> blocks it pinned
    per_request = [0] * len(seq)
    hits = misses = evictions = overflow = 0
    t = -1  # index of the current start event

    for _, kind, i in events(seq):
        req = seq[i]
        if kind == END:
            for b in pinned_by.pop(i):
                cache.unpin(b)
            policy.on_end(t, req)
        else:
            t += 1
            blocks = req.blocks
            h = cache.hit_length(blocks)
            if holes:  # hits anywhere on the path; every other block is a miss
                hit = tuple(b for b in blocks if b in cache)
                missed = tuple(b for b in blocks if b not in cache)
            else:  # prefix-closed: the hits are exactly the first h blocks
                hit, missed = blocks[:h], blocks[h:]
            for b in hit:  # pin the hits first so eviction cannot take them
                cache.pin(b)
            policy.on_start(t, req, h)
            for b in hit[h:]:  # only with holes: hits past the first miss
                policy.on_hit(t, b, depth[b])

            while cache.free < len(missed) and cache.has_leaves():
                leaves = cache.leaf_view  # live set, not a copy: O(1) per eviction
                victim = policy.choose_victim(t, leaves)
                if victim not in leaves:
                    raise CacheError(
                        f"policy {policy.name!r} chose {victim}, which is not an evictable leaf"
                    )
                cache.evict(victim)
                policy.on_evict(victim)
                evictions += 1

            admitted = min(len(missed), cache.free)  # rule 9: the shallowest that fit
            for b in missed[:admitted]:
                cache.admit(b)
                cache.pin(b)
                policy.on_admit(t, b, depth[b])
            pinned_by[i] = hit + missed[:admitted]

            paid = sum(cost_of(depth[b]) for b in missed)
            per_request[i] = paid
            hits += len(hit)
            misses += len(missed)
            overflow += len(missed) - admitted

        if check:
            cache.check_invariants()
            _check_pins(cache, seq, pinned_by)

    if check and any(cache.pin_count(b) for b in cache.resident):
        raise CacheError("blocks are still pinned after the last end event")
    return SimResult(sum(per_request), hits, misses, evictions, overflow, per_request)


def _check_pins(
    cache: PrefixCache, seq: Sequence[TimedRequest], pinned_by: dict[int, tuple[BlockId, ...]]
) -> None:
    """Every pin count equals the number of in-flight requests that pinned the block."""
    want: dict[BlockId, int] = {}
    for blocks in pinned_by.values():
        for b in blocks:
            want[b] = want.get(b, 0) + 1
    for b in cache.resident | want.keys():
        if cache.pin_count(b) != want.get(b, 0):
            raise CacheError(
                f"block {b} has pin count {cache.pin_count(b)}, expected {want.get(b, 0)}"
            )
