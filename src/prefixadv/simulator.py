"""The event loop over request starts and ends (plan §2.2 rules 1-9, §3.2).

Concurrency lives here, not in policies: the simulator keeps the pin counts, so the leaf set
a policy sees already excludes every block an in-flight request is using.

`choose_victim` gets the cache's live leaf set, not a copy, so an eviction costs O(1) on top
of the policy's own choice however many leaves there are. A policy must only read it during
the call: never mutate it or keep a reference.

The `t` passed to policy hooks is the index of the current start event (plan §4), so all
blocks of one request share one access time. `on_end` gets the index of the latest start.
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
    if instance.holes:
        raise NotImplementedError("caches with holes (stretch B) are not simulated yet")
    uni, cost_of = instance.universe, instance.cost.cost
    for i, r in enumerate(seq):
        if not uni.is_path(r.blocks):
            raise ValueError(f"request {i} is not a root-to-block path: {r.blocks}")

    cache = PrefixCache(uni, instance.capacity)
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
            n = len(blocks)
            h = cache.hit_length(blocks)
            for b in blocks[:h]:  # pin the hits first so eviction cannot take them
                cache.pin(b)
            policy.on_start(t, req, h)

            missing = n - h
            while cache.free < missing and cache.has_leaves():
                leaves = cache.leaf_view  # live set, not a copy: O(1) per eviction
                victim = policy.choose_victim(t, leaves)
                if victim not in leaves:
                    raise CacheError(
                        f"policy {policy.name!r} chose {victim}, which is not an evictable leaf"
                    )
                cache.evict(victim)
                policy.on_evict(victim)
                evictions += 1

            admitted = min(missing, cache.free)  # rule 9: the shallowest that fit
            for b in blocks[h : h + admitted]:
                cache.admit(b)
                cache.pin(b)
                policy.on_admit(t, b, uni.depth[b])
            pinned_by[i] = blocks[: h + admitted]

            paid = sum(cost_of(d) for d in range(h + 1, n + 1))
            per_request[i] = paid
            hits += h
            misses += missing
            overflow += missing - admitted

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
