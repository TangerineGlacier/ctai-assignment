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

    With `instance.reuse == "delayed"` (version 2, docs/delayed_reuse.md) a block admitted by a
    miss is pending until the end of the request that computed it (or of an earlier-ending
    request that computed it again), and only resident ready blocks are hits. Recomputing a
    resident pending block is paid for but takes no new slot; the policy sees it through
    `on_hit` when it defines one, as an access that is not a hit.
    """
    delayed = instance.reuse == "delayed"
    if delayed and instance.holes:
        raise ValueError("delayed reuse is defined for prefix-closed caches only (rule 14)")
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
    ready_at: dict[BlockId, int] = {}  # delayed reuse: pending block -> time it becomes ready
    touches = type(policy).on_hit is not Policy.on_hit

    for now, kind, i in events(seq):
        req = seq[i]
        if kind == END:
            for b in pinned_by.pop(i):
                cache.unpin(b)
            policy.on_end(t, req)
        else:
            t += 1
            blocks = req.blocks
            h = cache.hit_length(blocks)
            if delayed:  # rule 5': leading blocks that are resident and ready
                for b in [b for b, r in ready_at.items() if r <= req.start]:
                    del ready_at[b]  # ready now (rule 12)
                h = next((j for j, b in enumerate(blocks[:h]) if b in ready_at), h)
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
            recomputed = tuple(b for b in missed if b in cache)  # delayed: resident, pending
            if recomputed:
                for b in recomputed:
                    cache.pin(b)
                    if touches:
                        policy.on_hit(t, b, depth[b])
                missed_new = tuple(b for b in missed if b not in cache)
            else:
                missed_new = missed

            while cache.free < len(missed_new) and cache.has_leaves():
                leaves = cache.leaf_view  # live set, not a copy: O(1) per eviction
                victim = policy.choose_victim(t, leaves)
                if victim not in leaves:
                    raise CacheError(
                        f"policy {policy.name!r} chose {victim}, which is not an evictable leaf"
                    )
                cache.evict(victim)
                policy.on_evict(victim)
                evictions += 1

            admitted = min(len(missed_new), cache.free)  # rule 9: the shallowest that fit
            for b in missed_new[:admitted]:
                cache.admit(b)
                cache.pin(b)
                policy.on_admit(t, b, depth[b])
            pinned_by[i] = hit + recomputed + missed_new[:admitted]
            if delayed:  # rules 10 and 11
                for b in recomputed:
                    if b in ready_at:
                        ready_at[b] = min(ready_at[b], req.end)
                for b in missed_new[:admitted]:
                    ready_at[b] = req.end

            paid = sum(cost_of(depth[b]) for b in missed)
            per_request[i] = paid
            hits += len(hit)
            misses += len(missed)
            overflow += len(missed_new) - admitted

        if check:
            cache.check_invariants()
            _check_pins(cache, seq, pinned_by)
            for b, ready in ready_at.items():  # entries already ready are dropped lazily
                if ready > now and (b not in cache or not cache.pin_count(b)):
                    raise CacheError(f"pending block {b} is not resident and pinned")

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
