"""suffix_lru: LRU that keeps suffixes, the stretch B target (plan §2.7, §7 "Stretch B").

With holes (`Instance.holes`) any unpinned block may be evicted, and a request hits every
resident block of its path, not only a resident prefix. A request touches its whole path at one
start, so its blocks share one access time and LRU's tie-break decides which end of the path
goes first. `lru` breaks ties towards the deeper block, as vLLM does (it frees a finished
request's tail blocks first, docs/real_systems.md): it keeps prefixes. suffix_lru breaks them
towards the shallower block: it evicts a path from its root end and keeps the deep suffix, which
a later request can still hit and which costs the most to recompute under a depth-increasing
cost. Recency is unchanged, so the two differ only on ties.

On a prefix-closed cache (no holes) only leaves can go, and the tie-break only orders leaves of
equal access time, shallower first.
"""

from __future__ import annotations

from collections.abc import Collection

from prefixadv.model import BlockId
from prefixadv.policies.base import register
from prefixadv.policies.lru import LRU


@register("suffix_lru")
class SuffixLRU(LRU):
    name = "suffix_lru"
    randomized = False

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        last, depth = self._last, self._depth
        return min(leaves, key=lambda b: (last[b], depth[b], b))

    def clone(self) -> SuffixLRU:
        new = SuffixLRU()
        new._depth = self._depth  # read-only, shared with the instance
        new._last = dict(self._last)
        return new
