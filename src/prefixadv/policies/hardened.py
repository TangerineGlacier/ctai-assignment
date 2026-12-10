"""hardened: LFU with a capped count and dynamic ageing (plan §4, M4; E6).

E2's worst cases are LFU's stale counts: the adversary requests one path a few times, then
works elsewhere, and LFU keeps the old path while it misses on the blocks in use. Two changes
to LFU remove that:

- **Capped count.** A block's count stops at CAP = 2, so it only records whether the block has
  been used again since its admission. A long burst earns no more protection than one reuse.
- **Dynamic ageing** (LFU-DA, Arlitt et al. 2000). A block's priority is set when it is
  accessed, to `age + count`, and `age` rises to the priority of each block evicted. The leaf
  with the lowest priority goes. A block that is no longer accessed keeps its old priority and
  is overtaken once eviction has moved `age` past it, however high its count was.

Neither is enough alone: in the M4 trials a cap without ageing still never forgot a stale path,
and ageing without a cap let a long burst protect it for a long time. With CAP = 1 the rule is
exactly LRU on a prefix-closed cache (not with holes: a hit is stamped before the request's
evictions raise the age, an admission after), so hardened is LRU plus one bit of frequency.

All arithmetic is on integers. Ties go to the older last access, then the deeper block, then
the smaller id, as in lfu.

What this does and does not buy. LFU's ratio keeps growing with the sequence; this rule's did
not in anything we tried, but it is not LRU's equal. On the cycle over m sessions with room for
m - 1 it behaves as LRU does (ratio towards m - 1), and some sequences are much worse for it:
a block used twice outlives blocks used once, and an adversary can exploit that. With m paths
and room for m - 1, the PATTERNS sequences' ratios approach a supremum from below at finite n
-- 3 for m = 3 and 5 for m = 4, where LRU's suprema are 2 and 3 -- never reaching it (verified
finite values: m = 3: 5/2 at n = 40, 30/11 at n = 80, 20/7 at n = 160; m = 4: 33/8 at n = 80,
133/30 at n = 160, 19/4 at n = 320; analysis/hardened_eval.PATTERNS holds the sequences).
Over all request sequences of whole paths, one at a time, those suprema are maximal (a maximum
ratio cycle over this rule's state and OPT's work function, tests/test_hardened.py; with
CAP = 3 the m = 3 value rises to 4). Nothing is proved for partial paths, overlap or larger m.
Random-start local search did not find these sequences, so its ratios for this rule are far
too low. It chose CAP and the design among the M4 candidates, so that choice is not backed by
their true worst cases.
"""

from __future__ import annotations

from collections.abc import Collection

from prefixadv.model import BlockId, Instance, TimedRequest
from prefixadv.policies.base import Policy, register

CAP = 2


@register("hardened")
class Hardened(Policy):
    name = "hardened"
    randomized = False

    def __init__(self) -> None:
        self._depth: dict[BlockId, int] = {}
        self._count: dict[BlockId, int] = {}
        self._priority: dict[BlockId, int] = {}
        self._last: dict[BlockId, int] = {}
        self._age = 0

    def reset(self, instance: Instance, seed: int) -> None:
        self._depth = instance.universe.depth
        self._count = {}
        self._priority = {}
        self._last = {}
        self._age = 0

    def _access(self, t: int, block: BlockId, count: int) -> None:
        self._count[block] = count
        self._priority[block] = self._age + count
        self._last[block] = t

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        for b in request.blocks[:hit_len]:
            self._access(t, b, min(CAP, self._count[b] + 1))

    def on_hit(self, t: int, block: BlockId, depth: int) -> None:
        # holes: a hit past the first miss; delayed reuse: a recomputed pending block
        self._access(t, block, min(CAP, self._count[block] + 1))

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self._access(t, block, min(CAP, 1))

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        priority, last, depth = self._priority, self._last, self._depth
        return min(leaves, key=lambda b: (priority[b], last[b], -depth[b], b))

    def on_evict(self, block: BlockId) -> None:
        # max, because a parent that only now became a leaf can have a priority below the age
        self._age = max(self._age, self._priority.pop(block))
        del self._count[block]
        del self._last[block]

    def clone(self) -> Hardened:
        new = Hardened()
        new._depth = self._depth  # read-only, shared with the instance
        new._count = dict(self._count)
        new._priority = dict(self._priority)
        new._last = dict(self._last)
        new._age = self._age
        return new
