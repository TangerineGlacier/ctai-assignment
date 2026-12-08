from collections.abc import Collection

import pytest
from reference import NoOpPolicy, SmallestLeaf

from prefixadv.cache import CacheError
from prefixadv.model import BlockId, CostModel, Instance, TimedRequest, Universe
from prefixadv.simulator import simulate
from prefixadv.timing import sequential, with_durations

U = Universe.chains(2, 2, 0)  # session A is 0-1, session B is 2-3


class Recorder(SmallestLeaf):
    def reset(self, instance: Instance, seed: int) -> None:
        super().reset(instance, seed)
        self.log: list[tuple] = []

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        self.log.append(("start", t, request.blocks, hit_len))

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self.log.append(("admit", t, block, depth))

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        self.log.append(("choose", t, tuple(sorted(leaves))))
        return super().choose_victim(t, leaves)

    def on_evict(self, block: BlockId) -> None:
        self.log.append(("evict", block))

    def on_end(self, t: int, request: TimedRequest) -> None:
        self.log.append(("end", t, request.blocks))


def test_hooks_fire_in_order() -> None:
    p = Recorder()
    simulate(p, sequential([(0, 1), (2,)]), Instance(U, 2, CostModel()))
    assert p.log == [
        ("start", 0, (0, 1), 0),
        ("admit", 0, 0, 1),
        ("admit", 0, 1, 2),
        ("end", 0, (0, 1)),
        ("start", 1, (2,), 0),
        ("choose", 1, (1,)),
        ("evict", 1),
        ("admit", 1, 2, 1),
        ("end", 1, (2,)),
    ]


def test_counts_add_up() -> None:
    seq = with_durations([(0, 1), (2, 3), (0,), (0, 1), (2,)], [1, 2, 1, 3, 1])
    r = simulate(SmallestLeaf(), seq, Instance(U, 3, CostModel(1, 1)), check=True)
    assert r.block_hits + r.block_misses == sum(len(x.blocks) for x in seq)
    assert sum(r.per_request_cost) == r.cost
    assert r.overflow_blocks == 0


def test_hits_are_pinned_before_eviction() -> None:
    # K=2: the third request hits 0 and needs room for 1. SmallestLeaf would pick 0 if it
    # could, so it only gets this right if the hit was pinned first.
    p = Recorder()
    r = simulate(p, sequential([(2,), (0,), (0, 1)]), Instance(U, 2, CostModel()), check=True)
    assert r.per_request_cost == [1, 1, 1]
    assert ("choose", 2, (2,)) in p.log


def test_a_victim_that_is_not_a_leaf_raises() -> None:
    class Bad(NoOpPolicy):
        name = "bad"

        def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
            return 0  # an inner block

    with pytest.raises(CacheError):
        simulate(Bad(), sequential([(0, 1), (2, 3)]), Instance(U, 2, CostModel()))


def test_request_longer_than_k_overflows() -> None:
    u = Universe.chains(1, 5)
    r = simulate(SmallestLeaf(), sequential([(0, 1, 2, 3, 4)]), Instance(u, 3, CostModel()))
    assert r.cost == 5
    assert r.overflow_blocks == 2


def test_overflow_when_everything_is_pinned() -> None:
    # Two long-running requests pin 4 blocks with K=3: the second pays for 3 but caches only 2.
    seq = [TimedRequest((0, 1), 0, 5), TimedRequest((2, 3), 1, 5)]
    r = simulate(SmallestLeaf(), seq, Instance(U, 3, CostModel()), check=True)
    assert r.cost == 4
    assert r.overflow_blocks == 1


def test_non_path_requests_are_rejected() -> None:
    with pytest.raises(ValueError):
        simulate(SmallestLeaf(), sequential([(1,)]), Instance(U, 2, CostModel()))


def test_delayed_reuse_with_holes_is_refused() -> None:
    with pytest.raises(ValueError, match="rule 14"):
        simulate(SmallestLeaf(), sequential([(0,)]),
                 Instance(U, 2, CostModel(), "delayed", holes=True))  # fmt: skip
