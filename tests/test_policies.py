"""The registered policies (plan §4): lru and fifo against the test-only RefLRU/RefFIFO, then
hand-worked cases for cost_aware, lfu, random_leaf (the ICLR 2026 marking rule) and random,
and clone() on each."""

from __future__ import annotations

from collections.abc import Collection
from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reference import RefFIFO, RefLRU
from test_properties import instances

from prefixadv.model import BlockId, CostModel, Instance, TimedRequest, Universe
from prefixadv.policies.base import Policy, available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import sequential

PAIRS = [("lru", RefLRU), ("fifo", RefFIFO)]


class Recorder(Policy):
    """Wraps a policy and records every victim it picks."""

    def __init__(self, inner: Policy) -> None:
        self.inner = inner
        self.name = inner.name
        self.randomized = inner.randomized
        self.victims: list[BlockId] = []

    def reset(self, instance: Instance, seed: int) -> None:
        self.inner.reset(instance, seed)

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        self.inner.on_start(t, request, hit_len)

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self.inner.on_admit(t, block, depth)

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        v = self.inner.choose_victim(t, leaves)
        self.victims.append(v)
        return v

    def on_evict(self, block: BlockId) -> None:
        self.inner.on_evict(block)

    def on_end(self, t: int, request: TimedRequest) -> None:
        self.inner.on_end(t, request)

    def clone(self) -> Policy:
        raise NotImplementedError


def test_lru_and_fifo_are_registered() -> None:
    assert {"lru", "fifo"} <= set(available())
    assert make_policy("lru").name == "lru"
    assert make_policy("fifo").name == "fifo"


@settings(max_examples=300, deadline=None)
@given(instances(max_requests=12), st.sampled_from(PAIRS))
def test_same_victims_as_the_reference(case: tuple, pair: tuple) -> None:
    inst, seq = case
    name, ref_cls = pair
    ours, ref = Recorder(make_policy(name)), Recorder(ref_cls())
    got = simulate(ours, seq, inst, check=True)
    want = simulate(ref, seq, inst)
    assert ours.victims == ref.victims
    assert got == want


def test_lru_and_fifo_differ_when_a_hit_refreshes() -> None:
    # Three one-block requests a, b, x and room for two. The second a is a hit, so LRU then
    # evicts b for x; FIFO ignores the hit and evicts a, the older admission.
    uni = Universe.chains(3, 1)
    a, b, x = sorted(uni.parent)
    inst = Instance(uni, 2, CostModel())
    seq = sequential([(a,), (b,), (a,), (x,), (a,)])
    assert simulate(make_policy("lru"), seq, inst).cost == 3  # a, b, x miss; a hits twice
    assert simulate(make_policy("fifo"), seq, inst).cost == 4  # a is evicted for x


@pytest.mark.parametrize("name", ["lru", "fifo"])
def test_ties_go_to_the_deeper_block_then_the_smaller_id(name: str) -> None:
    uni = Universe.chains(2, 2)  # two chains, depth 2
    p = make_policy(name)
    p.reset(Instance(uni, len(uni), CostModel()), 0)
    roots = sorted(b for b, d in uni.depth.items() if d == 1)
    deep = sorted(b for b, d in uni.depth.items() if d == 2)
    for b in roots + deep:
        p.on_admit(0, b, uni.depth[b])
    assert p.choose_victim(0, set(roots) | set(deep)) == deep[0]
    assert p.choose_victim(0, set(roots)) == roots[0]


@pytest.mark.parametrize("name", ["lru", "fifo"])
def test_clone_is_independent(name: str) -> None:
    uni = Universe.chains(3, 1)
    a, b, c = sorted(uni.parent)
    p = make_policy(name)
    p.reset(Instance(uni, 3, CostModel()), 0)
    p.on_admit(0, a, 1)
    p.on_admit(1, b, 1)
    q = p.clone()
    q.on_evict(a)
    q.on_admit(2, c, 1)
    assert p.choose_victim(3, {a, b}) == a  # the original still knows a
    assert q.choose_victim(3, {b, c}) == b
    assert q.name == p.name and q.randomized == p.randomized


# cost_aware (plan §4): evict the leaf with the lowest c(depth) / (t - last access + 1);
# ties go to the older last access.


def test_cost_aware_is_registered() -> None:
    assert make_policy("cost_aware").name == "cost_aware"


@settings(max_examples=200, deadline=None)
@given(instances(max_requests=12))
def test_cost_aware_is_lru_under_a_uniform_cost(case: tuple) -> None:
    inst, seq = case
    inst = Instance(inst.universe, inst.capacity, CostModel())
    ours, lru = Recorder(make_policy("cost_aware")), Recorder(make_policy("lru"))
    assert simulate(ours, seq, inst, check=True) == simulate(lru, seq, inst)
    assert ours.victims == lru.victims


def _two_chains_linear_cost() -> tuple[Instance, BlockId, BlockId, BlockId]:
    """Two chains of depth 2 with c(d) = d: returns the instance, root r1 and the chain r2-d2."""
    uni = Universe.chains(2, 2)
    (r1, r2), (_, d2) = (sorted(b for b, d in uni.depth.items() if d == k) for k in (1, 2))
    assert uni.parent[d2] == r2
    return Instance(uni, len(uni), CostModel(0, 1)), r1, r2, d2


def test_cost_aware_evicts_the_cheaper_block() -> None:
    # r1 (cost 1) and d2 (cost 2) were both just admitted: cost_aware drops the cheap root,
    # where LRU's tie-break would take the deeper block.
    inst, r1, r2, d2 = _two_chains_linear_cost()
    for name, want in [("cost_aware", r1), ("lru", d2)]:
        p = make_policy(name)
        p.reset(inst, 0)
        for b in (r1, r2, d2):
            p.on_admit(0, b, inst.universe.depth[b])
        assert p.choose_victim(0, {r1, d2}) == want


def test_cost_aware_trades_cost_against_idle_time() -> None:
    # d2 (cost 2) was last used at t=0, r1 (cost 1) at t=2.
    # At t=3 the scores tie exactly, 2/4 == 1/2, so the older access goes: d2.
    # At t=4 they are 2/5 and 1/3, so the cheaper r1 goes.
    inst, r1, r2, d2 = _two_chains_linear_cost()
    p = make_policy("cost_aware")
    p.reset(inst, 0)
    p.on_admit(0, r2, 1)
    p.on_admit(0, d2, 2)
    p.on_admit(2, r1, 1)
    assert p.choose_victim(3, {r1, d2}) == d2
    assert p.choose_victim(4, {r1, d2}) == r1


@settings(max_examples=300, deadline=None)
@given(
    st.lists(st.tuples(st.integers(1, 4), st.integers(0, 9)), min_size=1, max_size=12),
    st.integers(0, 3),
    st.integers(0, 5),
)
def test_cost_aware_picks_the_exact_fraction_minimum(
    leaves: list[tuple[int, int]], a: int, b: int
) -> None:
    # Random leaves (depth, last access) under c(d) = a + b*d: the victim must be the minimum
    # of the plan's score as an exact Fraction, then the tie-breaks.
    if a + b == 0:
        a = 1
    uni = Universe.chains(len(leaves), 4)
    inst = Instance(uni, len(uni), CostModel(a, b))
    p = make_policy("cost_aware")
    p.reset(inst, 0)
    by_chain = [uni.path(end) for end in sorted(b for b, d in uni.depth.items() if d == 4)]
    chosen = []
    for chain, (d, last) in zip(by_chain, leaves, strict=True):
        blk = chain[d - 1]
        p.on_admit(last, blk, d)
        chosen.append(blk)
    t = 10

    def exact(blk: BlockId) -> tuple[Fraction, int, int, BlockId]:
        d, last = uni.depth[blk], p._last[blk]
        return (Fraction(inst.cost.cost(d), t - last + 1), last, -d, blk)

    assert p.choose_victim(t, set(chosen)) == min(chosen, key=exact)


def test_cost_aware_clone_is_independent() -> None:
    inst, r1, r2, d2 = _two_chains_linear_cost()
    p = make_policy("cost_aware")
    p.reset(inst, 0)
    p.on_admit(0, r2, 1)
    p.on_admit(0, d2, 2)
    p.on_admit(2, r1, 1)
    q = p.clone()
    q.on_start(4, TimedRequest((r2, d2), 4, 5), 2)  # refresh d2 in the clone only
    assert q.choose_victim(4, {r1, d2}) == r1  # 1/3 < 2/1
    assert p.choose_victim(4, {r1, d2}) == r1  # 1/3 < 2/5
    assert p.choose_victim(3, {r1, d2}) == d2  # the original still has d2's old access
    assert q.choose_victim(5, {r1, d2}) == r1  # 1/4 < 2/2


# lfu (plan §4): evict the leaf with the fewest accesses since admission; ties go to the older
# last access.


def test_lfu_is_registered() -> None:
    assert make_policy("lfu").name == "lfu"


def test_lfu_keeps_a_frequent_block_that_lru_drops() -> None:
    # Room for two. a is used twice, b once. x evicts b, so the last a hits (cost 3).
    # LRU evicts a instead (b is more recent), so its last a misses (cost 4).
    uni = Universe.chains(3, 1)
    a, b, x = sorted(uni.parent)
    inst = Instance(uni, 2, CostModel())
    seq = sequential([(a,), (a,), (b,), (x,), (a,)])
    assert simulate(make_policy("lfu"), seq, inst).cost == 3
    assert simulate(make_policy("lru"), seq, inst).cost == 4


def test_lfu_ties_go_to_the_older_last_access() -> None:
    # a and b are each used once; a was used first, so x evicts a.
    uni = Universe.chains(3, 1)
    a, b, x = sorted(uni.parent)
    p = Recorder(make_policy("lfu"))
    simulate(p, sequential([(a,), (b,), (x,)]), Instance(uni, 2, CostModel()))
    assert p.victims == [a]


def test_lfu_forgets_the_count_of_an_evicted_block() -> None:
    # b has 2 accesses. a reaches 3, is evicted and admitted again: it starts from 1, so it
    # is now the victim. If its old count were kept (4), b would be.
    uni = Universe.chains(2, 1)
    a, b = sorted(uni.parent)
    p = make_policy("lfu")
    p.reset(Instance(uni, 2, CostModel()), 0)
    p.on_admit(0, b, 1)
    p.on_start(1, TimedRequest((b,), 1, 2), 1)
    p.on_admit(2, a, 1)
    p.on_start(3, TimedRequest((a,), 3, 4), 1)
    p.on_start(4, TimedRequest((a,), 4, 5), 1)
    p.on_evict(a)
    p.on_admit(5, a, 1)
    assert p.choose_victim(5, {a, b}) == a


def test_lfu_clone_is_independent() -> None:
    uni = Universe.chains(2, 1)
    a, b = sorted(uni.parent)
    p = make_policy("lfu")
    p.reset(Instance(uni, 2, CostModel()), 0)
    p.on_admit(0, a, 1)
    p.on_admit(1, b, 1)
    q = p.clone()
    q.on_start(2, TimedRequest((a,), 2, 3), 1)  # a: 2 accesses in the clone only
    assert q.choose_victim(3, {a, b}) == b
    assert p.choose_victim(3, {a, b}) == a  # tie at 1; a is older


# random_leaf: the ICLR 2026 marking rule (RLT). random: a uniformly random leaf.


def test_random_policies_are_registered_and_randomized() -> None:
    for name in ("random_leaf", "random"):
        p = make_policy(name)
        assert p.name == name and p.randomized


@pytest.mark.parametrize("seed", range(20))
def test_random_leaf_never_evicts_a_marked_block_while_an_unmarked_leaf_exists(seed: int) -> None:
    uni = Universe.chains(4, 1)
    a, b, c, _ = sorted(uni.parent)
    p = make_policy("random_leaf")
    p.reset(Instance(uni, 3, CostModel()), seed)
    for blk in (a, b):  # marks {a, b}
        p.on_start(0, TimedRequest((blk,), 0, 1), 1)
    assert p.choose_victim(1, {a, b, c}) == c


@pytest.mark.parametrize("seed", range(20))
def test_random_leaf_starts_a_new_phase_at_capacity_plus_one_marks(seed: int) -> None:
    # Capacity 2: marking a, b, then c makes three marks, so only c stays marked and a and b
    # can be evicted again.
    uni = Universe.chains(4, 1)
    a, b, c, d = sorted(uni.parent)
    p = make_policy("random_leaf")
    p.reset(Instance(uni, 2, CostModel()), seed)
    for blk in (a, b, c):
        p.on_start(0, TimedRequest((blk,), 0, 1), 1)
    assert p.choose_victim(1, {a, b, c}) in {a, b}
    p.on_start(1, TimedRequest((d,), 1, 2), 0)  # marks {c, d}
    assert p.choose_victim(2, {a, c, d}) == a


@pytest.mark.parametrize("seed", range(20))
def test_random_leaf_with_every_leaf_marked_clears_the_marks(seed: int) -> None:
    uni = Universe.chains(4, 1)
    a, b, c, _ = sorted(uni.parent)
    p = make_policy("random_leaf")
    p.reset(Instance(uni, 3, CostModel()), seed)
    for blk in (a, b):
        p.on_start(0, TimedRequest((blk,), 0, 1), 1)
    assert p.choose_victim(1, {a, b}) in {a, b}  # no unmarked leaf: fall back, do not fail
    # The fallback cleared every mark. Marking c now leaves b as the only unmarked leaf; had
    # b kept its mark, both would be marked and the draw could return c.
    p.on_start(1, TimedRequest((c,), 1, 2), 1)
    assert p.choose_victim(2, {b, c}) == b


def test_random_leaf_beats_lru_on_lrus_worst_loop() -> None:
    # Room for 2, three blocks requested in a loop: LRU always evicts the next one needed and
    # misses every time. The marking rule keeps some hits, so its mean cost over seeds is lower.
    uni = Universe.chains(3, 1)
    blocks = sorted(uni.parent)
    inst = Instance(uni, 2, CostModel())
    seq = sequential([(b,) for b in blocks] * 10)
    lru = simulate(make_policy("lru"), seq, inst).cost
    rlt = [simulate(make_policy("random_leaf"), seq, inst, seed=s).cost for s in range(30)]
    assert lru == len(seq)
    assert sum(rlt) / len(rlt) < lru


@pytest.mark.parametrize("name", ["random_leaf", "random"])
def test_random_policies_depend_only_on_the_seed(name: str) -> None:
    uni = Universe.chains(4, 2)
    inst = Instance(uni, 4, CostModel())
    seq = sequential([uni.path(b) for b in sorted(uni.parent)] * 3)

    def victims(seed: int) -> tuple[BlockId, ...]:
        p = Recorder(make_policy(name))
        simulate(p, seq, inst, seed=seed)
        return tuple(p.victims)

    runs = {s: victims(s) for s in range(10)}
    assert runs == {s: victims(s) for s in runs}  # same seed, same run
    # Different seeds pick different victims. (Costs can still match: the chains are symmetric.)
    assert len(set(runs.values())) > 1


@pytest.mark.parametrize("name", ["random_leaf", "random"])
def test_random_clone_continues_the_same_random_stream(name: str) -> None:
    uni = Universe.chains(6, 1)
    leaves = set(uni.parent)
    p = make_policy(name)
    p.reset(Instance(uni, 6, CostModel()), 7)
    p.choose_victim(0, leaves)
    q = p.clone()
    assert [p.choose_victim(1, leaves) for _ in range(10)] == [
        q.choose_victim(1, leaves) for _ in range(10)
    ]
