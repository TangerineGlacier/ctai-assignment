import random

import pytest

from prefixadv.cache import CacheError, PrefixCache
from prefixadv.model import Universe

U = Universe.chains(2, 3, 1)  # shared 0, session 0 is 1-2-3, session 1 is 4-5-6


def test_admit_before_parent_raises() -> None:
    c = PrefixCache(U, 5)
    with pytest.raises(CacheError):
        c.admit(1)


def test_admit_past_capacity_raises() -> None:
    c = PrefixCache(U, 1)
    c.admit(0)
    with pytest.raises(CacheError):
        c.admit(1)


def test_evicting_pinned_or_inner_blocks_raises() -> None:
    c = PrefixCache(U, 5)
    for b in (0, 1, 2):
        c.admit(b)
    with pytest.raises(CacheError):
        c.evict(1)  # has a resident child
    c.pin(2)
    with pytest.raises(CacheError):
        c.evict(2)  # pinned
    with pytest.raises(CacheError):
        c.evict(4)  # not resident


def test_leaves_follow_admit_pin_and_evict() -> None:
    c = PrefixCache(U, 5)
    for b in (0, 1, 4):
        c.admit(b)
    assert c.leaves == {1, 4}
    c.pin(4)
    assert c.leaves == {1}
    c.evict(1)
    assert c.leaves == set()  # 0 still has resident child 4
    c.unpin(4)
    assert c.leaves == {4}
    c.evict(4)
    assert c.leaves == {0}  # evicting a child makes its unpinned parent a leaf


def test_leaf_view_is_live_and_matches_leaves() -> None:
    c = PrefixCache(U, 5)
    view = c.leaf_view
    for b in (0, 1, 4):
        c.admit(b)
    assert view is c.leaf_view  # no copy is made
    assert view == c.leaves == {1, 4}
    c.pin(4)
    assert view == c.leaves == {1}


def test_hit_length_counts_leading_resident_blocks() -> None:
    c = PrefixCache(U, 5)
    for b in (0, 1):
        c.admit(b)
    assert c.hit_length((0, 1, 2, 3)) == 2
    assert c.hit_length((0, 4)) == 1


def test_unpin_without_pin_raises() -> None:
    c = PrefixCache(U, 5)
    c.admit(0)
    with pytest.raises(CacheError):
        c.unpin(0)


@pytest.mark.parametrize("seed", range(20))
def test_leaf_set_always_matches_a_rescan(seed: int) -> None:
    rng = random.Random(seed)
    u = Universe.chains(3, 3, 2)
    c = PrefixCache(u, 6)
    pins: list[int] = []
    for _ in range(300):
        op = rng.random()
        if op < 0.4:
            options = [
                b
                for b in u.parent
                if b not in c and (u.parent[b] is None or u.parent[b] in c)
            ]
            if options and c.free > 0:
                c.admit(rng.choice(sorted(options)))
        elif op < 0.65 and c.has_leaves():
            c.evict(rng.choice(sorted(c.leaves)))
        elif op < 0.85 and len(c):
            b = rng.choice(sorted(c.resident))
            c.pin(b)
            pins.append(b)
        elif pins:
            c.unpin(pins.pop(rng.randrange(len(pins))))
        c.check_invariants()
