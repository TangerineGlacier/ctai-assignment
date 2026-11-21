import pytest

from prefixadv.model import CostModel, Instance, TimedRequest, Universe

# --- SIM-03 CostModel ------------------------------------------------------------------------


def test_uniform_costs_one_everywhere() -> None:
    c = CostModel.parse("uniform")
    assert [c.cost(d) for d in range(1, 6)] == [1, 1, 1, 1, 1]


def test_linear_cost() -> None:
    c = CostModel.parse("linear:1,1")
    assert c.cost(3) == 4
    assert CostModel.parse("linear:2,5").cost(2) == 12


@pytest.mark.parametrize("depth", [0, -1])
def test_depth_is_one_based(depth: int) -> None:
    with pytest.raises(ValueError):
        CostModel().cost(depth)


@pytest.mark.parametrize("spec", ["table:x.csv", "linear:1", "linear:a,b", "cubic"])
def test_bad_cost_specs_raise(spec: str) -> None:
    with pytest.raises(ValueError):
        CostModel.parse(spec)


# --- SIM-04 Universe -------------------------------------------------------------------------


def test_chain_sizes() -> None:
    assert len(Universe.chains(3, 4, 0)) == 12
    assert len(Universe.chains(3, 4, 2)) == 14


def test_chain_ids_are_deterministic() -> None:
    u = Universe.chains(2, 3, 2)
    assert u.path(4) == (0, 1, 2, 3, 4)  # shared 0,1 then session 0 is 2,3,4
    assert u.path(7) == (0, 1, 5, 6, 7)  # session 1 is 5,6,7


def test_deepest_path_has_length_depth_plus_shared() -> None:
    u = Universe.chains(3, 4, 2)
    deepest = max(u.depth, key=lambda b: (u.depth[b], b))
    p = u.path(deepest)
    assert len(p) == 4 + 2
    assert u.parent[p[0]] is None


@pytest.mark.parametrize("args", [(3, 4, 0), (2, 3, 2), (1, 1, 0), (4, 8, 2)])
def test_depth_equals_path_length(args: tuple[int, int, int]) -> None:
    u = Universe.chains(*args)
    for b in u.parent:
        assert u.depth[b] == len(u.path(b))
        assert u.is_path(u.path(b))


def test_is_path_rejects_gaps_and_non_roots() -> None:
    u = Universe.chains(2, 3, 0)
    assert not u.is_path((1, 2))  # does not start at a root
    assert not u.is_path((0, 2))  # skips block 1
    assert not u.is_path(())


def test_inconsistent_depth_raises() -> None:
    with pytest.raises(ValueError):
        Universe({0: None, 1: 0}, {0: 1, 1: 5})


def test_universe_hashes_by_shape() -> None:
    a, b = Universe.chains(2, 2, 1), Universe.chains(2, 2, 1)
    assert a == b and hash(a) == hash(b)
    assert a != Universe.chains(2, 2, 0)


# --- SIM-05 TimedRequest and Instance --------------------------------------------------------


@pytest.mark.parametrize("end", [3, 2])
def test_end_must_follow_start(end: int) -> None:
    with pytest.raises(ValueError):
        TimedRequest((0,), 3, end)


def test_request_needs_blocks_and_stores_a_tuple() -> None:
    with pytest.raises(ValueError):
        TimedRequest((), 0, 1)
    assert TimedRequest([0, 1], 0, 1).blocks == (0, 1)  # type: ignore[arg-type]


def test_reuse_mode_is_checked() -> None:
    u = Universe.chains(2, 2)
    Instance(u, 3, CostModel(), "delayed")
    with pytest.raises(ValueError):
        Instance(u, 3, CostModel(), "sometimes")
    with pytest.raises(ValueError):
        Instance(u, 0, CostModel())


def test_requests_and_instances_go_in_sets() -> None:
    u = Universe.chains(2, 2)
    assert len({TimedRequest((0,), 0, 1), TimedRequest((0,), 0, 1)}) == 1
    assert len({Instance(u, 3, CostModel()), Instance(Universe.chains(2, 2), 3, CostModel())}) == 1
