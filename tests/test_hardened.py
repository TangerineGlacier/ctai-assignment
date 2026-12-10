"""hardened (LFU with a capped count and dynamic ageing) and the E6 runner."""

from __future__ import annotations

import copy
import itertools
import json
import random
from fractions import Fraction
from types import SimpleNamespace

import pytest

from prefixadv.adversary.base import alphabet, build, random_legal
from prefixadv.adversary.exhaustive import Exhaustive
from prefixadv.adversary.objective import ratio
from prefixadv.analysis import hardened_eval
from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import fits, sequential


def _flat(n: int) -> Universe:
    """n root blocks, so every resident block is a leaf."""
    return Universe({i: None for i in range(n)}, {i: 1 for i in range(n)})


def _requests(*blocks: int) -> list[TimedRequest]:
    return sequential([(b,) for b in blocks])


def _fed(name: str, instance: Instance, events: list[tuple[str, int, int]]):
    """A policy after a list of (admit | hit | evict, t, block) events."""
    policy = make_policy(name)
    policy.reset(instance, 0)
    for kind, t, b in events:
        if kind == "admit":
            policy.on_admit(t, b, instance.universe.depth[b])
        elif kind == "hit":
            policy.on_hit(t, b, instance.universe.depth[b])
        else:
            policy.on_evict(b)
    return policy


def test_it_is_registered() -> None:
    assert "hardened" in available()
    policy = make_policy("hardened")
    assert policy.name == "hardened" and not policy.randomized


def test_one_reuse_protects_a_block_but_a_burst_protects_it_no_more() -> None:
    inst = Instance(_flat(3), 3, CostModel())
    # block 0 used ten times, then block 1 twice, later: both have the capped count
    events = [("admit", 0, 0)] + [("hit", t, 0) for t in range(1, 10)]
    events += [("admit", 10, 1), ("hit", 11, 1), ("admit", 12, 2)]
    policy = _fed("hardened", inst, events)
    assert policy.choose_victim(13, [0, 1, 2]) == 2  # never reused
    assert policy.choose_victim(13, [0, 1]) == 0  # equal priority: the older last access
    assert _fed("lfu", inst, events).choose_victim(13, [0, 1]) == 1


def test_a_stale_block_is_overtaken_as_blocks_are_evicted() -> None:
    inst = Instance(_flat(6), 3, CostModel())
    events = [("admit", 0, 0), ("hit", 1, 0)]  # priority 2, never touched again
    events += [("admit", 2, 1), ("evict", 2, 1)]  # age 1: new blocks get priority 2
    events += [("admit", 3, 2)]
    assert _fed("hardened", inst, events).choose_victim(4, [0, 2]) == 0
    assert _fed("lfu", inst, events).choose_victim(4, [0, 2]) == 2


def test_the_age_never_falls() -> None:
    inst = Instance(_flat(4), 3, CostModel())
    events = [("admit", 0, 0), ("admit", 1, 1), ("hit", 2, 1)]
    events += [("evict", 3, 1), ("evict", 3, 0)]  # priorities 2, then 1
    assert _fed("hardened", inst, events)._age == 2


def test_ties_go_to_the_deeper_block_then_the_smaller_id() -> None:
    uni = Universe.chains(3, 2)
    inst = Instance(uni, 6, CostModel())
    events = [("admit", 0, b) for b in (0, 1, 2, 3, 4)]
    policy = _fed("hardened", inst, events)
    assert policy.choose_victim(1, [0, 3]) == 3
    assert policy.choose_victim(1, [3, 1]) == 1


def test_lfu_keeps_a_stale_path_that_hardened_drops() -> None:
    inst = Instance(_flat(3), 2, CostModel())
    seq = _requests(*[0] * 6, *[1, 2] * 20)
    lfu = simulate(make_policy("lfu"), seq, inst).cost
    hardened = simulate(make_policy("hardened"), seq, inst).cost
    assert lfu == len(seq) - 5  # misses every request once block 0 is stale
    assert hardened <= 6


@pytest.mark.parametrize("reuse", ["immediate", "delayed"])
def test_cap_one_would_be_lru(monkeypatch: pytest.MonkeyPatch, reuse: str) -> None:
    monkeypatch.setattr("prefixadv.policies.hardened.CAP", 1)
    rng = random.Random(0)
    uni = Universe.chains(3, 4, 1)
    inst = Instance(uni, 8, CostModel(1, 1), reuse=reuse)
    for _ in range(200):
        seq = build(uni, random_legal(rng, uni, alphabet(uni, [1, 2, 4]), 30, 8))
        got = simulate(make_policy("hardened"), seq, inst).per_request_cost
        assert got == simulate(make_policy("lru"), seq, inst).per_request_cost


@pytest.mark.parametrize("reuse, holes", [("immediate", False), ("delayed", False),
                                          ("immediate", True)])  # fmt: skip
def test_every_variant_runs_with_invariants_and_integer_state(reuse: str, holes: bool) -> None:
    rng = random.Random(1)
    uni = Universe.chains(3, 4)
    inst = Instance(uni, 6, CostModel(1, 1), reuse=reuse, holes=holes)
    for _ in range(50):
        seq = build(uni, random_legal(rng, uni, alphabet(uni, [1, 2, 4]), 30, 6))
        policy = make_policy("hardened")
        simulate(policy, seq, inst, check=True)
        state = [*policy._count.values(), *policy._priority.values(), policy._age]
        assert all(type(v) is int for v in state)
        assert set(policy._count.values()) <= {1, 2}


def test_clone_is_independent_and_carries_the_age() -> None:
    uni = Universe.chains(4, 1)
    inst = Instance(uni, 3, CostModel())
    events = [("admit", 0, 0), ("hit", 1, 0), ("admit", 2, 1), ("evict", 3, 1), ("admit", 3, 2)]
    original = _fed("hardened", inst, events)
    copy = original.clone()
    assert (copy._age, copy._count, copy._priority, copy._last) == (
        original._age, original._count, original._priority, original._last)  # fmt: skip
    for policy in (original, copy):
        assert policy.choose_victim(4, [0, 2]) == 0

    def state() -> tuple:
        return (original._age, dict(original._count), dict(original._priority),
                dict(original._last))  # fmt: skip

    before = state()
    copy.on_hit(4, 2, 1)
    copy.on_evict(0)
    assert state() == before


def test_relabelling_sessions_never_changes_the_cost() -> None:
    """What exhaustive search's session pruning relies on."""
    uni = Universe.chains(3, 2)
    inst = Instance(uni, 3, CostModel(1, 1))
    every = [build(uni, m) for m in itertools.product(alphabet(uni, [1]), repeat=5)]
    truth = max(ratio("hardened", s, inst).ratio for s in every if fits(s, 3))
    (found,) = Exhaustive(keep=1).search("hardened", inst, 5, [1], 10**6, 0)
    assert found.result.ratio == truth >= Fraction(1)


def _tiny_trace(path) -> None:
    lines = [{"timestamp": i, "end_timestamp": i + 0.5, "hash_ids": [1, 2 + i % 3]}
             for i in range(12)]  # fmt: skip
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))


def _tiny_run(trace) -> dict:
    return {
        "policies": ["lfu", "hardened", "lru"],
        "search": {
            "universes": [[3, 2, 0]],
            "capacities": [3],
            "lengths": [6, 8],
            "costs": ["uniform"],
            "durations": [[1]],
            "methods": ["local_search"],
            "budgets": [30],
            "seeds": [0],
            "workers": 1,
        },
        "traces": {
            "slices": [{"name": "tiny", "path": str(trace), "requests": 12}],
            "multiples": [1, 2],
            "read_trace": {"tick_seconds": 0.5},
            "workers": 1,
        },
    }


def test_e6_writes_both_kinds_of_row_and_both_figures(tmp_path) -> None:
    trace = tmp_path / "tiny.jsonl"
    _tiny_trace(trace)
    results = tmp_path / "e6.jsonl"
    hardened_eval.run_config(SimpleNamespace(run=_tiny_run(trace), results=results))
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert {r["experiment"] for r in rows} == {"E6"}
    assert sum(r["kind"] == "ratio" for r in rows) == 6
    assert sum(r["kind"] == "trace" for r in rows) == 6
    assert sum(r["kind"] == "pattern" for r in rows) == 12  # 2 orders x 2 lengths x 3 policies
    worst_panel = hardened_eval.e6_worst_ratio(rows).axes[0]
    assert sum(line.get_linestyle() == "--" for line in worst_panel.lines) == 3  # one per policy
    assert (tmp_path / "e6.search.jsonl").exists()
    # _tiny_run lists lru, the E6 baseline both figures need
    for kind, plot in hardened_eval.PLOTS.items():
        assert plot(rows, where=None).axes, kind


def test_e6_refuses_a_bad_run_before_searching(tmp_path) -> None:
    run = _tiny_run(tmp_path / "missing.jsonl")
    with pytest.raises(ValueError, match="not found"):
        hardened_eval.run_config(SimpleNamespace(run=run, results=tmp_path / "e6.jsonl"))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("sessions, n, hardened, lru", [
    (3, 40, Fraction(5, 2), Fraction(7, 4)),
    (4, 80, Fraction(33, 8), Fraction(5, 2)),
])  # fmt: skip
def test_there_are_sequences_far_worse_for_hardened_than_for_lru(
    sessions: int, n: int, hardened: Fraction, lru: Fraction
) -> None:
    search = {"universes": [[sessions, 2, 0]], "costs": ["uniform"], "lengths": [n]}
    got = {(r["pattern"], r["policy"]): Fraction(r["ratio_exact"])
           for r in hardened_eval.pattern_rows(search, ["hardened", "lru"])}  # fmt: skip
    assert got["reuse_cycle", "hardened"] == hardened > sessions - 1  # past LRU's supremum
    assert got["reuse_cycle", "lru"] == lru
    assert got["cycle", "hardened"] == got["cycle", "lru"]


def _paging_graph(name: str, m: int) -> tuple[int, list[tuple[int, int, int, int]]]:
    """Every reachable (policy state, OPT work function) of paging m one-block paths with room
    for m - 1, and its edges (from, to, policy cost, OPT cost)."""
    inst = Instance(_flat(m), m - 1, CostModel())
    inf = m + 1

    def step(policy, resident: set[int], r: int) -> tuple:
        policy, resident = policy.clone(), set(resident)
        miss = r not in resident
        if not miss:
            policy.on_hit(m, r, 1)
        else:
            if len(resident) == m - 1:
                victim = policy.choose_victim(m, resident)
                policy.on_evict(victim)
                resident.remove(victim)
            policy.on_admit(m, r, 1)
            resident.add(r)
        # only the order of access times matters: renumber them 0.. so the states are finite
        policy._last = {b: i for i, b in enumerate(sorted(resident, key=policy._last.get))}
        return policy, resident, int(miss)

    def key(policy, work: tuple[int, ...]) -> tuple:
        age, priority = getattr(policy, "_age", 0), getattr(policy, "_priority", {})
        count = getattr(policy, "_count", {})
        return work, tuple((b, count.get(b), priority.get(b, age) - age) for b in policy._last)

    policy, resident = make_policy(name), set()
    policy.reset(inst, 0)
    for b in range(m - 1):
        policy, resident, _ = step(policy, resident, b)
    work = tuple(0 if b == m - 1 else inf for b in range(m))  # work[b]: OPT's cost with b out
    ids = {key(policy, work): 0}
    states = [(policy, resident, work)]
    edges = []
    for i, (policy, resident, work) in enumerate(states):  # grows while it is walked
        for r in range(m):
            after, now_in, cost = step(policy, resident, r)
            new = [inf if b == r else min(work[b], work[r] + 1) for b in range(m)]
            low = min(new)
            new = tuple(w if w >= inf else w - low for w in new)
            k = key(after, new)
            if k not in ids:
                ids[k] = len(states)
                states.append((after, now_in, new))
            edges.append((i, ids[k], cost, low))
    return len(states), edges


def _has_cycle_above(n: int, edges: list, ratio_: Fraction) -> bool:
    """Whether some cycle has policy cost / OPT cost above `ratio_` (Bellman-Ford, longest)."""
    a, b = ratio_.numerator, ratio_.denominator
    weighted = [(u, v, cost * b - opt * a) for u, v, cost, opt in edges]
    best, parent = [0] * n, [-1] * n
    for round_ in range(n):
        changed = False
        for u, v, w in weighted:
            if best[u] + w > best[v]:
                best[v], parent[v], changed = best[u] + w, u, True
        if not changed:
            return False
        if round_ % 8 == 7:  # a cycle of parents is a positive cycle: stop early
            seen = [-1] * n
            for start in range(n):
                x = start
                while x != -1 and seen[x] == -1:
                    seen[x], x = start, parent[x]
                if x != -1 and seen[x] == start:
                    return True
    return True


@pytest.mark.parametrize("name, cap, m, supremum", [
    ("lru", 2, 3, 2),
    ("hardened", 2, 3, 3),
    ("hardened", 3, 3, 4),
    pytest.param("lru", 2, 4, 3, marks=pytest.mark.slow),
    pytest.param("hardened", 2, 4, 5, marks=pytest.mark.slow),
])  # fmt: skip
def test_the_worst_ratio_over_all_whole_path_sequences(
    monkeypatch: pytest.MonkeyPatch, name: str, cap: int, m: int, supremum: int
) -> None:
    monkeypatch.setattr("prefixadv.policies.hardened.CAP", cap)
    n, edges = _paging_graph(name, m)
    assert not _has_cycle_above(n, edges, Fraction(supremum))
    assert _has_cycle_above(n, edges, supremum - Fraction(1, 100))


@pytest.mark.parametrize("sessions, supremum", [(3, 3), (4, 5)])
def test_reuse_cycle_attains_the_supremum_per_period(sessions: int, supremum: int) -> None:
    period = len(hardened_eval.PATTERNS[sessions]["reuse_cycle"])
    search = {"universes": [[sessions, 2, 0]], "costs": ["uniform"],
              "lengths": [4 * period, 8 * period]}  # fmt: skip
    rows = [r for r in hardened_eval.pattern_rows(search, ["hardened"])
            if r["pattern"] == "reuse_cycle"]  # fmt: skip
    short, long = sorted(rows, key=lambda r: r["length"])
    grown = (long["policy_cost"] - short["policy_cost"]) / (long["opt_cost"] - short["opt_cost"])
    assert grown == supremum


@pytest.mark.parametrize("key, value", [
    ("lengths", None),
    ("methods", ["local_serach"]),
    ("capacities", [99]),
    ("costs", ["cubic"]),
])  # fmt: skip
def test_e6_refuses_a_bad_search_before_it_reads_a_trace(
    tmp_path, monkeypatch: pytest.MonkeyPatch, key: str, value
) -> None:
    trace = tmp_path / "tiny.jsonl"
    _tiny_trace(trace)
    run = _tiny_run(trace)
    run["search"][key] = value
    if value is None:
        del run["search"][key]

    def traced(*args):
        raise AssertionError("read the traces before checking the search")

    monkeypatch.setattr(hardened_eval, "trace_rows", traced)
    with pytest.raises(ValueError):
        hardened_eval.run_config(SimpleNamespace(run=run, results=tmp_path / "e6.jsonl"))


def test_e6_reads_the_traces_before_it_searches(tmp_path, monkeypatch) -> None:
    trace = tmp_path / "tiny.jsonl"
    trace.write_text("not json\n")

    def no_search(*args):
        raise AssertionError("searched before the traces were read")

    monkeypatch.setattr(hardened_eval, "run_grid", no_search)
    with pytest.raises(ValueError):
        hardened_eval.run_config(SimpleNamespace(run=_tiny_run(trace), results=tmp_path / "e6"))


@pytest.mark.parametrize("broken", [{"requests": None}, {"path": "trace.csv"}])
def test_e6_refuses_a_bad_slice(tmp_path, broken: dict) -> None:
    run = _tiny_run(tmp_path / "tiny.jsonl")
    sl = run["traces"]["slices"][0]
    sl.update(broken)
    if sl["requests"] is None:
        del sl["requests"]
    with pytest.raises(ValueError, match="lacks|expected"):
        hardened_eval._check_run(run)


def _set(run: dict, dotted: str, value) -> None:
    """Set `dotted` -- e.g. 'traces.slices.0.requests' -- to `value`, in place."""
    parts = dotted.split(".")
    node = run
    for key in parts[:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


@pytest.mark.parametrize("dotted, value, match", [
    ("traces.slices.0.requests", 0, "positive integer"),
    ("traces.slices.0.requests", -1, "positive integer"),
    ("traces.slices.0.requests", 1.5, "positive integer"),
    ("traces.slices.0.requests", "12", "positive integer"),
    ("traces.slices.0.requests", True, "positive integer"),
    ("traces.slices.0.bogus", 1, "unknown keys"),
    ("traces.multiples", [], "non-empty list"),
    ("traces.multiples", [0], "positive numbers"),
    ("traces.multiples", [-1.0], "positive numbers"),
    ("traces.multiples", ["1"], "positive numbers"),
    ("traces.multiples", [True], "positive numbers"),
    ("traces.read_trace", "x", "must be a mapping"),
    ("traces.read_lcp", [1], "must be a mapping"),
    ("traces.seed", "0", "'seed' must be an integer"),
    ("traces.seed", 1.5, "'seed' must be an integer"),
    ("traces.seed", True, "'seed' must be an integer"),
    ("traces.workers", -1, "'workers' must be an integer >= 0"),
    ("traces.workers", 1.5, "'workers' must be an integer >= 0"),
    ("traces.workers", "1", "'workers' must be an integer >= 0"),
])  # fmt: skip
def test_e6_refuses_a_bad_trace_setting(tmp_path, dotted: str, value, match: str) -> None:
    trace = tmp_path / "tiny.jsonl"
    _tiny_trace(trace)
    run = copy.deepcopy(_tiny_run(trace))
    _set(run, dotted, value)
    with pytest.raises(ValueError, match=match):
        hardened_eval._check_run(run)


def test_e6_refuses_policies_without_lru(tmp_path) -> None:
    trace = tmp_path / "tiny.jsonl"
    _tiny_trace(trace)
    run = copy.deepcopy(_tiny_run(trace))
    run["policies"] = ["lfu", "hardened"]
    with pytest.raises(ValueError, match="must include 'lru'"):
        hardened_eval._check_run(run)
    run["policies"] = []  # still refused, as an empty list
    with pytest.raises(ValueError, match="non-empty"):
        hardened_eval._check_run(run)
