"""E4 features, the traced OPT schedule and the experiment's rows and figures."""

import json
import random
from types import SimpleNamespace

import pytest

from prefixadv.adversary.base import alphabet, build, random_legal
from prefixadv.analysis import lower_bound, patterns
from prefixadv.model import CostModel, Instance, Universe
from prefixadv.opt import opt_cost
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import pinned_sets, sequential


def test_cycle_family_features():
    instance, seq = lower_bound.build(lower_bound.CycleCase(4, 1, 0, 24))
    f = patterns.sequence_features(seq, instance)
    assert f["switch_rate"] == 1 and f["stalest_switch_rate"] == 1
    assert (f["period"], f["period_match"], f["session_gap"]) == (4, 1, 4)
    assert f["reuse_beyond_k"] == 1  # distance 4, capacity 3
    assert f["inflight"] == 1


def test_reuse_distance():
    uni = Universe.chains(2, 2)
    seq = sequential([uni.path(1), uni.path(3), uni.path(1)])
    assert patterns.reuse_distances(seq) == [3, 4]


@pytest.mark.parametrize("seed", range(10))
def test_opt_schedule_is_optimal_and_legal(seed):
    uni = Universe.chains(3, 3)
    instance = Instance(uni, 5, CostModel(1, 1))
    moves = random_legal(random.Random(seed), uni, alphabet(uni, [1, 2]), 15, 5)
    seq = build(uni, moves)
    schedule = patterns.opt_schedule(seq, instance)
    for pinned, (_, after) in zip(pinned_sets(seq), schedule):
        assert pinned <= after  # no in-flight block is ever evicted
    assert sum(c for c, _ in schedule) == opt_cost(seq, instance, method="gap")
    before = frozenset()
    for r, (paid, after) in zip(seq, schedule):
        assert paid == sum(instance.cost.cost(uni.depth[b]) for b in r.blocks if b not in before)
        assert set(r.blocks) <= after and len(after) <= 5
        assert after <= before | set(r.blocks)  # nothing appears unrequested
        assert all(uni.parent[b] is None or uni.parent[b] in after for b in after)
        before = after


def test_recording_leaves_the_policy_unchanged_and_lru_is_never_belady_on_a_cycle():
    instance, seq = lower_bound.build(lower_bound.CycleCase(4, 1, 0, 24))
    f = patterns.behaviour_features("lru", seq, instance, patterns.opt_schedule(seq, instance))
    cost = simulate(make_policy("lru"), seq, instance).cost
    assert f["ratio"] == cost / opt_cost(seq, instance)
    # Only the last eviction, with nothing needed again, can tie with Belady.
    assert f["non_belady_eviction_rate"] > 0.9 and f["evicted_reused_soon"] > 0.9


def test_percentile_counts_ties_half():
    assert patterns.percentile(2, [1, 2, 3, 4]) == 0.375


def _e2_row(policy, ratio):
    instance, seq = lower_bound.build(lower_bound.CycleCase(3, 2, 0, 12))
    return {
        "experiment": "E2", "policy": policy, "sessions": 3, "depth": 2, "shared": 0,
        "capacity": instance.capacity, "cost": "uniform", "reuse": "immediate",
        "durations": [1], "length": 12, "ratio": ratio, "ratio_exact": "1", "gap": 1,
        "sequence": [[list(r.blocks), r.start, r.end] for r in seq],
    }  # fmt: skip


def test_run_config_writes_rows_that_both_figures_read(tmp_path):
    source = tmp_path / "e2.jsonl"
    source.write_text(
        "".join(json.dumps(_e2_row(p, r)) + "\n" for p, r in [("lru", 2.0), ("random", 1.5)])
    )
    assert len(patterns.load_sequences([source, source])) == 2  # duplicates dropped
    results = tmp_path / "out" / "e4.jsonl"
    config = SimpleNamespace(
        results=results,
        run={"inputs": [str(source)], "baseline": 4, "behaviour_baseline": 2, "copies": 4,
             "cycle_copies": 8, "max_period": 4, "seeds": 10},
    )  # fmt: skip
    patterns.run_config(config)
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert {r["experiment"] for r in rows} == {"E4"}
    assert {(r["policy"], r.get("family")) for r in rows if r["row"] == "amplify"} >= {
        ("lru", "whole"), ("lru", "cycle"), ("random", "whole")
    }  # fmt: skip
    for plot in patterns.PLOTS.values():
        assert plot(rows).axes
    with pytest.raises(ValueError, match="unknown run keys"):
        patterns.run_config(SimpleNamespace(results=results, run={**config.run, "nope": 1}))


def test_delayed_reuse_rows_are_amplified_without_the_opt_trace(tmp_path):
    source = tmp_path / "e2.jsonl"
    source.write_text(json.dumps({**_e2_row("lru", 2.0), "reuse": "delayed"}) + "\n")
    results = tmp_path / "e4.jsonl"
    patterns.run([source], results, baseline=3, copies=3, cycle_copies=6, max_period=4)
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert [r["row"] for r in rows][:2] == ["features", "amplify"]
    assert "idle_share" not in rows[0]["values"] and "reuse_beyond_k" in rows[0]["values"]
    assert patterns.pattern_features(rows).axes


def test_reuses_beyond_k_are_exactly_lru_repeat_misses():
    uni = Universe.chains(3, 3)
    instance = Instance(uni, 5, CostModel())
    for seed in range(20):
        seq = build(uni, random_legal(random.Random(seed), uni, alphabet(uni, [1]), 20, 5))
        distinct = len({b for r in seq for b in r.blocks})
        beyond = sum(d > 5 for d in patterns.reuse_distances(seq))
        assert simulate(make_policy("lru"), seq, instance).block_misses == distinct + beyond


def test_amplification_draws_each_policys_own_random_control():
    def row(policy, ratios, chance):
        return {"row": "amplify", "family": "whole", "policy": policy, "ratios": ratios,
                "random_ratios": [chance]}  # fmt: skip

    rows = [row("lfu", [7.0, 9.0], [1.1, 1.2]), row("lru", [2.0, 2.5], [1.3, 1.5])]
    lines = {line.get_label(): line for line in patterns.amplification(rows).axes[0].lines}
    for policy, want in (("lfu", [1.1, 1.2]), ("lru", [1.3, 1.5])):
        assert list(lines[f"_{policy} random"].get_ydata()) == want
        assert lines[f"_{policy} random"].get_color() == lines[policy].get_color()
