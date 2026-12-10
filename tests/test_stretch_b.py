"""Stretch B (plan §2.7, §7): the suffix-preserving target policy and the holes grid."""

from __future__ import annotations

import random
from pathlib import Path

from prefixadv import experiments
from prefixadv.adversary.base import alphabet, build, random_legal
from prefixadv.adversary.objective import ratio
from prefixadv.analysis import adversarial, plots
from prefixadv.model import CostModel, Instance, TimedRequest, Universe
from prefixadv.opt import dp, opt_cost, pick_method
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import sequential

UNI = Universe.chains(2, 2)  # session A is 0-1, session B is 2-3


class _Victims:
    """Wrap a policy and note its victims."""

    def __init__(self, name: str) -> None:
        self.policy = make_policy(name)
        self.victims: list[int] = []
        inner = self.policy.on_evict

        def on_evict(block: int) -> None:
            self.victims.append(block)
            inner(block)

        self.policy.on_evict = on_evict  # type: ignore[method-assign]


def test_suffix_lru_keeps_the_deep_block_that_lru_drops() -> None:
    # A1-A2 at t0, B1, then B2 needs room: A1 and A2 tie on recency. LRU drops the deeper A2
    # (as vLLM frees tails first), suffix_lru the shallower A1. With holes A2 stays usable, so
    # the next A request pays only for A1, the cheaper block under c(d) = 1 + d.
    seq = sequential([(0, 1), (2,), (2, 3), (0, 1)])
    inst = Instance(UNI, 3, CostModel(1, 1), holes=True)
    got = {}
    for name in ("lru", "suffix_lru"):
        rec = _Victims(name)
        res = simulate(rec.policy, seq, inst, check=True)
        got[name] = (rec.victims[0], res.per_request_cost[3])
    assert got == {"lru": (1, 3), "suffix_lru": (0, 2)}
    assert opt_cost(seq, inst) == 2 + 3 + 2 + 3 + 2  # what suffix_lru pays: optimal here


def test_suffix_lru_equals_lru_when_nothing_ties() -> None:
    # One block per request: every access time is distinct, so the tie-break never applies.
    rng = random.Random(3)
    uni = Universe.chains(3, 1)
    for _ in range(30):
        seq = sequential([(rng.randrange(3),) for _ in range(12)])
        for holes in (False, True):
            inst = Instance(uni, 2, CostModel(), holes=holes)
            a = simulate(make_policy("lru"), seq, inst).cost
            assert simulate(make_policy("suffix_lru"), seq, inst).cost == a


def test_auto_uses_the_lp_with_holes_and_agrees_with_the_dp() -> None:
    uni = Universe.chains(3, 2)
    rng = random.Random(0)
    for k in (2, 3, 5):
        inst = Instance(uni, k, CostModel(1, 1), holes=True)
        assert pick_method(inst) == "gap"
        assert pick_method(Instance(uni, k, CostModel(1, 1))) == "dp"
        for _ in range(10):
            seq = build(uni, random_legal(rng, uni, alphabet(uni, [1, 2]), 10, k))
            assert opt_cost(seq, inst, method="auto") == dp.opt_cost(seq, inst)


def _run(**over) -> dict:
    run = {
        "universes": [[3, 2, 0]],
        "capacities": ["mid"],
        "lengths": [8],
        "costs": ["linear:1,1"],
        "durations": [[1], [1, 2]],
        "holes": [False, True],
        "policies": ["lru", "suffix_lru"],
        "methods": ["local_search"],
        "budgets": [30],
        "seeds": [0],
        "search_seeds": 2,
        "final_seeds": 5,
        "workers": 1,
    }
    run.update(over)
    return run


def test_holes_axis_doubles_the_grid_and_skips_delayed_holes() -> None:
    plain = adversarial.cells(_run(holes=[False]))
    both = adversarial.cells(_run())
    assert len(both) == 2 * len(plain) and {c.holes for c in both} == {False, True}
    assert adversarial.cells(_run(holes=[False])) == adversarial.cells(
        {k: v for k, v in _run().items() if k != "holes"}
    )  # the default is a prefix-closed cache, as before the axis existed
    mixed = adversarial.cells(_run(reuses=["immediate", "delayed"]))
    assert not any(c.holes and c.reuse == "delayed" for c in mixed)


def test_holes_rows_are_scored_with_holes(tmp_path: Path) -> None:
    rows = adversarial.run_grid(_run(durations=[[1]]), "holes", tmp_path / "h.jsonl")
    assert {r["holes"] for r in rows} == {False, True}
    for row in rows:
        inst = Instance(Universe.chains(3, 2, 0), row["capacity"], CostModel(1, 1),
                        holes=row["holes"])  # fmt: skip
        seq = [TimedRequest(tuple(b), s, e) for b, s, e in row["sequence"]]
        assert str(ratio(row["policy"], seq, inst).ratio) == row["ratio_exact"]
    # a resumed run tells the two halves apart
    flipped = {**rows[0], "holes": not rows[0]["holes"]}
    assert adversarial._row_key(rows[0]) != adversarial._row_key(flipped)


def test_ratio_by_holes_counts_old_rows_as_prefix_closed() -> None:
    rows = [
        {"policy": "lru", "ratio": 1.5},  # written before the holes axis
        {"policy": "lru", "ratio": 1.8, "holes": True},
    ]
    fig = plots.PLOTS["ratio_by_holes"](rows)
    heights = sorted(p.get_height() for p in fig.axes[0].patches)
    assert heights == [1.5, 1.8]


def test_holes_config_loads_and_has_a_runner() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in ("experiments/configs/holes.yaml", "experiments/configs/smoke/holes.yaml"):
        config = experiments.load_config(root / path)
        assert config.experiment == "holes" and experiments.RUNNERS["holes"]
        assert adversarial.cells(config.run)
