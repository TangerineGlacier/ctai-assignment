"""The E2/E3/E7 runners in analysis/adversarial.py, on grids small enough to run in seconds."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from prefixadv import experiments
from prefixadv.adversary.objective import ratio
from prefixadv.analysis import adversarial, plots
from prefixadv.model import CostModel, Instance, TimedRequest, Universe


def _run(**over) -> dict:
    run = {
        "universes": [[2, 2, 0]],
        "capacities": ["max"],
        "lengths": [6],
        "costs": ["uniform"],
        "durations": [[1], [1, 2]],
        "policies": ["lru", "random_leaf"],
        "methods": ["local_search", "cruel"],
        "budgets": [20],
        "seeds": [0],
        "search_seeds": 2,
        "final_seeds": 5,
        "workers": 1,
    }
    run.update(over)
    return run


def test_capacity_keywords_cover_the_plan_range() -> None:
    uni = Universe.chains(3, 4, 2)  # 14 blocks: K from 6 to 13
    assert adversarial.capacities(uni, 4, 2, ["min", "mid", "max"]) == [6, 9, 13]
    assert adversarial.capacities(uni, 4, 2, ["all"]) == list(range(6, 14))
    assert adversarial.capacities(uni, 4, 2, [7, "min", 7]) == [6, 7]
    with pytest.raises(ValueError, match="outside"):
        adversarial.capacities(uni, 4, 2, [5])
    with pytest.raises(ValueError):
        adversarial.capacities(uni, 4, 2, ["most"])


def test_cells_cover_the_grid_and_skip_cruel_on_randomised_policies() -> None:
    cells = adversarial.cells(_run())
    # 2 duration sets x (lru with 2 methods + random_leaf with local search only)
    assert len(cells) == 2 * 3
    assert not any(c.method == "cruel" and c.policy == "random_leaf" for c in cells)
    with pytest.raises(ValueError, match="unknown policy"):
        adversarial.cells(_run(policies=["nope"]))
    with pytest.raises(ValueError, match="unknown method"):
        adversarial.cells(_run(methods=["genetic"]))
    with pytest.raises(ValueError, match="lengths"):
        adversarial.cells(_run(lengths=[]))


def _instance(row: dict) -> Instance:
    uni = Universe.chains(row["sessions"], row["depth"], row["shared"])
    return Instance(uni, row["capacity"], CostModel.parse(row["cost"]))


def _seq(row: dict) -> list[TimedRequest]:
    return [TimedRequest(tuple(b), s, e) for b, s, e in row["sequence"]]


def test_a_row_records_a_sequence_that_really_scores_its_ratio() -> None:
    [cell] = [c for c in adversarial.cells(_run()) if c.policy == "lru" and c.method == "cruel"
              and c.durations == (1,)]  # fmt: skip
    row = adversarial.run_cell(cell, _run(), "E2", "abc123")
    assert row is not None
    assert {"experiment", "policy", "method", "length", "capacity", "evaluations", "overlap",
            "ratio", "gap", "seed"} <= row.keys()  # fmt: skip
    assert (row["experiment"], row["commit"], row["overlap"]) == ("E2", "abc123", False)
    r = ratio("lru", _seq(row), _instance(row))
    assert Fraction(row["ratio_exact"]) == r.ratio and row["ratio"] == float(r.ratio)
    assert row["opt_cost"] == r.opt_cost and len(row["sequence"]) == row["length"]


def test_a_randomised_policy_row_is_rescored_on_fresh_seeds() -> None:
    [cell] = [c for c in adversarial.cells(_run()) if c.policy == "random_leaf"
              and c.durations == (1, 2)]  # fmt: skip
    row = adversarial.run_cell(cell, _run(), "E2", "x")
    assert row is not None and row["overlap"] is True
    assert row["policy_seeds"] == 5
    from prefixadv.adversary.objective import FRESH_SEED_START

    want = ratio("random_leaf", _seq(row), _instance(row), 5, first_seed=FRESH_SEED_START)
    assert Fraction(row["ratio_exact"]) == want.ratio


def test_run_grid_writes_every_row_in_cell_order(tmp_path: Path) -> None:
    out = tmp_path / "e2.jsonl"
    rows = adversarial.run_grid(_run(), "E2", out)
    assert len(rows) == 6
    assert [json.loads(line) for line in out.read_text().splitlines()] == rows
    assert not (tmp_path / "e2.jsonl.partial").exists()
    plots.ratio_vs_length(rows, {"overlap": False})  # the rows are what the figures read


def test_e7_relabels_e2_rows_and_needs_both_overlap_settings(tmp_path: Path) -> None:
    e2 = tmp_path / "e2.jsonl"
    adversarial.run_grid(_run(), "E2", e2)
    cfg = experiments.Config("E7", tmp_path / "e7.jsonl", [], {"from": str(e2)})
    adversarial.run_e7(cfg)
    rows = plots.read_results(tmp_path / "e7.jsonl")
    assert len(rows) == 6 and {r["experiment"] for r in rows} == {"E7"}
    plots.ratio_by_overlap(rows)

    adversarial.run_grid(_run(durations=[[1]]), "E2", e2)
    with pytest.raises(ValueError, match="both"):
        adversarial.run_e7(cfg)
    with pytest.raises(ValueError, match="not found"):
        adversarial.run_e7(experiments.Config("E7", tmp_path / "x", [], {"from": "missing"}))


def test_runners_are_registered() -> None:
    assert experiments.RUNNERS["E2"] is adversarial.run_config
    assert experiments.RUNNERS["E3"] is adversarial.run_config
    assert experiments.RUNNERS["E7"] is adversarial.run_e7


def test_smoke_configs_load() -> None:
    root = Path(__file__).resolve().parents[1] / "experiments" / "configs" / "smoke"
    for name in ("e2", "e3", "e7"):
        cfg = experiments.load_config(root / f"{name}.yaml")
        if name != "e7":
            assert adversarial.cells(cfg.run)


def test_parallel_and_serial_runs_write_the_same_rows(tmp_path: Path) -> None:
    serial = adversarial.run_grid(_run(), "E2", tmp_path / "a.jsonl")
    parallel = adversarial.run_grid(_run(workers=2), "E2", tmp_path / "b.jsonl")
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in serial]
    assert strip == [{k: v for k, v in r.items() if k != "seconds"} for r in parallel]


def test_a_stopped_run_resumes_without_redoing_finished_cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "e2.jsonl"
    full = adversarial.run_grid(_run(), "E2", out)
    partial = tmp_path / "e2.jsonl.partial"
    # Pretend the run stopped after three rows, the last one cut off mid-line.
    lines = out.read_text().splitlines()
    partial.write_text("\n".join(lines[:3]) + "\n" + lines[3][:40])
    calls = []
    real = adversarial.run_cell

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(adversarial, "run_cell", counted)
    again = adversarial.run_grid(_run(), "E2", out)
    assert len(calls) == len(full) - 3
    strip = [{k: v for k, v in r.items() if k != "seconds"} for r in full]
    assert [{k: v for k, v in r.items() if k != "seconds"} for r in again] == strip
    assert not partial.exists()


def test_a_resumed_run_redoes_cells_made_with_other_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "e2.jsonl"
    full = adversarial.run_grid(_run(), "E2", out)
    assert all(r["settings"] == adversarial.settings(_run()) for r in full)
    (tmp_path / "e2.jsonl.partial").write_text(out.read_text())
    calls = []
    real = adversarial.run_cell

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(adversarial, "run_cell", counted)
    again = adversarial.run_grid(_run(final_seeds=7), "E2", out)
    assert len(calls) == len(full)  # every row was made with final_seeds 5, so none is kept
    assert all(r["settings"]["final_seeds"] == 7 for r in again)


def test_reuses_axis_adds_delayed_cells_only_with_overlap() -> None:
    plain = adversarial.cells(_run())
    both = adversarial.cells(_run(reuses=["immediate", "delayed"]))
    assert {c.reuse for c in plain} == {"immediate"}
    delayed = [c for c in both if c.reuse == "delayed"]
    assert delayed and all(max(c.durations) > 1 for c in delayed)
    assert [c for c in both if c.reuse == "immediate"] == plain
    for bad in (["eventual"], [], "delayed"):
        with pytest.raises(ValueError, match="reuses"):
            adversarial.cells(_run(reuses=bad))


def test_delayed_reuse_without_overlap_gives_the_immediate_row() -> None:
    """Why the grid skips delayed reuse when every duration is 1: the row would be the same."""
    run = _run(universes=[[3, 2, 0]], capacities=["mid"], durations=[[1]])
    for cell in adversarial.cells(run):
        delayed = adversarial.Cell(**{**cell.__dict__, "reuse": "delayed"})
        a = adversarial.run_cell(cell, run, "E2", "x")
        b = adversarial.run_cell(delayed, run, "E2", "x")
        assert a is not None and b is not None
        drop = {"seconds", "reuse"}
        assert {k: v for k, v in a.items() if k not in drop} == {
            k: v for k, v in b.items() if k not in drop
        }


def test_delayed_rows_are_scored_under_delayed_reuse() -> None:
    run = _run(
        universes=[[3, 2, 0]], capacities=["mid"], durations=[[1, 2, 4]],
        policies=["lru"], methods=["local_search"], reuses=["delayed"], lengths=[8],
    )  # fmt: skip
    (cell,) = adversarial.cells(run)
    row = adversarial.run_cell(cell, run, "E2", "x")
    assert row is not None and row["reuse"] == "delayed"
    inst = Instance(Universe.chains(3, 2, 0), cell.capacity, CostModel(), reuse="delayed")
    seq = [TimedRequest(tuple(b), s, e) for b, s, e in row["sequence"]]
    assert str(ratio("lru", seq, inst).ratio) == row["ratio_exact"]


def test_rows_from_before_the_reuse_axis_resume_as_immediate() -> None:
    (cell,) = adversarial.cells(_run(policies=["lru"], methods=["cruel"], durations=[[1]]))
    row = adversarial.run_cell(cell, _run(), "E2", "x")
    assert row is not None
    del row["reuse"]
    assert adversarial._row_key(row) == adversarial._cell_key(cell)


def test_ratio_by_reuse_draws_both_modes() -> None:
    rows = [
        {"policy": "lru", "reuse": "immediate", "ratio": 1.5},
        {"policy": "lru", "reuse": "delayed", "ratio": 1.7},
        {"policy": "fifo", "reuse": "immediate", "ratio": 1.2},
    ]
    fig = plots.ratio_by_reuse(rows)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "immediate reuse", "delayed reuse",
    ]  # fmt: skip
    heights = [round(p.get_height(), 2) for p in ax.patches]
    assert heights[:2] == [1.2, 1.5] and heights[3] == 1.7  # fifo has no delayed row: nan


def test_budget_free_methods_run_once_per_instance() -> None:
    run = _run(methods=["cruel", "exhaustive", "local_search"], budgets=[10, 20],
               seeds=[0, 1], policies=["lru"], exhaustive_limit=5000)  # fmt: skip
    got = adversarial.cells(run)
    by_method: dict[str, list] = {}
    for c in got:
        by_method.setdefault(c.method, []).append(c)
    assert len(by_method["local_search"]) == 2 * 2 * 2  # budgets x seeds x durations
    assert len(by_method["cruel"]) == len(by_method["exhaustive"]) == 2  # once per duration set
    assert {c.budget for c in by_method["cruel"]} == {20}  # the largest budget
    assert {c.budget for c in by_method["exhaustive"]} == {5000}
    assert {c.seed for c in by_method["cruel"]} == {0}


def test_grids_merge_over_the_run_and_run_each_cell_once() -> None:
    run = _run(policies=["lru"], durations=[[1]], grids=[
        {"universes": [[3, 2, 0]], "capacities": [3], "methods": ["exhaustive", "cruel"]},
        {"universes": [[3, 2, 0]], "capacities": [3], "methods": ["cruel"]},  # a repeat
        {"universes": [[2, 2, 0]], "lengths": [4]},
    ])  # fmt: skip
    got = adversarial.cells(run)
    keys = [(c.sessions, c.capacity, c.length, c.method) for c in got]
    assert keys == [(3, 3, 6, "exhaustive"), (3, 3, 6, "cruel"),
                    (2, 3, 4, "local_search"), (2, 3, 4, "cruel")]  # fmt: skip
    with pytest.raises(ValueError, match="apply to the whole run"):
        adversarial.cells(_run(grids=[{"restarts": 5}]))
    with pytest.raises(ValueError, match="grids"):
        adversarial.cells(_run(grids=[]))


def test_exhaustive_cells_give_the_true_maximum(tmp_path: Path) -> None:
    run = _run(universes=[[3, 2, 0]], capacities=[3], lengths=[5], durations=[[1]],
               policies=["lfu"], methods=["exhaustive", "local_search"], budgets=[50],
               exhaustive_limit=10_000)  # fmt: skip
    rows = adversarial.run_grid(run, "E3", tmp_path / "e3.jsonl")
    best = {r["method"]: r["ratio"] for r in rows}
    assert best["local_search"] <= best["exhaustive"]
    too_small = {**run, "exhaustive_limit": 10, "methods": ["exhaustive"]}
    with pytest.raises(ValueError, match="more than the budget"):
        adversarial.run_grid(too_small, "E3", tmp_path / "small.jsonl")
