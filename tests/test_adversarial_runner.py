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
