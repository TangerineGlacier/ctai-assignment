"""N9: figures from results rows. Checks the plotted data, not the pixels."""

import json
from pathlib import Path

import pytest
from matplotlib.figure import Figure

from prefixadv.analysis import plots


def ratio_row(**kw: object) -> dict[str, object]:
    row: dict[str, object] = {
        "experiment": "E2", "policy": "lru", "method": "random", "length": 10,
        "capacity": 6, "evaluations": 100, "overlap": False, "ratio": 1.0, "gap": 0, "seed": 0,
    }
    row.update(kw)
    return row


def lines(fig: Figure) -> dict[str, tuple[list[float], list[float]]]:
    (ax,) = fig.axes
    return {
        ln.get_label(): ([float(x) for x in ln.get_xdata()], [float(y) for y in ln.get_ydata()])
        for ln in ax.get_lines()
    }


ROWS = [
    ratio_row(policy="lru", length=10, capacity=6, ratio=1.2, seed=0),
    ratio_row(policy="lru", length=10, capacity=8, ratio=1.5, seed=1),  # best at length 10
    ratio_row(policy="lru", length=20, capacity=6, ratio=1.7, method="anneal"),
    ratio_row(policy="lfu", length=20, capacity=6, ratio=1.1),
    ratio_row(policy="lfu", length=10, capacity=6, ratio=1.3),
]


def test_best_takes_max_over_other_dimensions() -> None:
    assert plots.best(ROWS, x="length", by=("policy",)) == {
        ("lfu",): [(10, 1.3), (20, 1.1)],
        ("lru",): [(10, 1.5), (20, 1.7)],
    }


def test_best_with_filter() -> None:
    assert plots.best(ROWS, x="length", by=("policy",), where={"capacity": 6}) == {
        ("lfu",): [(10, 1.3), (20, 1.1)],
        ("lru",): [(10, 1.2), (20, 1.7)],
    }
    # A list in the filter means "any of these".
    got = plots.best(ROWS, x="length", by=("policy",), where={"method": ["anneal"]})
    assert got == {("lru",): [(20, 1.7)]}


def test_ratio_vs_length_one_line_per_policy() -> None:
    fig = plots.ratio_vs_length(ROWS)
    assert lines(fig) == {"lfu": ([10, 20], [1.3, 1.1]), "lru": ([10, 20], [1.5, 1.7])}
    assert fig.axes[0].get_xlabel() == "sequence length"


def test_ratio_vs_capacity() -> None:
    fig = plots.ratio_vs_capacity(ROWS)
    assert lines(fig) == {"lfu": ([6], [1.3]), "lru": ([6, 8], [1.7, 1.5])}


def test_ratio_vs_evaluations_per_method_on_log_axis() -> None:
    rows = [
        ratio_row(method="random", evaluations=100, ratio=1.1),
        ratio_row(method="random", evaluations=10_000, ratio=1.3),
        ratio_row(method="anneal", evaluations=100, ratio=1.2, policy="lfu"),
        ratio_row(method="anneal", evaluations=100, ratio=1.4),
    ]
    fig = plots.ratio_vs_evaluations(rows)
    assert lines(fig) == {"anneal": ([100], [1.4]), "random": ([100, 10_000], [1.1, 1.3])}
    assert fig.axes[0].get_xscale() == "log"


def test_ratio_by_overlap_grouped_bars() -> None:
    rows = [
        ratio_row(policy="lru", overlap=False, ratio=1.2),
        ratio_row(policy="lru", overlap=True, ratio=1.6),
        ratio_row(policy="lru", overlap=True, ratio=1.4),
        ratio_row(policy="lfu", overlap=False, ratio=1.1),
    ]
    fig = plots.ratio_by_overlap(rows)
    (ax,) = fig.axes
    heights = {c.get_label(): [b.get_height() for b in c] for c in ax.containers}
    # Policies sorted: lfu, lru. lfu has no overlap row, so its bar is NaN (not drawn).
    assert heights["no overlap"] == [1.1, 1.2]
    assert heights["overlap"][1] == 1.6
    assert heights["overlap"][0] != heights["overlap"][0]  # NaN
    assert [t.get_text() for t in ax.get_xticklabels()] == ["lfu", "lru"]


E1_ROWS = [
    {"experiment": "E1", "policy": "lru", "trace": "a", "capacity": 100,
     "compute_saving": 0.2, "hit_ratio": 0.3},
    {"experiment": "E1", "policy": "lru", "trace": "a", "capacity": 200,
     "compute_saving": 0.4, "hit_ratio": 0.5},
    {"experiment": "E1", "policy": "lru", "trace": "b", "capacity": 100,
     "compute_saving": 0.6, "hit_ratio": 0.7},
    {"experiment": "E1", "policy": "fifo", "trace": "a", "capacity": 100,
     "compute_saving": 0.1, "hit_ratio": 0.2},
]


def test_saving_vs_capacity_averages_traces() -> None:
    fig = plots.saving_vs_capacity(E1_ROWS)
    got = lines(fig)
    assert got.keys() == {"fifo", "lru"}
    assert got["lru"][0] == [100, 200]
    assert got["lru"][1] == pytest.approx([0.4, 0.4])
    assert fig.axes[0].get_ylim()[0] == 0


def test_saving_vs_capacity_per_trace() -> None:
    fig = plots.saving_vs_capacity(E1_ROWS, per_trace=True)
    assert lines(fig) == {
        "fifo / a": ([100], [0.1]),
        "lru / a": ([100, 200], [0.2, 0.4]),
        "lru / b": ([100], [0.6]),
    }


def test_no_matching_rows_is_an_error() -> None:
    with pytest.raises(ValueError, match="no rows"):
        plots.ratio_vs_length(ROWS, where={"policy": "arc"})


def test_missing_field_is_named() -> None:
    with pytest.raises(ValueError, match="'length'"):
        plots.ratio_vs_length([{"experiment": "E2", "policy": "lru", "ratio": 1.0}])


def test_read_results_and_save(tmp_path: Path) -> None:
    path = tmp_path / "e2.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS) + "\n")
    rows = plots.read_results(path)
    assert rows == ROWS
    out = tmp_path / "figs" / "e2.png"
    plots.save(plots.ratio_vs_length(rows), out)
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_read_results_reports_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(ROWS[0]) + "\nnot json\n")
    with pytest.raises(ValueError, match="line 2"):
        plots.read_results(path)


def test_saving_vs_multiple_averages_traces_at_each_multiple() -> None:
    rows = []
    for trace, peak, base in (("a", 100, 0.1), ("b", 7000, 0.3)):
        for m in (0.5, 1, 2):
            rows.append({"experiment": "E1", "trace": trace, "policy": "lru", "multiple": m,
                         "capacity": max(1, round(m * peak)), "compute_saving": base * m,
                         "hit_ratio": 0.0})
            rows.append({"experiment": "E1", "trace": trace, "policy": "lru (PrefixSim)",
                         "multiple": m, "capacity": max(1, round(m * peak)),
                         "compute_saving": base, "hit_ratio": 0.0})
    fig = plots.saving_vs_multiple(rows)
    got = lines(fig)
    assert got.keys() == {"lru", "lru (PrefixSim)"}
    assert got["lru"][0] == [0.5, 1, 2]
    assert got["lru"][1] == pytest.approx([0.1, 0.2, 0.4])
    assert got["lru (PrefixSim)"] == ([0.5, 1, 2], pytest.approx([0.2, 0.2, 0.2]))
    (ax,) = fig.axes
    assert ax.get_xscale() == "log"
    assert ax.get_ylim()[0] == 0
    assert "multiple" in ax.get_xlabel()
    assert plots.PLOTS["saving_vs_multiple"] is plots.saving_vs_multiple


def test_saving_vs_multiple_filters_rows() -> None:
    rows = [{"experiment": "E1", "trace": t, "policy": p, "multiple": 1, "capacity": 5,
             "compute_saving": s, "hit_ratio": 0.0}
            for t, p, s in (("a", "lru", 0.2), ("a", "fifo", 0.6), ("b", "lru", 0.4))]
    got = lines(plots.saving_vs_multiple(rows, where={"policy": "lru"}))
    assert got.keys() == {"lru"}
    assert got["lru"][1] == pytest.approx([0.3])


def test_saving_vs_multiple_needs_the_multiple_field() -> None:
    with pytest.raises(ValueError, match="'multiple'"):
        plots.saving_vs_multiple(E1_ROWS)


def _grid_rows() -> list[dict[str, object]]:
    rows = []
    for trace in ("a[:100]", "b[:200]"):
        for m in (0.5, 1, 2):
            for policy, extra in (("lru", 0.0), ("lfu", 0.05), ("fifo", -0.02)):
                rows.append({"experiment": "E1", "trace": trace, "policy": policy,
                             "multiple": m, "capacity": 10, "compute_saving": 0.2 * m + extra,
                             "hit_ratio": 0.0})
    return rows


def _panel_lines(ax) -> dict[str, tuple[list[float], list[float]]]:
    return {ln.get_label(): ([float(x) for x in ln.get_xdata()],
                             [float(y) for y in ln.get_ydata()])
            for ln in ax.get_lines() if not ln.get_label().startswith("lru (")}


def test_saving_grid_draws_one_panel_per_trace() -> None:
    fig = plots.saving_grid(_grid_rows())
    panels = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in panels] == ["a (first 100)", "b (first 200)"]
    got = _panel_lines(panels[0])
    assert got.keys() == {"lru", "lfu", "fifo"}
    assert got["lfu"] == ([0.5, 1, 2], pytest.approx([0.15, 0.25, 0.45]))
    assert [t.get_text() for t in panels[0].get_xticklabels()] == ["0.5×", "1×", "2×"]
    assert plots.PLOTS["saving_grid"] is plots.saving_grid


def test_saving_vs_lru_grid_plots_percentage_points_against_lru() -> None:
    fig = plots.saving_vs_lru_grid(_grid_rows())
    got = _panel_lines([ax for ax in fig.axes if ax.get_visible()][1])
    assert got.keys() == {"lfu", "fifo"}  # LRU is the zero line
    assert got["lfu"][1] == pytest.approx([5, 5, 5])
    assert got["fifo"][1] == pytest.approx([-2, -2, -2])
    with pytest.raises(ValueError, match="LRU"):
        plots.saving_vs_lru_grid([r for r in _grid_rows() if r["policy"] != "lru"])


def test_e3_grid_draws_mean_and_spread_per_instance_and_flat_baselines() -> None:
    inst = {"sessions": 3, "depth": 4, "shared": 0, "capacity": 6, "length": 20,
            "cost": "uniform"}  # fmt: skip
    small = {**inst, "depth": 2, "capacity": 3, "length": 6}
    rows = [
        ratio_row(**inst, method="local_search", evaluations=100, ratio=1.2, seed=0),
        ratio_row(**inst, method="local_search", evaluations=100, ratio=1.4, seed=1),
        ratio_row(**inst, method="local_search", evaluations=1000, ratio=1.6, seed=0),
        ratio_row(**inst, method="cruel", evaluations=1000, ratio=1.1),
        ratio_row(**inst, method="local_search", evaluations=100, ratio=1.0, overlap=True),
        ratio_row(**small, method="exhaustive", evaluations=10**6, ratio=1.5),
        ratio_row(**small, method="local_search", evaluations=100, ratio=1.5),
    ]
    fig = plots.ratio_vs_evaluations_grid(rows)
    visible = [ax for ax in fig.axes if ax.has_data()]
    assert len(fig.axes) == 4 and len(visible) == 3  # 2 instances x 2 overlap settings
    panel = next(ax for ax in fig.axes if ax.get_title() == "3x4, K=6, n=20, uniform")
    got = {ln.get_label(): list(ln.get_ydata()) for ln in panel.get_lines()}
    assert got["local_search"] == pytest.approx([1.3, 1.6])  # the mean over seeds
    assert got["cruel"] == [1.1, 1.1]  # a horizontal line
    small_panel = next(ax for ax in fig.axes if ax.get_title().startswith("3x2"))
    assert {ln.get_label() for ln in small_panel.get_lines()} == {"exhaustive", "local_search"}
