"""Figures for the experiments, regenerated from results files (plan N9).

A results file is JSON Lines, one row per measurement. Every row has `experiment` and
`policy`. Ratio rows (E2, E3, E7) add `method`, `length`, `capacity`, `evaluations`,
`overlap`, `ratio`, `gap` and `seed`; E1 rows add `trace`, `capacity`, `compute_saving` and
`hit_ratio` (and `multiple` for the E1 runner's rows).

Each plot function takes rows and an optional `where` filter ({field: value or list of
values}) and returns a Figure; `save` writes it. "Best ratio" is the max ratio over every
dimension not on the x axis or in the series. Figures are built on the Agg canvas directly,
so nothing is ever displayed.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

Row = Mapping[str, Any]
Where = Mapping[str, Any]


def read_results(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as f:
        for n, raw in enumerate(f, start=1):
            if not raw.strip():
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} line {n}: not JSON ({e.msg})") from e
    return rows


def select(rows: Iterable[Row], where: Where | None = None) -> list[Row]:
    """Rows matching every filter; a list value matches any of its items."""
    def ok(row: Row) -> bool:
        for key, want in (where or {}).items():
            allowed = want if isinstance(want, list) else [want]
            if key not in row or row[key] not in allowed:
                return False
        return True

    return [r for r in rows if ok(r)]


def aggregate(
    rows: Iterable[Row],
    x: str,
    y: str,
    by: Sequence[str],
    agg: Callable[[list[float]], float],
    where: Where | None = None,
) -> dict[tuple[Any, ...], list[tuple[Any, float]]]:
    """{series key: [(x, agg of y), ...] sorted by x}, series keyed by the `by` fields."""
    picked = select(rows, where)
    if not picked:
        raise ValueError(f"no rows match {dict(where or {})}")
    groups: dict[tuple[Any, ...], dict[Any, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(picked):
        for field in (x, y, *by):
            if field not in row:
                raise ValueError(f"row {i} has no field {field!r}: {dict(row)}")
        groups[tuple(row[f] for f in by)][row[x]].append(float(row[y]))
    return {
        key: [(xv, agg(ys)) for xv, ys in sorted(points.items())]
        for key, points in sorted(groups.items())
    }


def best(
    rows: Iterable[Row], x: str, by: Sequence[str], where: Where | None = None
) -> dict[tuple[Any, ...], list[tuple[Any, float]]]:
    """Best (max) ratio at each x, per series."""
    return aggregate(rows, x, "ratio", by, max, where)


def save(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    return path


# --- shared styling -------------------------------------------------------------------------


def _axes(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(5, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.3)
    return fig, ax


def _label(key: tuple[Any, ...]) -> str:
    return " / ".join(str(k) for k in key)


def _lines(
    series: dict[tuple[Any, ...], list[tuple[Any, float]]],
    title: str,
    xlabel: str,
    ylabel: str,
    logx: bool = False,
) -> Figure:
    fig, ax = _axes(title, xlabel, ylabel)
    for key, points in series.items():
        xs, ys = zip(*points, strict=True)
        ax.plot(xs, ys, marker="o", label=_label(key))
    if logx:
        ax.set_xscale("log")
    ax.legend(fontsize="small")
    return fig


# --- the figures ----------------------------------------------------------------------------


def ratio_vs_length(rows: Iterable[Row], where: Where | None = None) -> Figure:
    return _lines(best(rows, "length", ("policy",), where),
                  "Best ratio against sequence length", "sequence length", "best ratio")


def ratio_vs_capacity(rows: Iterable[Row], where: Where | None = None) -> Figure:
    return _lines(best(rows, "capacity", ("policy",), where),
                  "Best ratio against cache size", "cache size (blocks)", "best ratio")


def ratio_vs_evaluations(rows: Iterable[Row], where: Where | None = None) -> Figure:
    return _lines(best(rows, "evaluations", ("method",), where),
                  "Best ratio against evaluations", "objective evaluations", "best ratio",
                  logx=True)


def ratio_by_overlap(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """Grouped bars: best ratio per policy, without and with overlapping requests."""
    series = best(rows, "policy", ("overlap",), where)
    policies = sorted({p for points in series.values() for p, _ in points})
    fig, ax = _axes("Best ratio with and without overlap", "policy", "best ratio")
    width = 0.4
    for i, overlap in enumerate((False, True)):
        got = dict(series.get((overlap,), []))
        heights = [got.get(p, math.nan) for p in policies]
        offsets = [j + (i - 0.5) * width for j in range(len(policies))]
        ax.bar(offsets, heights, width, label="overlap" if overlap else "no overlap")
    ax.set_xticks(range(len(policies)), policies)
    ax.legend(fontsize="small")
    return fig


def saving_vs_capacity(
    rows: Iterable[Row], where: Where | None = None, per_trace: bool = False
) -> Figure:
    """E1: compute saving against cache size, one line per policy (mean over traces unless
    `per_trace`, which draws one line per policy and trace)."""
    by = ("policy", "trace") if per_trace else ("policy",)
    fig = _lines(aggregate(rows, "capacity", "compute_saving", by, fmean, where),
                 "Compute saving against cache size", "cache size (blocks)", "compute saving")
    fig.axes[0].set_ylim(bottom=0)
    return fig


def saving_vs_capacity_per_trace(rows: Iterable[Row], where: Where | None = None) -> Figure:
    return saving_vs_capacity(rows, where, per_trace=True)


def saving_vs_multiple(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """E1: compute saving against cache size as a multiple of each slice's peak pinned count,
    one line per policy, mean over traces (whose absolute sizes differ)."""
    fig = _lines(aggregate(rows, "multiple", "compute_saving", ("policy",), fmean, where),
                 "Compute saving against cache size", "cache size (multiple of peak pinned)",
                 "compute saving", logx=True)
    fig.axes[0].set_ylim(bottom=0)
    return fig


PLOTS: dict[str, Callable[..., Figure]] = {
    f.__name__: f
    for f in (ratio_vs_length, ratio_vs_capacity, ratio_vs_evaluations, ratio_by_overlap,
              saving_vs_capacity, saving_vs_capacity_per_trace, saving_vs_multiple)
}
