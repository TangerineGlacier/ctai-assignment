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


def ratio_vs_capacity_share(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """Best ratio against cache size as a share of the universe (`capacity_share`, K / |U|
    rounded to 0.1), so universes of different sizes line up on one axis."""
    return _lines(best(rows, "capacity_share", ("policy",), where),
                  "Best ratio against cache size", "cache size / universe size", "best ratio")


def ratio_vs_evaluations(rows: Iterable[Row], where: Where | None = None) -> Figure:
    return _lines(best(rows, "evaluations", ("method",), where),
                  "Best ratio against evaluations", "objective evaluations", "best ratio",
                  logx=True)


METHOD_ORDER = ("exhaustive", "local_search", "beam", "mcts", "random_search", "cruel")
FLAT_METHODS = ("exhaustive", "cruel")  # run once per instance: drawn as horizontal lines


def ratio_vs_evaluations_grid(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """E3: one panel per instance (columns) and overlap setting (rows). Each search method is
    a line of the mean ratio over search seeds against the budget, with a band from the worst
    to the best seed (plan §8: mean and spread). exhaustive and cruel run once per instance,
    so they are horizontal lines: exhaustive is the true maximum, the ceiling."""
    picked = select(rows, where)
    if not picked:
        raise ValueError(f"no rows match {dict(where or {})}")
    inst_fields = ("sessions", "depth", "shared", "capacity", "length", "cost")
    instances = sorted({tuple(r[f] for f in inst_fields) for r in picked})
    overlaps = sorted({r["overlap"] for r in picked})
    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in picked)]
    methods += sorted({r["method"] for r in picked} - set(methods))
    colours = {m: f"C{i}" for i, m in enumerate(methods)}

    fig = Figure(figsize=(3.6 * len(instances), 2.7 * len(overlaps) + 0.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(overlaps), len(instances), squeeze=False, sharex=True)
    for i, overlap in enumerate(overlaps):
        for j, inst in enumerate(instances):
            ax = axes[i][j]
            mine = [r for r in picked if r["overlap"] == overlap
                    and tuple(r[f] for f in inst_fields) == inst]  # fmt: skip
            for m in methods:
                got = [r for r in mine if r["method"] == m]
                if not got:
                    continue
                if m in FLAT_METHODS:
                    ax.axhline(max(r["ratio"] for r in got), color=colours[m], linestyle="--",
                               linewidth=1.3, label=m)  # fmt: skip
                    continue
                by_budget: dict[Any, list[float]] = defaultdict(list)
                for r in got:
                    by_budget[r["evaluations"]].append(float(r["ratio"]))
                xs = sorted(by_budget)
                ax.plot(xs, [fmean(by_budget[x]) for x in xs], marker="o", markersize=4,
                        color=colours[m], label=m)  # fmt: skip
                ax.fill_between(xs, [min(by_budget[x]) for x in xs],
                                [max(by_budget[x]) for x in xs], color=colours[m],
                                alpha=0.15, linewidth=0)  # fmt: skip
            m_, d_, s_, k_, n_, cost = inst
            shape = f"{m_}x{d_}" + (f"+{s_}" if s_ else "")
            ax.set_title(f"{shape}, K={k_}, n={n_}, {cost}" + (", overlap" if overlap else ""),
                         fontsize="medium")  # fmt: skip
            ax.set_xscale("log")
            ax.grid(True, alpha=0.25)
            ax.tick_params(labelsize="small")
    fig.supxlabel("objective evaluations (budget)", fontsize="medium")
    fig.supylabel("ratio found (mean over seeds; band: worst to best)", fontsize="medium")
    handles: dict[str, Any] = {}
    for row in axes:
        for ax in row:
            for h, label in zip(*ax.get_legend_handles_labels(), strict=True):
                handles.setdefault(label, h)
    order = [m for m in methods if m in handles]
    fig.legend([handles[m] for m in order], order, loc="outside upper center",
               ncol=len(order), frameon=False, fontsize="small")  # fmt: skip
    return fig


def _policy_bars(
    rows: Iterable[Row], field: str, groups: Sequence[tuple[Any, str]], title: str,
    where: Where | None,
) -> Figure:
    """Grouped bars: best ratio per policy, one bar per (value of `field`, label) in `groups`."""
    series = best(rows, "policy", (field,), where)
    policies = sorted({p for points in series.values() for p, _ in points})
    fig, ax = _axes(title, "policy", "best ratio")
    width = 0.8 / len(groups)
    for i, (value, label) in enumerate(groups):
        got = dict(series.get((value,), []))
        heights = [got.get(p, math.nan) for p in policies]
        offsets = [j + (i - (len(groups) - 1) / 2) * width for j in range(len(policies))]
        ax.bar(offsets, heights, width, label=label)
    ax.set_xticks(range(len(policies)), policies, rotation=20, ha="right")  # long names overlap
    ax.legend(fontsize="small")
    return fig


def ratio_by_overlap(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """Grouped bars: best ratio per policy, without and with overlapping requests."""
    return _policy_bars(rows, "overlap", ((False, "no overlap"), (True, "overlap")),
                        "Best ratio with and without overlap", where)  # fmt: skip


def ratio_by_reuse(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """Grouped bars: best ratio per policy, with immediate reuse (version 1) and delayed reuse
    (version 2). Filter to overlapping rows: without overlap the two are the same model."""
    return _policy_bars(rows, "reuse", (("immediate", "immediate reuse"),
                                        ("delayed", "delayed reuse")),
                        "Best ratio with immediate and delayed reuse", where)  # fmt: skip


def ratio_by_holes(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """Grouped bars: best ratio per policy on a prefix-closed cache and with holes (stretch B).
    Rows written before the holes axis count as prefix-closed."""
    rows = [{**r, "holes": r.get("holes", False)} for r in rows]
    return _policy_bars(rows, "holes", ((False, "prefix-closed"), (True, "holes")),
                        "Best ratio on a prefix-closed cache and with holes", where)  # fmt: skip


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
    series = aggregate(rows, "multiple", "compute_saving", ("policy",), fmean, where)
    fig = _lines(series, "Compute saving against cache size",
                 "cache size (multiple of peak pinned)", "compute saving", logx=True)
    fig.axes[0].set_ylim(bottom=0)
    _multiple_ticks(fig.axes[0], {x for pts in series.values() for x, _ in pts})
    return fig


# --- E1 small multiples ---------------------------------------------------------------------

# Fixed policy -> (colour, marker, line style). Colours are categorical slots 1-8 of a palette
# checked for colour-blind separation; markers repeat identity so it never rests on colour
# alone. cost_aware equals LRU under uniform cost, so it is dashed with hollow markers to stay
# visible on top of it. Unknown series (PrefixSim rows) take the spare slots, then grey.
POLICY_STYLE: dict[str, tuple[str, str, str]] = {
    "lru": ("#257de0", "o", "-"),
    "fifo": ("#f47230", "s", "-"),
    "lfu": ("#00b894", "^", "-"),
    "cost_aware": ("#f2a600", "D", "--"),
    "random": ("#ee7fac", "v", "-"),
    "random_leaf": ("#008a17", "P", "-"),
}
_SPARE = [("#6a4ce2", "X", ":"), ("#ec4647", "*", ":")]
_TEXT, _TEXT2 = "#191919", "#666666"


def _style(policy: str, spare: dict[str, tuple[str, str, str]]) -> tuple[str, str, str]:
    if policy in POLICY_STYLE:
        return POLICY_STYLE[policy]
    if policy not in spare:
        spare[policy] = _SPARE[len(spare)] if len(spare) < len(_SPARE) else ("#999999", ".", ":")
    return spare[policy]


def _multiple_ticks(ax: Axes, xs: Iterable[float]) -> None:
    ticks = sorted(set(xs))
    ax.set_xticks(ticks, [f"{x:g}×" for x in ticks])
    ax.minorticks_off()


def _trace_order(rows: Sequence[Row]) -> list[str]:
    seen: dict[str, None] = {}
    for r in rows:
        seen.setdefault(r["trace"], None)
    return list(seen)


def _panel_title(trace: str) -> str:
    """'traceA[:4000]' -> 'traceA (first 4,000)'."""
    name, _, rest = trace.partition("[:")
    return f"{name} (first {int(rest.rstrip(']')):,})" if rest.rstrip("]").isdigit() else trace


def _grid(rows: Iterable[Row], where: Where | None, delta: bool) -> Figure:
    picked = select(rows, where)
    if not picked:
        raise ValueError(f"no rows match {dict(where or {})}")
    series = aggregate(picked, "multiple", "compute_saving", ("trace", "policy"), fmean)
    traces = _trace_order(picked)
    policies = [p for p in POLICY_STYLE if any(k[1] == p for k in series)]
    policies += sorted({k[1] for k in series} - set(policies))
    if delta and "lru" not in policies:
        raise ValueError("the difference plot needs LRU rows as its baseline")
    cols = min(3, len(traces))
    nrows = math.ceil(len(traces) / cols)
    fig = Figure(figsize=(3.4 * cols, 2.5 * nrows + 0.9), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, cols, squeeze=False, sharex=True, sharey=delta)
    spare: dict[str, tuple[str, str, str]] = {}
    for i, trace in enumerate(traces):
        ax = axes[i // cols][i % cols]
        base = dict(series.get((trace, "lru"), []))
        for policy in policies:
            if delta and policy == "lru":
                continue
            pts = series.get((trace, policy))
            if not pts:
                continue
            xs = [x for x, _ in pts]
            ys = [100 * (y - base[x]) if delta else y for x, y in pts if not delta or x in base]
            colour, marker, ls = _style(policy, spare)
            hollow = ls == "--"
            ax.plot(xs[: len(ys)], ys, color=colour, marker=marker, linestyle=ls, linewidth=1.5,
                    markersize=5, markerfacecolor="white" if hollow else colour,
                    label=policy)  # fmt: skip
        if delta:
            ax.axhline(0, color=_TEXT2, linewidth=1, zorder=0, label="lru (baseline)")
        ax.set_xscale("log")
        _multiple_ticks(ax, [x for pts in series.values() for x, _ in pts])
        ax.set_title(_panel_title(trace), fontsize="medium", color=_TEXT)
        ax.grid(True, alpha=0.25)
        ax.tick_params(colors=_TEXT2, labelsize="small")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if not delta:
            ax.set_ylim(bottom=0)
    for j in range(len(traces), nrows * cols):
        axes[j // cols][j % cols].set_visible(False)
    what = ("compute saving minus LRU's (percentage points)" if delta else "compute saving")
    fig.supxlabel("cache size (multiple of the slice's peak pinned blocks)", color=_TEXT,
                  fontsize="medium")  # fmt: skip
    fig.supylabel(what, color=_TEXT, fontsize="medium")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(len(labels), 7),
               frameon=False, fontsize="small")  # fmt: skip
    return fig


def saving_grid(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """E1: one panel per trace, compute saving against cache size (as a multiple of the
    slice's peak pinned blocks), one line per policy."""
    return _grid(rows, where, delta=False)


def saving_vs_lru_grid(rows: Iterable[Row], where: Where | None = None) -> Figure:
    """E1: one panel per trace, each policy's compute saving minus LRU's, in percentage points.
    The policies sit within a few points of each other, so this is where they differ."""
    return _grid(rows, where, delta=True)


PLOTS: dict[str, Callable[..., Figure]] = {
    f.__name__: f
    for f in (ratio_vs_length, ratio_vs_capacity, ratio_vs_capacity_share,
              ratio_vs_evaluations, ratio_vs_evaluations_grid, ratio_by_overlap, ratio_by_reuse,
              ratio_by_holes,
              saving_vs_capacity, saving_vs_capacity_per_trace, saving_vs_multiple,
              saving_grid, saving_vs_lru_grid)
}
