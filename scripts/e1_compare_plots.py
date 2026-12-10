"""E1 comparison figures and tables from the benchmark results.

    python scripts/e1_compare_plots.py

Reads every finished PrefixSim log (experiments/results/e1_prefixsim/logs) and the slice
comparison (experiments/results/e1_slices.jsonl), writes three figures to experiments/figures/
and prints the numbers behind them as markdown tables:

  e1_compare_algorithms.png     compute saving against cache size, six traces, uniform cost
  e1_compare_costaware.png      the same under the Qwen3-Coder position-weighted cost model
  e1_compare_ours_vs_prefixsim.png  the gap between our simulator and PrefixSim on trace slices

The charts follow the dataviz skill's palette: a colour per algorithm that stays the same in every
figure, the offline optimum in ink, and the random baseline in grey.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "experiments" / "figures"
SLICES = ROOT / "experiments" / "results" / "e1_slices.jsonl"
SLICES_META = ROOT / "experiments" / "results" / "e1_slices_meta.json"

# Chart chrome and ink (dataviz reference palette, light mode)
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# One colour per algorithm, the same in every figure. The first three slots pass the all-pairs
# colour checks together; lru + gdsf_compute (slot 5) pass as a pair.
COLOR = {"lru": "#2a78d6", "fifo": "#eb6834", "lfu": "#1baf7a", "gdsf_compute": "#e87ba4"}
LABEL = {
    "belady": "Belady (offline best)", "belady_compute": "Belady (offline best)",
    "lru": "LRU", "fifo": "FIFO", "lfu": "LFU", "random": "random",
    "random_compute": "sampled cost/recency", "gdsf_compute": "GDSF (cost-aware)",
}
# peak pinned blocks per trace, from docs/concurrency.md (Madsys: its first 20k / 40k requests)
NEEDS = {"traceA": 33_649, "traceB": 13_270, "thinking": 36_932, "coder": 70_706,
         "freeinference": 55_770, "chutes": 35_044}
TRACES = ["traceA", "traceB", "thinking", "coder", "freeinference", "chutes"]


# --- data ------------------------------------------------------------------------------------


def series_by_policy(rows: list[dict], trace: str) -> dict[str, list[tuple[int, float]]]:
    """{algorithm: [(capacity, compute_saving), ...]} for one trace, sorted by capacity."""
    out: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in rows:
        if r["trace"] == trace:
            out[r["policy"].split(" (")[0]].append((r["capacity"], r["compute_saving"]))
    return {k: sorted(v) for k, v in out.items()}


def slice_gaps(rows: list[dict]) -> dict[tuple[str, str, int], float]:
    """{(slice, algorithm, capacity): ours - PrefixSim} for every pair present in both."""
    ours, ref = {}, {}
    for r in rows:
        algo, _, who = r["policy"].partition(" (")
        key = (r["trace"], algo, r["capacity"])
        (ref if who.startswith("PrefixSim") else ours)[key] = r["compute_saving"]
    return {k: ours[k] - ref[k] for k in ours if k in ref}


def load_grid_rows() -> list[dict]:
    spec = importlib.util.spec_from_file_location("e1_prefixsim", ROOT / "scripts/e1_prefixsim.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["e1_prefixsim"] = mod
    spec.loader.exec_module(mod)
    rows = []
    for log in sorted((mod.OUT / "logs").glob("*.txt")):
        res = mod.parse_results(log.read_text())
        if res:
            rows.append(mod.e1_row(log.name.split("__")[0], res[0]))
    return rows


# --- drawing ---------------------------------------------------------------------------------


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
    return plt


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _kfmt(v: float, _=None) -> str:
    return f"{v / 1_048_576:g}M" if v >= 1_048_576 else f"{v / 1024:g}k"


def _legend(fig, handles) -> None:
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 0.955), handlelength=2.2, columnspacing=2.0)


def curves_figure(rows, cost_model, ceiling, rest, title, note, path) -> None:
    """Six panels, one per trace: compute saving against cache size, one line per algorithm."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    plt = _plt()
    rows = [r for r in rows if r["cost_model"] == cost_model]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), sharex=True)
    for ax, trace in zip(axes.flat, TRACES):
        _style(ax)
        data = series_by_policy(rows, trace)
        for algo in [*rest, ceiling]:
            if algo not in data:
                continue
            xs, ys = zip(*data[algo])
            if algo == ceiling:
                kw = {"color": INK, "linewidth": 2.2, "zorder": 3}
            elif algo in COLOR:
                kw = {"color": COLOR[algo], "linewidth": 2, "zorder": 4}
            else:
                kw = {"color": MUTED, "linewidth": 1.6, "zorder": 2}
            ax.plot(xs, ys, marker="o", markersize=5, solid_capstyle="round",
                    markeredgecolor=SURFACE, markeredgewidth=1.5, **kw)
        ax.axvline(NEEDS[trace], color=AXIS, linewidth=1, zorder=1)
        ax.text(NEEDS[trace], 1.0, " in-flight peak", transform=ax.get_xaxis_transform(),
                color=MUTED, fontsize=7.5, va="bottom", ha="left")
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(FuncFormatter(_kfmt))
        ax.set_xticks([2**k for k in range(12, 21, 2)])
        ax.set_title(trace)
    for ax in axes[:, 0]:
        ax.set_ylabel("compute saving")
    for ax in axes[1]:
        ax.set_xlabel("cache size (blocks)")
    handles = []
    for algo in [ceiling, *rest]:
        color = INK if algo == ceiling else COLOR.get(algo, MUTED)
        handles.append(Line2D([0], [0], color=color, linewidth=2, marker="o", markersize=5,
                              label=LABEL[algo]))
    _legend(fig, handles)
    fig.suptitle(title, x=0.012, y=0.995, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.012, 0.012, textwrap.fill(note, 190), color=INK2, fontsize=8, ha="left",
             va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gap_figure(rows, meta, path) -> None:
    """One panel per slice: ours minus PrefixSim in compute saving, at each cache size."""
    from matplotlib.lines import Line2D

    plt = _plt()
    gaps = slice_gaps(rows)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharey=True)
    for ax, m in zip(axes.flat, meta):
        _style(ax)
        caps = m["capacities"]
        xs = list(range(len(caps)))
        ax.axhline(0, color=INK, linewidth=1, zorder=1)
        for algo in ("lru", "fifo"):
            ys = [gaps.get((m["trace"], algo, c)) for c in caps]
            ax.plot(xs, ys, color=COLOR[algo], linewidth=2, marker="o", markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.set_xticks(xs, [f"{x:g}x" for x in m["multiples"]])
        ax.set_title(m["trace"])
    for ax in axes[:, 0]:
        ax.set_ylabel("ours - PrefixSim")
    for ax in axes[1]:
        ax.set_xlabel("cache size (x peak in-flight blocks)")
    _legend(fig, [Line2D([0], [0], color=COLOR[a], linewidth=2, marker="o", markersize=5,
                         label=a.upper()) for a in ("lru", "fifo")])
    fig.suptitle("Our simulator against PrefixSim on trace slices: difference in compute saving",
                 x=0.012, y=0.995, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.012, 0.012, "Positive: ours saves more. Below 1x the cache cannot hold what is "
             "in flight, and the two simulators handle that differently on purpose. "
             "Our side uses test-only LRU/FIFO.", color=INK2, fontsize=8, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- tables ----------------------------------------------------------------------------------


def algorithm_table(rows, cap: int, cost_model: str, ceiling: str, algos) -> str:
    cols = [a for a in [*algos, ceiling]]
    head = "| trace | " + " | ".join(LABEL[a] if a != ceiling else "Belady" for a in cols) + \
           " | LRU's distance from Belady |\n|---|" + "---|" * (len(cols) + 1)
    lines = [head]
    for t in TRACES:
        s = {a: dict(v) for a, v in series_by_policy(
            [r for r in rows if r["cost_model"] == cost_model], t).items()}
        vals = [s.get(a, {}).get(cap) for a in cols]
        if any(v is None for v in vals):
            continue
        gap = s[ceiling][cap] - s["lru"][cap]
        lines.append(f"| {t} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {gap:.3f} |")
    return "\n".join(lines)


def gap_table(rows, meta) -> str:
    gaps = slice_gaps(rows)
    head = ("| slice | LRU gap at 0.5x | LRU gap at 1x and up (largest) "
            "| FIFO gap at 1x and up (range) |")
    lines = [head, "|---|---|---|---|"]
    for m in meta:
        t, caps = m["trace"], m["capacities"]
        lru = [gaps[(t, "lru", c)] for c in caps]
        fifo = [gaps[(t, "fifo", c)] for c in caps[1:]]
        lines.append(f"| {t} | {lru[0]:+.3f} | {max(lru[1:], key=abs):+.3f} | "
                     f"{min(fifo):+.3f} to {max(fifo):+.3f} |")
    return "\n".join(lines)


def main() -> int:
    grid = load_grid_rows()
    slices = [json.loads(ln) for ln in SLICES.open()]
    meta = json.loads(SLICES_META.read_text())

    note = ("The vertical line marks the cache size needed to hold every in-flight request at once "
            "(freeinference and chutes: measured on their first 20k / 40k requests). "
            "freeinference and chutes have no results below 16k blocks: PrefixSim needs over "
            "10 GB there.")
    curves_figure(grid, "uniform", "belady", ["random", "fifo", "lfu", "lru"],
                  "Compute saving against cache size, PrefixSim on the full traces (uniform cost)",
                  note, FIGS / "e1_compare_algorithms.png")
    curves_figure(grid, "qwen3coder30b_blksz_16", "belady_compute",
                  ["random_compute", "gdsf_compute", "lru"],
                  "Compute saving against cache size, Qwen3-Coder position-weighted cost "
                  "(deeper blocks cost more)", note, FIGS / "e1_compare_costaware.png")
    gap_figure(slices, meta, FIGS / "e1_compare_ours_vs_prefixsim.png")

    print("## Compute saving at a 65,536-block cache (uniform cost)\n")
    print(algorithm_table(grid, 65_536, "uniform", "belady", ["random", "fifo", "lfu", "lru"]))
    print("\n## Same, position-weighted cost\n")
    print(algorithm_table(grid, 65_536, "qwen3coder30b_blksz_16", "belady_compute",
                          ["random_compute", "lru", "gdsf_compute"]))
    print("\n## Ours minus PrefixSim, on the slices\n")
    print(gap_table(slices, meta))
    print(f"\n{len(grid)} grid results used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
