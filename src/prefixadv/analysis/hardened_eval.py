"""E6: the hardened policy against its base policy, worst case and traces (plan §7 M4, §8).

Three measurements, written to one results file and told apart by `kind`:

- `kind: "ratio"`: a fresh adversarial search against every policy on the same cells with the
  same seeds (analysis/adversarial.run_grid, so the rows follow E2's schema). Each policy is
  searched on its own: replaying lfu's worst sequences against hardened would only show that
  hardened avoids sequences built for another rule.
- `kind: "pattern"`: every policy on the fixed sequences of `PATTERNS`, repeated to each search
  length, on the search's universes and costs with room for every session but one. The search
  does not find hardened's bad sequences, so without these its worst case looks like LRU's.
- `kind: "trace"`: compute saving on the E1 trace slices (analysis/e1), to see what the change
  costs on real traffic.

    run:
      policies: [lfu, hardened, lru]       # before, after, and lru for reference
      search:                              # run_grid's mapping (see analysis/adversarial),
        universes: [[3, 4, 0]]             # without `policies`
        ...
      traces:                              # E1's `run` keys; `workers` 0 means every core
        slices: [{name: ..., path: ..., requests: 4000}]
        multiples: [0.5, 1, 2, 4, 8]
        read_trace: {...}
        read_lcp: {...}
        seed: 0
        workers: 0

The search rows are also left in `<results stem>.search.jsonl`, and an interrupted search
resumes from there as E2 does. The trace side is short; it runs first, so that a trace that
cannot be read does not cost a finished search, and is simply run again.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from prefixadv.adversary.objective import ratio
from prefixadv.analysis import e1, plots
from prefixadv.analysis.adversarial import cells, git_commit, run_grid
from prefixadv.analysis.concurrency import suggest_capacity
from prefixadv.model import CostModel, Instance, Universe
from prefixadv.policies.base import available, make_policy
from prefixadv.timing import sequential

if TYPE_CHECKING:
    from prefixadv.experiments import Config

SEARCH_FILE_SUFFIX = ".search.jsonl"

# Periodic request orders over m sessions, by m. `cycle` is E2's lower-bound family.
# `reuse_cycle` approaches a supremum ratio from below at finite n against hardened with m
# paths and room for m - 1 (3 for m = 3, 5 for m = 4; verified finite values m = 3: 5/2 at
# n = 40, 30/11 at n = 80, 20/7 at n = 160; m = 4: 33/8 at n = 80, 133/30 at n = 160,
# 19/4 at n = 320). That no sequence of whole paths does better is a maximum ratio cycle over
# hardened's state and OPT's work function (tests/test_hardened.py; m = 4 is marked slow).
# Random-start local search did not find these sequences.
PATTERNS: dict[int, dict[str, tuple[int, ...]]] = {
    3: {"cycle": (0, 1, 2), "reuse_cycle": (0, 0, 1, 2, 1, 1, 0, 2)},
    4: {"cycle": (0, 1, 2, 3),
        "reuse_cycle": (1, 1, 3, 2, 0, 3, 2, 2, 1, 0, 3, 1, 0, 0, 2, 3, 1, 2, 3, 3, 0, 1, 2, 0)},
}  # fmt: skip


def _check_run(run: Mapping[str, Any]) -> None:
    unknown = sorted(set(run) - {"policies", "search", "traces"})
    if unknown:
        raise ValueError(f"run: unknown keys {', '.join(unknown)}")
    policies = run.get("policies")
    if not isinstance(policies, list) or not policies:
        raise ValueError("run: 'policies' must be a non-empty list")
    for p in policies:
        if p not in available():
            raise ValueError(f"run: unknown policy {p!r}; known: {', '.join(available())}")
    if "lru" not in policies:  # E6's trace/pattern baseline; its plots need it present
        raise ValueError("run: 'policies' must include 'lru'")
    for key in ("search", "traces"):
        if not isinstance(run.get(key), dict):
            raise ValueError(f"run: {key!r} must be a mapping")  # noqa: TRY004
    if "policies" in run["search"]:
        raise ValueError("run.search: set 'policies' once, at the top of 'run'")
    cells({**run["search"], "policies": policies})  # the grid is read only after the traces
    traces = run["traces"]
    unknown = sorted(set(traces) - {"slices", "multiples", "read_trace", "read_lcp", "seed",
                                    "workers"})  # fmt: skip
    if unknown:
        raise ValueError(f"run.traces: unknown keys {', '.join(unknown)}")
    for key in ("slices", "multiples"):
        if not isinstance(traces.get(key), list) or not traces[key]:
            raise ValueError(f"run.traces: {key!r} must be a non-empty list")
    mults = traces["multiples"]
    if not all(isinstance(m, int | float) and not isinstance(m, bool) and m > 0 for m in mults):
        raise ValueError("run.traces: 'multiples' must be positive numbers")
    for key in ("read_trace", "read_lcp"):
        if key in traces and not isinstance(traces[key], Mapping):
            raise ValueError(f"run.traces: {key!r} must be a mapping")
    if not e1._is_int(traces.get("seed", 0)):
        raise ValueError("run.traces: 'seed' must be an integer")
    workers = traces.get("workers", 0)
    if not e1._is_int(workers) or workers < 0:
        raise ValueError("run.traces: 'workers' must be an integer >= 0")
    for sl in traces["slices"]:
        if not isinstance(sl, Mapping):
            raise ValueError("run.traces: a slice must be a mapping")  # noqa: TRY004
        extra = sorted(set(sl) - {"name", "path", "requests"})
        if extra:
            raise ValueError(f"run.traces: a slice has unknown keys {', '.join(extra)}")
        missing = sorted({"name", "path", "requests"} - set(sl))
        if missing:
            raise ValueError(f"run.traces: a slice lacks {', '.join(missing)}")
        if not isinstance(sl["name"], str) or not isinstance(sl["path"], str):
            raise ValueError("run.traces: a slice's 'name' and 'path' must be strings")  # noqa: TRY004
        if not e1._is_int(sl["requests"]) or sl["requests"] < 1:
            raise ValueError("run.traces: a slice's 'requests' must be a positive integer")
        e1._is_lcp(Path(sl["path"]))  # raises on an unknown suffix
    for sl in traces["slices"]:
        if not Path(sl["path"]).exists():  # fail before the search, not after it
            raise ValueError(f"run.traces: {sl['path']} not found")


def _slice_rows(sl: Mapping[str, Any], traces: Mapping[str, Any], policies: list[str],
                commit: str) -> list[dict[str, Any]]:  # fmt: skip
    """Every policy at every capacity on one trace slice."""
    path = Path(sl["path"])
    kwargs = traces.get("read_lcp" if e1._is_lcp(path) else "read_trace", {})
    uni, seq = e1.load_slice(path, sl["requests"], **kwargs)
    multiples = traces["multiples"]
    caps = e1.capacities(suggest_capacity(seq), multiples)
    label = f"{sl['name']}[:{sl['requests']}]"
    seed = traces.get("seed", 0)
    rows = []
    for policy in policies:
        got = e1.run_e1(policy, label, uni, seq, caps, seed=seed)
        for row, m in zip(got, multiples, strict=True):
            rows.append({**row, "experiment": "E6", "kind": "trace", "multiple": m,
                         "source": "ours", "cost_model": "uniform", "seed": seed,
                         "commit": commit})  # fmt: skip
    return rows


def trace_rows(traces: Mapping[str, Any], policies: list[str]) -> list[dict[str, Any]]:
    """One row per (slice, policy, capacity), in that order, slices in parallel."""
    slices = traces["slices"]
    commit = git_commit()
    workers = min(traces.get("workers", 0) or os.cpu_count() or 1, len(slices))
    args = (slices, [traces] * len(slices), [policies] * len(slices), [commit] * len(slices))
    if workers == 1:
        per_slice = list(map(_slice_rows, *args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            per_slice = list(pool.map(_slice_rows, *args))
    return [row for rows in per_slice for row in rows]


def pattern_rows(search: Mapping[str, Any], policies: list[str]) -> list[dict[str, Any]]:
    """Every policy on every `PATTERNS` order, one request at a time and immediate reuse, for
    each (universe, cost, length) of the search mapping that has patterns, at the capacity
    that holds the shared prefix and every session but one."""
    commit = git_commit()
    grids = [{**search, **g} for g in search.get("grids", [{}])]
    wanted = dict.fromkeys(
        (m, d, s, cost, n)
        for g in grids
        for m, d, s in g["universes"]
        for cost in g["costs"]
        for n in g["lengths"]
    )
    rows = []
    for m, depth, shared, cost, n in wanted:
        uni = Universe.chains(m, depth, shared)
        inst = Instance(uni, shared + (m - 1) * depth, CostModel.parse(cost))
        paths = [uni.path(shared + (i + 1) * depth - 1) for i in range(m)]
        for name, order in PATTERNS.get(m, {}).items():
            seq = sequential([paths[order[i % len(order)]] for i in range(n)])
            for policy in policies:
                if make_policy(policy).randomized:
                    continue  # these rows carry one exact ratio
                res = ratio(policy, seq, inst)
                rows.append({
                    "experiment": "E6", "kind": "pattern", "pattern": name, "policy": policy,
                    "sessions": m, "depth": depth, "shared": shared, "capacity": inst.capacity,
                    "cost": cost, "length": n, "ratio": float(res.ratio),
                    "ratio_exact": str(res.ratio), "gap": res.gap, "opt_cost": res.opt_cost,
                    "policy_cost": res.policy_cost, "overlap": False, "reuse": "immediate",
                    "durations": [1], "commit": commit,
                })  # fmt: skip
    return rows


def run_config(config: Config) -> None:
    """Run E6 as `config.run` describes and write every kind of row to `config.results`."""
    run = config.run
    _check_run(run)
    policies = run["policies"]
    results = Path(config.results)
    search_file = results.with_name(results.stem + SEARCH_FILE_SUFFIX)
    traced = trace_rows(run["traces"], policies)  # first: minutes, against hours of search
    ratios = run_grid({**run["search"], "policies": policies}, "E6", search_file)
    rows = [{**r, "kind": "ratio"} for r in ratios]
    rows += pattern_rows(run["search"], policies) + traced
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text("".join(json.dumps(r) + "\n" for r in rows))


# --- the figures ----------------------------------------------------------------------------


def _of_kind(rows: Iterable[plots.Row], kind: str, where: plots.Where | None) -> list[plots.Row]:
    picked = [r for r in plots.select(rows, where) if r.get("kind") == kind]
    if not picked:
        raise ValueError(f"no E6 {kind} rows match {dict(where or {})}")
    return picked


def e6_worst_ratio(rows: Iterable[plots.Row], where: plots.Where | None = None) -> Figure:
    """Worst and median ratio against sequence length, one line per policy: solid lines are what
    the search found, and the dashed lines of the worst panel are the fixed `PATTERNS`
    sequences. Filter to one reuse rule with `where` if the rows hold both."""
    rows = list(rows)
    picked = _of_kind(rows, "ratio", where)
    built = [r for r in plots.select(rows, where) if r.get("kind") == "pattern"]
    policies = [p for p in ("lfu", "hardened", "lru") if any(r["policy"] == p for r in picked)]
    policies += sorted({r["policy"] for r in picked} - set(policies))
    fig = Figure(figsize=(7.2, 3.4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharey=True)
    spare: dict[str, tuple[str, str, str]] = {}
    styles = {p: plots._style(p, spare) for p in policies}
    for ax, (title, reduce) in zip(axes, (("worst cell", max), ("median cell", median)),
                                   strict=True):  # fmt: skip
        series = plots.aggregate(picked, "length", "ratio", ("policy",), reduce)
        for p in policies:
            xs, ys = zip(*series[(p,)], strict=True)
            colour, marker, _ = styles[p]
            ax.plot(xs, ys, color=colour, marker=marker, linewidth=1.5, label=p)
        if reduce is max and built:
            fixed = plots.aggregate(built, "length", "ratio", ("policy",), max)
            for p in policies:
                if (p,) in fixed:
                    xs, ys = zip(*fixed[(p,)], strict=True)
                    ax.plot(xs, ys, color=styles[p][0], marker=styles[p][1], linewidth=1.2,
                            linestyle="--", markerfacecolor="none",
                            label=f"{p}, fixed sequences")  # fmt: skip
        ax.set_title(title, fontsize="medium")
        ax.set_xticks(sorted({r["length"] for r in picked}))
        ax.grid(True, alpha=0.25)
    axes[0].set_ylim(bottom=1)
    fig.supxlabel("sequence length", fontsize="medium")
    fig.supylabel("ratio found (policy / OPT)", fontsize="medium")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=min(3, len(labels)), frameon=False,
               fontsize="small")  # fmt: skip
    return fig


def e6_trace_saving(rows: Iterable[plots.Row], where: plots.Where | None = None) -> Figure:
    """One panel per trace: each policy's compute saving minus LRU's, in percentage points."""
    return plots.saving_vs_lru_grid(_of_kind(rows, "trace", where))


PLOTS = {"e6_worst_ratio": e6_worst_ratio, "e6_trace_saving": e6_trace_saving}
