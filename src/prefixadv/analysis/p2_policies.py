"""E5, realism: does LFU actually lose on the P2 matches? (docs/notes/m4_findings.md, "Pending").

`trace_match` counts P2 windows from the request order alone: a run of `window` requests from
exactly two sessions whose F distinct blocks fit in K, next to H blocks used at least `count`
times before and not in the run, with F + H > K. That says LFU *could* be holding stale hot
blocks; it does not say LFU pays for it. Here the policies are simulated on the whole slice and
their misses are read inside the windows.

The measure is the *repeat miss*: a block admitted a second time inside the same window. The
window's blocks fit in K, so a policy that kept them would admit each at most once; every repeat
is a miss that keeping the window's own blocks would have avoided. (Blocks pinned by requests
still in flight from before the window also take room, so even OPT may repeat a few; that is
why the policies are compared with each other, and matches with a control.)

The control windows are two-session runs that fit in K but do not match (F + H <= K), taken
greedily from the left, disjoint from each other and from the matches. Rows are one per
(trace, multiple, window, count, policy, kind), kind "match" or "control", with sums over the
windows: requests, block accesses, distinct blocks, misses and repeat misses.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from prefixadv import trace_io
from prefixadv.analysis.e1 import _is_lcp, capacities
from prefixadv.analysis.plots import select
from prefixadv.analysis.trace_match import (
    P2_DEFAULTS,
    Chains,
    Trace,
    _Hot,
    _label,
    load_jsonl,
    load_lcp,
    peak_pinned,
    two_session_starts,
    universe_size,
)
from prefixadv.model import CostModel, Instance, TimedRequest
from prefixadv.policies.base import make_policy
from prefixadv.simulator import simulate

if TYPE_CHECKING:
    from prefixadv.experiments import Config

POLICIES = ("lfu", "hardened", "lru")


def p2_windows(
    chains: Chains, sessions: Sequence[int], capacity: int, window: int, count: int
) -> tuple[list[int], list[int]]:
    """(matches, controls): the start of each window. The matches are exactly the ones
    `trace_match.p2_measures` counts (same greedy scan); the controls are the fitting
    two-session windows that do not match, disjoint from every match and from each other."""
    candidates = two_session_starts(sessions, window)
    hot = _Hot(chains, count, universe_size(chains))
    matches, fitting_rest = [], []
    free = 0
    for s in candidates:
        if s < free:
            continue
        hot.advance(s)
        f, h = hot.window(np.unique(np.concatenate(chains[s : s + window])))
        if f > capacity:
            continue
        if f + h > capacity:
            matches.append(s)
            free = s + window
        else:
            fitting_rest.append(s)
    taken = np.zeros(len(chains) + window, dtype=bool)
    for s in matches:
        taken[s : s + window] = True
    controls = []
    for s in fitting_rest:
        if not taken[s : s + window].any():
            controls.append(s)
            taken[s : s + window] = True
    return matches, controls


def admissions(
    policy: str, trace: Trace, capacity: int, record: np.ndarray, seed: int = 0
) -> dict[int, np.ndarray]:
    """Simulate `policy` on the slice (version 1, uniform cost) and return, for each request
    index t with `record[t]`, the blocks its start admitted (its misses)."""
    seq = [
        TimedRequest(tuple(c.tolist()), s, e)
        for c, s, e in zip(trace.blocks, trace.starts, trace.ends, strict=True)
    ]
    universe = trace_io.build_universe(r.blocks for r in seq)
    pol = make_policy(policy)
    log: dict[int, list[int]] = {}
    inner = pol.on_admit

    def on_admit(t: int, block: int, depth: int) -> None:
        if record[t]:
            log.setdefault(t, []).append(block)
        inner(t, block, depth)

    pol.on_admit = on_admit  # type: ignore[method-assign]  # the simulator calls the instance's
    simulate(pol, seq, Instance(universe, capacity, CostModel()), seed=seed)
    return {t: np.asarray(blocks, dtype=np.int64) for t, blocks in log.items()}


def window_sums(
    chains: Chains, admitted: Mapping[int, np.ndarray], starts: Iterable[int], window: int
) -> dict[str, int]:
    """Sums over the windows: requests, accesses, distinct blocks, misses, repeat misses."""
    out = dict.fromkeys(("windows", "requests", "accesses", "distinct", "misses", "repeats"), 0)
    empty = np.zeros(0, dtype=np.int64)
    for s in starts:
        span = range(s, min(s + window, len(chains)))
        missed = np.concatenate([admitted.get(t, empty) for t in span])
        out["windows"] += 1
        out["requests"] += len(span)
        out["accesses"] += sum(len(chains[t]) for t in span)
        out["distinct"] += len(np.unique(np.concatenate([chains[t] for t in span])))
        out["misses"] += len(missed)
        out["repeats"] += len(missed) - len(np.unique(missed))
    return out


def measure_slice(
    trace: Trace,
    multiples: Sequence[float],
    windows: Sequence[int],
    counts: Sequence[int],
    policies: Sequence[str] = POLICIES,
    seed: int = 0,
) -> Iterator[dict[str, Any]]:
    """The rows of one slice, without its labels."""
    peak = peak_pinned(trace)
    for multiple, capacity in zip(multiples, capacities(peak, multiples), strict=True):
        found = {
            (w, c): p2_windows(trace.blocks, trace.sessions, capacity, w, c)
            for w in windows
            for c in counts
        }
        record = np.zeros(len(trace.blocks), dtype=bool)
        for (w, _), (matches, controls) in found.items():
            for s in (*matches, *controls):
                record[s : s + w] = True
        for policy in policies:
            admitted = admissions(policy, trace, capacity, record, seed) if record.any() else {}
            for (w, c), (matches, controls) in found.items():
                for kind, starts in (("match", matches), ("control", controls)):
                    yield {
                        "multiple": multiple,
                        "capacity": capacity,
                        "peak_pinned": peak,
                        "window": w,
                        "count": c,
                        "policy": policy,
                        "kind": kind,
                        **window_sums(trace.blocks, admitted, starts, w),
                    }


def _slice_rows(job: tuple[Mapping[str, Any], Mapping[str, Any], str]) -> list[dict[str, Any]]:
    sl, run, experiment = job
    began = time.perf_counter()
    path = Path(sl["path"])
    lcp = _is_lcp(path)
    read = {**run.get("read_lcp" if lcp else "read_trace", {}), **sl.get("read", {})}
    session = sl.get("session", "chat")
    loader = load_lcp if lcp else load_jsonl
    trace = loader(path, sl["requests"], session=session, **read)
    p2 = {**P2_DEFAULTS, **run.get("p2", {})}
    head = {
        "experiment": experiment,
        "part": "p2_policies",
        "trace": _label(sl),
        "session_key": session,
        "read": read,
    }
    rows = [
        {**head, **row}
        for row in measure_slice(
            trace,
            run["multiples"],
            p2["windows"],
            p2["counts"],
            run.get("policies", POLICIES),
            run.get("seed", 0),
        )
    ]
    print(f"{head['trace']} ({session}): {time.perf_counter() - began:.1f}s", flush=True)
    return rows


def run_config(config: Config) -> None:
    """`config.run`: slices and multiples as in `trace_match.run_config`, optional p2 (windows,
    counts), policies, seed and workers (one process per slice)."""
    from prefixadv.experiments import ConfigError, _keys

    run = dict(config.run or {})
    _keys(run, {"slices", "multiples"}, {"read_trace", "read_lcp", "p2", "policies", "seed",
                                         "workers"}, "run")  # fmt: skip
    if not run["slices"] or not run["multiples"]:
        raise ConfigError("run: 'slices' and 'multiples' must be non-empty lists")
    for policy in run.get("policies", POLICIES):
        make_policy(policy)  # raises on an unknown name
    jobs = [(sl, run, config.experiment) for sl in run["slices"]]
    config.results.parent.mkdir(parents=True, exist_ok=True)
    workers = run.get("workers", 1)
    with config.results.open("w") as out:
        if workers <= 1:
            results: Iterable[list[dict[str, Any]]] = map(_slice_rows, jobs)
            pool = None
        else:
            pool = ProcessPoolExecutor(workers)
            results = pool.map(_slice_rows, jobs)
        try:
            for rows in results:
                out.writelines(json.dumps(r) + "\n" for r in rows)
                out.flush()
        finally:
            if pool is not None:
                pool.shutdown()


# --- the figure -----------------------------------------------------------------------------


def repeat_miss_share(rows: Iterable[Mapping], where: Mapping[str, Any] | None = None) -> Figure:
    """Repeat misses over block accesses, inside P2 matches (solid) and control windows
    (dashed), against the capacity multiple: one panel per trace, one colour per policy. Drawn
    at one window and count: by default 8 and 4; `where` narrows the rows."""
    picked = select([r for r in rows if r.get("part") == "p2_policies"], where)
    if not picked:
        raise ValueError(f"no p2_policies rows match {dict(where or {})}")
    window = 8 if any(r["window"] == 8 for r in picked) else min(r["window"] for r in picked)
    count = 4 if any(r["count"] == 4 for r in picked) else min(r["count"] for r in picked)
    picked = [r for r in picked if r["window"] == window and r["count"] == count]
    traces = list(dict.fromkeys(r["trace"] for r in picked))
    policies = list(dict.fromkeys(r["policy"] for r in picked))
    fig = Figure(figsize=(5 * len(traces), 4), layout="constrained")
    FigureCanvasAgg(fig)
    axes = np.atleast_1d(fig.subplots(1, len(traces), sharey=True))
    for ax, trace in zip(axes, traces, strict=True):
        for i, policy in enumerate(policies):
            for kind, style in (("match", "-o"), ("control", "--x")):
                key = (trace, policy, kind)
                mine = [r for r in picked if (r["trace"], r["policy"], r["kind"]) == key]
                mine = sorted((r for r in mine if r["accesses"]), key=lambda r: r["multiple"])
                if mine:
                    xs = [r["multiple"] for r in mine]
                    ys = [r["repeats"] / r["accesses"] for r in mine]
                    ax.plot(xs, ys, style, color=f"C{i}", label=f"{policy}, {kind}")
        if not any(y for line in ax.get_lines() for y in line.get_ydata()):
            ax.text(0.5, 0.5, "no repeat misses for any policy", transform=ax.transAxes,
                    ha="center", va="center", fontsize="small")  # fmt: skip
        ax.set_xscale("log", base=2)
        ax.set_xlabel("K / peak pinned blocks")
        ax.set_title(f"{trace} (window {window}, count {count})", fontsize="small")
    axes[0].set_ylabel("repeat misses / block accesses")
    axes[0].legend(fontsize="x-small")
    return fig


PLOTS = {"e5_p2_policies": repeat_miss_share}
