"""The two attacker models of experiment E5 (plan M4): what one extra user can do to the others.

Eviction pressure: the attacker injects `n` requests, each a fresh chain of `size` blocks that
is never reused, one tick long, evenly spaced over the span of the victims' start times.

Pin pressure: the attacker holds `blocks` fresh blocks pinned for the whole slice, in as few
requests as the longest request of the trace allows. They start one tick before the first victim
and end one tick after the last end. A pinned block is never a leaf, so for a deterministic
policy the victims behave as if the capacity were K - blocks (rules 4, 8 and 9).

In both, the victims are the original requests, and their cost is the sum of `per_request_cost`
over them, compared with the same slice, capacity, policy and seed without the attacker. Every
number is damage relative to the cache size chosen. The `ceiling` is the increase at which every
victim block misses, so a threshold above it cannot be reached by any attacker.

The attacker's blocks are new ids above every id of the trace, in a universe rebuilt to hold
them, and its requests are appended after the originals, so at equal ticks the victims go first
(rule 3).

`run_config` reads the config's `run` mapping and writes two kinds of row, all with
`part: "attacker"`: `kind: "point"` (one simulation) and `kind: "threshold"` (the least effort
on the grid that raised the victims' cost by 10%, 25% or 50%, or why none did). `PLOTS` draws
the figures from the point rows alone. A slice may set `read`, reader arguments that override the
run's `read_trace` or `read_lcp`, so one trace can appear under two duration models (plan §12);
every row records the arguments used.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from prefixadv.analysis.concurrency import pinned_counts, suggest_capacity
from prefixadv.analysis.e1 import _is_int, _is_lcp, capacities, load_slice, no_cache_cost
from prefixadv.analysis.plots import select
from prefixadv.model import CostModel, Instance, Request, TimedRequest, Universe
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import SimResult, simulate
from prefixadv.timing import start_order

if TYPE_CHECKING:
    from prefixadv.experiments import Config

THRESHOLDS = (0.10, 0.25, 0.50)
BLOCKS_OVER_K = (0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)
PIN_FRACTIONS = (0.05, 0.1, 0.25, 0.375, 0.5, 0.625, 0.75, 0.9)
REQUEST_SIZES = ("median", "max")


# --- building the attacked trace ------------------------------------------------------------


def fresh_chains(universe: Universe, lengths: Sequence[int]) -> tuple[Universe, list[Request]]:
    """A new universe with one more root chain per length, and those chains. Their ids are above
    every id already used, so they share nothing with the trace or with each other."""
    if any(n < 1 for n in lengths):
        raise ValueError("every attacker chain needs at least one block")
    parent, depth = dict(universe.parent), dict(universe.depth)
    next_id = max(parent, default=0) + 1
    chains: list[Request] = []
    for n in lengths:
        chain = tuple(range(next_id, next_id + n))
        next_id += n
        for d, b in enumerate(chain, start=1):
            parent[b] = chain[d - 2] if d > 1 else None
            depth[b] = d
        chains.append(chain)
    return Universe(parent, depth), chains


def _attacker_user(seq: Sequence[TimedRequest]) -> int:
    return max(r.user for r in seq) + 1


def eviction_attack(
    universe: Universe, seq: Sequence[TimedRequest], requests: int, size: int
) -> tuple[Universe, list[TimedRequest]]:
    """The trace followed by the attacker's `requests` one-tick requests of `size` fresh blocks.
    Request i starts at the middle of the i-th of `requests` equal parts of the start span."""
    if requests < 1:
        raise ValueError(f"need at least one attacker request, got {requests}")
    uni, chains = fresh_chains(universe, [size] * requests)
    first = min(r.start for r in seq)
    span = max(r.start for r in seq) - first
    user = _attacker_user(seq)
    extra = []
    for i, chain in enumerate(chains):
        start = first + (2 * i + 1) * span // (2 * requests)
        extra.append(TimedRequest(chain, start, start + 1, 0, user))
    return uni, [*seq, *extra]


def pin_attack(
    universe: Universe, seq: Sequence[TimedRequest], blocks: int, max_request: int
) -> tuple[Universe, list[TimedRequest]]:
    """The trace followed by requests that keep `blocks` fresh blocks pinned throughout, each at
    most `max_request` blocks long."""
    if blocks < 1 or max_request < 1:
        raise ValueError("need blocks >= 1 and max_request >= 1")
    full, rest = divmod(blocks, max_request)
    uni, chains = fresh_chains(universe, [max_request] * full + ([rest] if rest else []))
    start = min(r.start for r in seq) - 1
    end = max(r.end for r in seq) + 1
    user = _attacker_user(seq)
    return uni, [*seq, *(TimedRequest(c, start, end, 0, user) for c in chains)]


# --- measuring ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Victim:
    """The slice without the attacker, at one capacity and under one policy."""

    universe: Universe
    seq: Sequence[TimedRequest]
    capacity: int
    policy: str
    cost_model: CostModel
    seed: int
    cost: int  # what the victims pay with no attacker
    overflow_blocks: int
    ceiling: Fraction  # the increase when every victim block misses


def _run(
    universe: Universe,
    seq: Sequence[TimedRequest],
    capacity: int,
    policy: str,
    cost_model: CostModel,
    seed: int,
) -> SimResult:
    return simulate(make_policy(policy), seq, Instance(universe, capacity, cost_model), seed=seed)


def baseline(
    universe: Universe,
    seq: Sequence[TimedRequest],
    capacity: int,
    policy: str,
    cost_model: CostModel | None = None,
    seed: int = 0,
) -> Victim:
    cost_model = cost_model or CostModel()
    res = _run(universe, seq, capacity, policy, cost_model, seed)
    ceiling = Fraction(no_cache_cost(seq, cost_model) - res.cost, res.cost)
    return Victim(universe, seq, capacity, policy, cost_model, seed, res.cost,
                  res.overflow_blocks, ceiling)  # fmt: skip


def _measure(victim: Victim, uni: Universe, attacked: Sequence[TimedRequest]) -> dict[str, Any]:
    res = _run(uni, attacked, victim.capacity, victim.policy, victim.cost_model, victim.seed)
    n = len(victim.seq)
    cost = sum(res.per_request_cost[:n])
    attacker_blocks = sum(len(r.blocks) for r in attacked[n:])
    # starts at which the pinned union is above K, so rule 9 is in play: for a victim, extra
    # damage; for the attacker, blocks of its own that were never cached
    over_victim = over_attacker = 0
    for i, pinned in zip(start_order(attacked), pinned_counts(attacked)):
        if pinned > victim.capacity:
            if i < n:
                over_victim += 1
            else:
                over_attacker += 1
    return {
        "attacker_requests": len(attacked) - n,
        "attacker_blocks": attacker_blocks,
        "attacker_blocks_over_k": attacker_blocks / victim.capacity,
        "victim_cost": cost,
        "baseline_cost": victim.cost,
        "increase": float(Fraction(cost - victim.cost, victim.cost)),
        "ceiling": float(victim.ceiling),
        "overflow_blocks": res.overflow_blocks,  # all requests, the attacker's included
        "baseline_overflow_blocks": victim.overflow_blocks,
        "victim_starts_over_capacity": over_victim,
        "attacker_starts_over_capacity": over_attacker,
    }


def eviction_point(victim: Victim, requests: int, size: int) -> dict[str, Any]:
    uni, attacked = eviction_attack(victim.universe, victim.seq, requests, size)
    return {**_measure(victim, uni, attacked), "request_blocks": size}


def pin_point(victim: Victim, blocks: int, max_request: int) -> dict[str, Any]:
    uni, attacked = pin_attack(victim.universe, victim.seq, blocks, max_request)
    row = _measure(victim, uni, attacked)
    # the attacker is admitted first, into an empty cache, so only what exceeds K is its own
    own = max(0, blocks - victim.capacity)
    return {
        **row,
        "request_blocks": max_request,
        "victim_overflow_blocks": row["overflow_blocks"] - own,
        "hold_ticks": attacked[-1].end - attacked[-1].start,
    }


def threshold_row(
    points: Sequence[Mapping[str, Any]], threshold: float, ceiling: Fraction
) -> dict[str, Any]:
    """The first point, in order of effort, whose increase reaches the threshold. Nothing is
    interpolated or extrapolated: `below_*` is the last point before it, so the true minimum lies
    between the two if the curve is monotone, and `falls_back` says a later point dropped below
    the threshold again. `status` is "reached", "above_ceiling" or "not_reached"."""
    ordered = sorted(points, key=lambda p: p["attacker_blocks"])
    target = Fraction(str(threshold))

    def reaches(p: Mapping[str, Any]) -> bool:
        return Fraction(p["victim_cost"] - p["baseline_cost"], p["baseline_cost"]) >= target

    first = next((i for i, p in enumerate(ordered) if reaches(p)), None)
    out: dict[str, Any] = {
        "threshold": threshold,
        "ceiling": float(ceiling),
        "max_increase_seen": max(p["increase"] for p in ordered),
        "max_requests_tried": max(p["attacker_requests"] for p in ordered),
        "max_blocks_over_k_tried": ordered[-1]["attacker_blocks_over_k"],
    }
    if first is None:
        return {**out, "status": "above_ceiling" if target > ceiling else "not_reached"}
    hit = ordered[first]
    below = ordered[first - 1] if first else None
    keys = ("attacker_requests", "attacker_blocks", "attacker_blocks_over_k")
    return {
        **out,
        "status": "reached",
        **{k: hit[k] for k in keys},
        **{f"below_{k}": below[k] if below else 0 for k in keys},
        "falls_back": not all(reaches(p) for p in ordered[first:]),
        "victim_starts_over_capacity": hit["victim_starts_over_capacity"],
        "attacker_starts_over_capacity": hit["attacker_starts_over_capacity"],
    }


def request_counts(blocks_over_k: Iterable[float], capacity: int, size: int) -> list[int]:
    """The attacker request counts that put about each multiple of K in blocks, without repeats."""
    return sorted({max(1, round(g * capacity / size)) for g in blocks_over_k})


def resolve_size(spec: str | int, seq: Sequence[TimedRequest]) -> int:
    """An attacker request length: a number of blocks, or the trace's "median" or "max"."""
    lengths = sorted(len(r.blocks) for r in seq)
    if spec == "median":
        return lengths[len(lengths) // 2]
    if spec == "max":
        return lengths[-1]
    if _is_int(spec) and spec > 0:
        return int(spec)
    raise ValueError(f"request size must be 'median', 'max' or a positive integer, got {spec!r}")


# --- the runner -----------------------------------------------------------------------------


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _check_run(run: Mapping[str, Any]) -> None:
    from prefixadv.experiments import ConfigError, _keys  # experiments imports this module

    if not run:
        raise ConfigError("the attacker experiment needs a 'run' mapping in its config")
    optional = {"read_trace", "read_lcp", "cost_model", "seed", "thresholds"}
    optional |= {"request_sizes", "blocks_over_k", "pin_fractions"}
    _keys(dict(run), {"slices", "multiples", "policies"}, optional, "run")
    if not isinstance(run["slices"], list) or not run["slices"]:
        raise ConfigError("run: 'slices' must be a non-empty list")
    for i, sl in enumerate(run["slices"], start=1):
        if not isinstance(sl, dict):
            raise ConfigError(f"slice {i}: must be a mapping")
        _keys(sl, {"name", "path", "requests"}, {"read"}, f"slice {i}")
        if not isinstance(sl.get("read", {}), dict):
            raise ConfigError(f"slice {i}: 'read' must be a mapping")
        if not _is_int(sl["requests"]) or sl["requests"] < 1:
            raise ConfigError(f"slice {i}: 'requests' must be a positive integer")
        _is_lcp(Path(sl["path"]))
        if "limit" in _reader_args(run, sl):
            raise ConfigError(f"slice {i}: the reader arguments must not set 'limit'")
    labels = [_label(sl) for sl in run["slices"]]
    if len(set(labels)) != len(labels):  # rows and figure panels are told apart by label
        raise ConfigError(f"run: two slices share a label, rename one: {labels}")
    for key in ("multiples", "thresholds", "blocks_over_k", "pin_fractions"):
        values = run.get(key, [1])
        if (not isinstance(values, list) or not values
                or not all(_is_number(v) and v > 0 for v in values)):  # fmt: skip
            raise ConfigError(f"run: {key!r} must be a non-empty list of positive numbers")
    if any(f > 1 for f in run.get("pin_fractions", [])):
        raise ConfigError("run: 'pin_fractions' are fractions of K, at most 1")
    sizes = run.get("request_sizes", list(REQUEST_SIZES))
    if (
        not isinstance(sizes, list)
        or not sizes
        or not all(s in REQUEST_SIZES or (_is_int(s) and s > 0) for s in sizes)
    ):
        raise ConfigError("run: 'request_sizes' may hold 'median', 'max' or positive integers")
    policies = run["policies"]
    known = available()
    if not isinstance(policies, list) or not policies:
        raise ConfigError("run: 'policies' must be a non-empty list of policy names")
    for p in policies:
        if p not in known:
            raise ConfigError(f"run: unknown policy {p!r}; registered: {known}")
        if make_policy(p).randomized:
            raise ConfigError(f"run: {p!r} is randomized; this runner uses one seed per point")
    if not _is_int(run.get("seed", 0)):
        raise ConfigError("run: 'seed' must be an integer")


def _label(sl: Mapping[str, Any]) -> str:
    return f"{sl['name']}[:{sl['requests']}]"


def _reader_args(run: Mapping[str, Any], sl: Mapping[str, Any]) -> dict[str, Any]:
    key = "read_lcp" if _is_lcp(Path(sl["path"])) else "read_trace"
    return {**run.get(key, {}), **sl.get("read", {})}


def _series(
    victim: Victim,
    seq: Sequence[TimedRequest],
    sizes: Sequence[str | int],
    grid: Sequence[float],
    fractions: Sequence[float],
) -> Iterator[tuple[str, str, Iterator[dict[str, Any]]]]:
    """(attack, request size, its points measured lazily) for every curve of one victim."""
    for spec in sizes:
        size = resolve_size(spec, seq)
        counts = request_counts(grid, victim.capacity, size)
        yield "eviction", str(spec), (eviction_point(victim, n, size) for n in counts)
    longest = resolve_size("max", seq)
    pins = sorted({max(1, round(f * victim.capacity)) for f in fractions})
    yield "pin", "max", (pin_point(victim, b, longest) for b in pins)


def run_config(config: Config) -> None:
    """Run both attacker models as `config.run` describes; rows go to `config.results` as they
    are measured."""
    run = config.run
    _check_run(run)
    cost_spec = run.get("cost_model", "uniform")
    cost_model = CostModel.parse(cost_spec)
    seed = run.get("seed", 0)
    thresholds = run.get("thresholds", list(THRESHOLDS))
    grid = run.get("blocks_over_k", list(BLOCKS_OVER_K))
    fractions = run.get("pin_fractions", list(PIN_FRACTIONS))
    sizes = run.get("request_sizes", list(REQUEST_SIZES))

    config.results.parent.mkdir(parents=True, exist_ok=True)
    with config.results.open("w") as out:

        def emit(row: Mapping[str, Any]) -> None:
            out.write(json.dumps(row) + "\n")
            out.flush()

        for sl in run["slices"]:
            kwargs = _reader_args(run, sl)
            uni, seq = load_slice(Path(sl["path"]), sl["requests"], **kwargs)
            peak = suggest_capacity(seq)
            users = len({r.user for r in seq} - {0})  # 0: the trace has no user ids
            for multiple, capacity in zip(run["multiples"], capacities(peak, run["multiples"])):
                for policy in run["policies"]:
                    began = time.perf_counter()
                    victim = baseline(uni, seq, capacity, policy, cost_model, seed)
                    head = {
                        "experiment": config.experiment,
                        "part": "attacker",
                        "trace": _label(sl),
                        "read": kwargs,
                        "policy": policy,
                        "capacity": capacity,
                        "multiple": multiple,
                        "peak_pinned": peak,
                        "cost_model": cost_spec,
                        "seed": seed,
                        "victim_requests": len(seq),
                        "victim_users": users,
                        "victim_blocks": sum(len(r.blocks) for r in seq),  # block accesses
                        "span_ticks": max(r.start for r in seq) - min(r.start for r in seq),
                    }
                    for attack, spec, points in _series(victim, seq, sizes, grid, fractions):
                        tag = {**head, "attack": attack, "request_size": spec}
                        measured = []
                        for point in points:
                            measured.append(point)
                            emit({**tag, "kind": "point", **point})
                        size = measured[0]["request_blocks"]
                        for threshold in thresholds:
                            row = threshold_row(measured, threshold, victim.ceiling)
                            emit({**tag, "kind": "threshold", "request_blocks": size, **row})
                    print(
                        f"{head['trace']} {policy} K={capacity}: "
                        f"{time.perf_counter() - began:.0f} s",
                        flush=True,
                    )


# --- figures --------------------------------------------------------------------------------

Row = Mapping[str, Any]


def _points(rows: Iterable[Row], attack: str, where: Mapping[str, Any] | None) -> list[Row]:
    picked = select(rows, {"part": "attacker", "kind": "point", "attack": attack})
    picked = select(picked, where)
    if not picked:
        raise ValueError(f"no {attack} attacker rows match {dict(where or {})}")
    return picked


def _panels(points: Sequence[Row]) -> list[tuple[str, float]]:
    return sorted({(r["trace"], r["multiple"]) for r in points})


def _decorate(ax: Any, rows: Sequence[Row]) -> None:
    """Percent increase on a symlog axis (linear up to 10%), with the three thresholds."""
    increases = [100 * r["increase"] for r in rows]
    bottom, top = min(0.0, *increases), max(60.0, 1.3 * max(increases))
    ax.set_yscale("symlog", linthresh=10)
    for threshold in THRESHOLDS:
        ax.axhline(100 * threshold, color="0.7", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_ylim(bottom, top)
    ticks = [t for t in (-10, 0, 10, 25, 50, 100, 300, 1000, 3000) if bottom <= t <= top]
    ax.set_yticks(ticks, labels=[str(t) for t in ticks])
    ax.set_ylabel("victim cost increase (%)")
    ax.grid(True, axis="x", alpha=0.3)


def _line(ax: Any, rows: Sequence[Row], x: str, **style: Any) -> None:
    ordered = sorted(rows, key=lambda r: r[x])
    xs = [r[x] for r in ordered]
    ys = [100 * r["increase"] for r in ordered]
    ax.plot(xs, ys, **style)
    over = [(a, b) for a, b, r in zip(xs, ys, ordered) if r["victim_starts_over_capacity"]]
    if over:  # white centres: pinned blocks exceeded K at some victim start
        ax.plot(*zip(*over), linestyle="none", marker="o", markersize=3, color="white", zorder=3)


def _legend(fig: Figure, axes: Any, **kwargs: Any) -> None:
    """One legend for the figure: not every panel has every series."""
    found: dict[str, Any] = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            found.setdefault(label, handle)
    labels = sorted(found)
    fig.legend([found[x] for x in labels], labels, loc="outside upper center", **kwargs)


def _colors(points: Sequence[Row]) -> dict[str, str]:
    return {p: f"C{i}" for i, p in enumerate(sorted({r["policy"] for r in points}))}


def victim_cost_vs_requests(rows: Iterable[Row], where: Mapping[str, Any] | None = None) -> Figure:
    """Eviction pressure: one row of panels per slice and capacity, with the effort as a request
    count on the left and as attacker blocks over K on the right."""
    points = _points(rows, "eviction", where)
    panels = _panels(points)
    colors = _colors(points)
    sizes = sorted({r["request_size"] for r in points})
    styles = {s: ls for s, ls in zip(sizes, ("-", ":", "-.", "--"))}
    fig = Figure(figsize=(10, 2.8 * len(panels) + 0.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(panels), 2, squeeze=False, sharey="row")
    for (trace, multiple), pair in zip(panels, axes):
        here = [r for r in points if (r["trace"], r["multiple"]) == (trace, multiple)]
        for ax, x, label in zip(
            pair,
            ("attacker_requests", "attacker_blocks_over_k"),
            ("attacker requests", "attacker blocks / K"),
        ):
            for policy, color in colors.items():
                for size in sizes:
                    line = [r for r in here if r["policy"] == policy and r["request_size"] == size]
                    if line:
                        _line(ax, line, x, color=color, linestyle=styles[size], marker="o",
                              markersize=4, label=f"{policy}, {size}-length requests")  # fmt: skip
            ax.set_xscale("log")
            ax.set_xlabel(label)
            _decorate(ax, here)
        pair[0].set_title(f"{trace}, K = {multiple}x peak pinned ({here[0]['capacity']})")
    _legend(fig, axes, ncols=2)
    return fig


def victim_cost_vs_pinned(rows: Iterable[Row], where: Mapping[str, Any] | None = None) -> Figure:
    """Pin pressure: victim cost increase against the blocks held pinned, as a fraction of K."""
    points = _points(rows, "pin", where)
    panels = _panels(points)
    colors = _colors(points)
    traces = sorted({t for t, _ in panels})
    multiples = sorted({m for _, m in panels})
    fig = Figure(
        figsize=(max(6.0, 5.0 * len(multiples)), 3.6 * len(traces) + 0.6), layout="constrained"
    )
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(traces), len(multiples), squeeze=False)
    for i, trace in enumerate(traces):
        for j, multiple in enumerate(multiples):
            ax = axes[i][j]
            here = [r for r in points if (r["trace"], r["multiple"]) == (trace, multiple)]
            if not here:
                ax.set_axis_off()
                continue
            for policy, color in colors.items():
                line = [r for r in here if r["policy"] == policy]
                if line:
                    _line(ax, line, "attacker_blocks_over_k", color=color, marker="o",
                          markersize=4, label=policy)  # fmt: skip
            capacity = here[0]["capacity"]
            top = ax.secondary_xaxis(
                "top", functions=(lambda x, k=capacity: x * k, lambda b, k=capacity: b / k)
            )
            top.set_xlabel("blocks pinned")
            ax.set_xlabel("blocks pinned by the attacker / K")
            ax.set_title(f"{trace}, K = {multiple}x peak pinned ({here[0]['capacity']})")
            _decorate(ax, here)
    _legend(fig, axes, ncols=4, title="white centre: pinned blocks exceed K at some victim start")
    return fig


PLOTS: dict[str, Callable[..., Figure]] = {
    "victim_cost_vs_requests": victim_cost_vs_requests,
    "victim_cost_vs_pinned": victim_cost_vs_pinned,
}
