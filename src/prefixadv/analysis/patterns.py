"""E4, anatomy: what the bad sequences have in common (plan M4, section 8).

Input is any E2-format results file: rows with the instance (sessions, depth, shared, capacity,
cost, reuse, durations) and the found sequence. The top `top` rows per policy by ratio are
analysed.

Two groups of features:

- `sequence_features` looks at the sequence alone: session switching and alternation, depth,
  gaps between requests to one session, block reuse distance against K, overlap.
- `behaviour_features` replays the policy next to an exact OPT schedule (the DP, traced back):
  how often the victim was not the leaf needed furthest ahead, how much of the cache holds
  blocks nobody has asked for lately, and where in the sequence the extra cost is paid.

A value on its own says nothing, so each feature is also computed on random legal sequences of
the same instance, length and durations, and the found value is reported with its percentile
among them (ties count half). Sequence features are also compared with random reorderings of
the found sequence's own requests, which separates the order from the mix of requests.

`run_config` writes three kinds of row, told apart by "row":
- "features": one per analysed sequence, with `values`, `random_mean`, `percentile`,
  `shuffled_mean` and `shuffled_percentile`;
- "amplify": one per sequence and `family` ("whole" or "cycle"), the cost curve of
  `adversary.amplify`. A "whole" row also repeats some of the random sequences the same way
  (`random_ratios`, `random_slopes`), since repetition removes cold misses from any sequence;
- "skipped": sequences that are not generated ones (request i starting at tick i).
With delayed reuse the behaviour features are left out (OPT is not traced back).
Exact values are strings ("161/71"); a `slope` of null with `unbounded` true means OPT adds
nothing over the copies measured while the policy keeps paying.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from prefixadv.adversary import amplify
from prefixadv.adversary.base import Move, alphabet, build, random_legal
from prefixadv.adversary.exhaustive import sessions_of
from prefixadv.adversary.objective import FRESH_SEED_START
from prefixadv.analysis.plots import read_results, select
from prefixadv.model import BlockId, CostModel, Instance, TimedRequest, Universe
from prefixadv.opt import dp
from prefixadv.policies.base import Policy, make_policy
from prefixadv.simulator import simulate
from prefixadv.timing import events, fits, pinned_sets, start_order

Row = Mapping[str, Any]


# --- input ----------------------------------------------------------------------------------


def load_sequences(paths: Iterable[str | Path], top: int = 50) -> list[dict[str, Any]]:
    """The `top` highest-ratio E2 rows of each policy and reuse mode from the files, duplicates
    dropped."""
    seen: set[str] = set()
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for path in paths:
        for row in read_results(path):
            if "sequence" not in row:
                continue
            names = ("policy", "sessions", "depth", "shared", "capacity", "cost", "sequence")
            reuse = row.get("reuse", "immediate")
            key = json.dumps([reuse, *(row[k] for k in names)])
            if key not in seen:
                seen.add(key)
                groups.setdefault((row["policy"], reuse), []).append({**row, "reuse": reuse})
    out = []
    for group in sorted(groups):
        out += sorted(groups[group], key=lambda r: (-r["ratio"], -r["gap"]))[:top]
    return out


def instance_of(row: Row) -> Instance:
    universe = Universe.chains(row["sessions"], row["depth"], row["shared"])
    return Instance(
        universe, row["capacity"], CostModel.parse(row["cost"]), row.get("reuse", "immediate")
    )


def sequence_of(row: Row) -> list[TimedRequest]:
    return [TimedRequest(tuple(blocks), start, end) for blocks, start, end in row["sequence"]]


# --- features of the sequence ---------------------------------------------------------------


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def dominant_period(labels: Sequence[int]) -> tuple[int, float]:
    """The lag in 2 .. len/2 at which the session string repeats itself best, and the share of
    positions that match at that lag (the shortest lag on ties)."""
    best_lag, best = 0, 0.0
    for lag in range(2, len(labels) // 2 + 1):
        match = _mean([a == b for a, b in zip(labels[lag:], labels)])
        if match > best:
            best_lag, best = lag, match
    return best_lag, best


def reuse_distances(seq: Sequence[TimedRequest]) -> list[int]:
    """For every repeat access to a block, its LRU stack distance: how many distinct blocks
    have been used at or since its previous use, itself included. A request's blocks count as
    used together, deepest least recent (LRU's tie rule)."""
    stack: list[BlockId] = []  # most recent first
    out = []
    for r in seq:
        where = {b: i + 1 for i, b in enumerate(stack)}
        out += [where[b] for b in r.blocks if b in where]
        used = set(r.blocks)
        stack = list(r.blocks) + [b for b in stack if b not in used]
    return out


def sequence_features(seq: Sequence[TimedRequest], instance: Instance) -> dict[str, float]:
    """Features of the requests alone. Note that without overlap, `reuse_beyond_k` counts
    exactly LRU's misses on repeat accesses, so for LRU (and cost_aware under uniform cost) a
    high value in a ratio-maximised sequence is expected by construction, not a finding."""
    uni, k = instance.universe, instance.capacity
    session = sessions_of(uni) or {}
    shared = min((uni.depth[b] for b in session), default=1) - 1
    depth = max(uni.depth.values()) - shared  # session blocks per chain
    labels = [session.get(r.blocks[-1], -1) for r in seq]
    pairs = list(pairwise(labels))

    # Among switches, how often the next session is the one left alone the longest.
    last: dict[int, int] = {}
    switches = stalest = 0
    gaps: list[int] = []
    for i, s in enumerate(labels):
        if s < 0:
            continue
        if s in last:
            gaps.append(i - last[s])
        previous = labels[i - 1] if i else -1
        others = {x: t for x, t in last.items() if x != previous}
        if i and s != previous and len(others) > 1 and s in others:
            switches += 1
            stalest += others[s] == min(others.values())
        last[s] = i

    deep = [max(0, len(r.blocks) - shared) / depth for r in seq]
    dist = reuse_distances(seq)
    pins = pinned_sets(seq)
    inflight, live = [], 0
    for _, kind, _ in events(seq):
        live += 1 if kind else -1
        if kind:
            inflight.append(live)
    third = max(1, len(seq) // 3)
    period, match = dominant_period(labels)
    window = len(session) // depth if session else 1  # the number of sessions
    return {
        "switch_rate": _mean([a != b for a, b in pairs]),
        "stalest_switch_rate": stalest / switches if switches else 0.0,
        "period": float(period),
        "period_match": match,
        "session_gap": _mean(gaps),
        "window_sessions": _mean(
            [len(set(labels[i : i + window])) for i in range(len(labels) - window + 1)]
        ),
        "depth_share": _mean(deep),
        "full_depth_share": _mean([d == 1.0 for d in deep]),
        "depth_trend": _mean(deep[-third:]) - _mean(deep[:third]),
        "reuse_beyond_k": _mean([d > k for d in dist]),
        "reuse_just_beyond_k": _mean([k < d <= 1.5 * k for d in dist]),
        "reuse_distance_over_k": _mean([d / k for d in dist]),
        "footprint_over_k": len({b for r in seq for b in r.blocks}) / k,
        "inflight": _mean(inflight),
        "pinned_over_k": _mean([len(p) / k for p in pins]),
    }


# --- the policy next to OPT -----------------------------------------------------------------


def opt_schedule(seq: Sequence[TimedRequest], instance: Instance) -> list[tuple[int, frozenset]]:
    """One optimal schedule: per start, in start order, (cost paid, resident set after it).

    The DP's frontiers are kept and traced back from the cheapest final state, trying states
    in a fixed order. Immediate reuse only (a delayed-reuse state is not just the cache)."""
    if instance.reuse != "immediate":
        raise ValueError("opt_schedule is for immediate reuse")
    order, pins = start_order(seq), pinned_sets(seq)
    frontiers = [dp.initial_frontier()]
    for i, pinned in zip(order, pins, strict=True):
        frontiers.append(dp.step(frontiers[-1], seq[i].blocks, pinned, instance))
    key = lambda s: (len(s), sorted(s))
    state = min(frontiers[-1], key=lambda s: (frontiers[-1][s], key(s)))
    out = []
    for n in range(len(order), 0, -1):
        total = frontiers[n][state]
        request, pinned = seq[order[n - 1]].blocks, pins[n - 1]
        need = state - set(request)
        for before in sorted((s for s, c in frontiers[n - 1].items() if need <= s), key=key):
            cost = frontiers[n - 1][before]
            if dp.step({before: cost}, request, pinned, instance).get(state) == total:
                out.append((total - cost, state))
                state = before
                break
        else:
            raise RuntimeError(f"no predecessor at start {n - 1}: the DP is inconsistent")
    return out[::-1]


class _Recorder(Policy):
    """Passes every hook to the real policy and notes the cache and each eviction."""

    def __init__(self, inner: Policy, uses: Mapping[BlockId, Sequence[int]]) -> None:
        self.inner = inner
        self.name, self.randomized = inner.name, inner.randomized
        self.uses = uses  # block -> the start indices that ask for it
        self.resident: set[BlockId] = set()
        self.before: list[frozenset] = []  # the resident set as each start finds it
        self.evictions: list[tuple[bool, int]] = []  # (not Belady's leaf, starts until reuse)

    def reset(self, instance: Instance, seed: int) -> None:
        self.inner.reset(instance, seed)

    def on_start(self, t: int, request: TimedRequest, hit_len: int) -> None:
        self.before.append(frozenset(self.resident))
        self.inner.on_start(t, request, hit_len)

    def on_admit(self, t: int, block: BlockId, depth: int) -> None:
        self.resident.add(block)
        self.inner.on_admit(t, block, depth)

    def on_end(self, t: int, request: TimedRequest) -> None:
        self.inner.on_end(t, request)

    def choose_victim(self, t: int, leaves: Collection[BlockId]) -> BlockId:
        options = tuple(leaves)  # the view is live: copy it
        victim = self.inner.choose_victim(t, leaves)
        never = 10**9

        def next_use(b: BlockId) -> int:
            return next((u for u in self.uses.get(b, ()) if u > t), never)

        mine = next_use(victim)
        self.evictions.append((any(next_use(b) > mine for b in options), mine - t))
        return victim

    def on_evict(self, block: BlockId) -> None:
        self.resident.discard(block)
        self.inner.on_evict(block)

    def clone(self) -> Policy:
        raise NotImplementedError("a recording run is not cloned")


def _idle_share(
    caches: Sequence[frozenset], seq: Sequence[TimedRequest], window: int, capacity: int
) -> float:
    """The mean share of the K slots holding blocks no start has asked for in `window` starts."""
    shares = []
    for t in range(window, len(seq)):
        recent = {b for r in seq[t - window : t] for b in r.blocks}
        shares.append(len(caches[t] - recent) / capacity)
    return _mean(shares)


def behaviour_features(
    policy_name: str,
    seq: Sequence[TimedRequest],
    instance: Instance,
    schedule: Sequence[tuple[int, frozenset]],
    seeds: int = 20,
) -> dict[str, float]:
    """The policy's evictions and cache contents, next to the OPT schedule of `seq` (a
    generated sequence, so file order is start order). Means over seeds if randomised."""
    uses: dict[BlockId, list[int]] = {}
    for t, r in enumerate(seq):
        for b in r.blocks:
            uses.setdefault(b, []).append(t)
    sessions = len({b for b, p in instance.universe.parent.items() if not
                    instance.universe.children[b]})  # fmt: skip
    window = 2 * sessions
    opt = sum(c for c, _ in schedule)
    opt_before = [frozenset()] + [s for _, s in schedule[:-1]]
    third = max(1, len(seq) // 3)  # as in sequence_features; extra[-0:] would be every request
    randomized = make_policy(policy_name).randomized
    runs = []
    for s in range(FRESH_SEED_START, FRESH_SEED_START + (seeds if randomized else 1)):
        rec = _Recorder(make_policy(policy_name), uses)
        res = simulate(rec, seq, instance, seed=s)
        extra = [p - c for p, (c, _) in zip(res.per_request_cost, schedule, strict=True)]
        total = sum(extra)
        runs.append(
            {
                "ratio": res.cost / opt,
                "non_belady_eviction_rate": _mean([wrong for wrong, _ in rec.evictions]),
                "evicted_reused_soon": _mean([d <= sessions for _, d in rec.evictions]),
                "idle_share": _idle_share(rec.before, seq, window, instance.capacity),
                "extra_first_third": sum(extra[:third]) / total if total else 0.0,
                "extra_last_third": sum(extra[-third:]) / total if total else 0.0,
            }
        )
    out = {name: _mean([r[name] for r in runs]) for name in runs[0]}
    out["opt_idle_share"] = _idle_share(opt_before, seq, window, instance.capacity)
    out["idle_share_excess"] = out["idle_share"] - out["opt_idle_share"]
    return out


# --- against chance -------------------------------------------------------------------------


def percentile(value: float, sample: Sequence[float]) -> float:
    """The share of the sample below the value, ties counting half."""
    below = sum(x < value for x in sample) + 0.5 * sum(x == value for x in sample)
    return below / len(sample)


def random_sequences(
    instance: Instance, length: int, durations: Sequence[int], count: int, seed: int
) -> list[list[TimedRequest]]:
    rng = random.Random(seed)
    moves = alphabet(instance.universe, durations)
    out = []
    while len(out) < count:
        chosen = random_legal(rng, instance.universe, moves, length, instance.capacity)
        if chosen is None:
            raise ValueError("no legal random sequence for this instance")
        out.append(list(build(instance.universe, chosen)))
    return out


def shuffles(
    instance: Instance, moves: Sequence[Move], count: int, seed: int
) -> list[list[TimedRequest]]:
    """Random reorderings of the same (block, duration) moves that still fit (at most `count`:
    a reordering that pins too much is dropped)."""
    rng = random.Random(seed)
    out = []
    for _ in range(4 * count):
        order = list(moves)
        rng.shuffle(order)
        seq = list(build(instance.universe, order))
        if fits(seq, instance.capacity):
            out.append(seq)
        if len(out) == count:
            break
    return out


def _compare(
    values: Mapping[str, float], samples: Sequence[Mapping[str, float]]
) -> tuple[dict[str, float], dict[str, float]]:
    names = [n for n in values if samples and n in samples[0]]
    return (
        {n: statistics.fmean(s[n] for s in samples) for n in names},
        {n: percentile(values[n], [s[n] for s in samples]) for n in names},
    )


# --- the experiment -------------------------------------------------------------------------


def _meta(row: Row, rank: int) -> dict[str, Any]:
    keys = ("policy", "sessions", "depth", "shared", "capacity", "cost", "durations", "reuse",
            "length", "ratio", "ratio_exact", "gap")  # fmt: skip
    return {"experiment": "E4", "id": f"{row['policy']}-{rank}", **{k: row[k] for k in keys}}


def _exact(x: Any) -> str | None:
    return None if x is None else str(x)


def curve_fields(curve: amplify.Curve) -> dict[str, Any]:
    return {
        "lengths": list(curve.lengths),
        "policy_costs": [float(p) for p in curve.policy],
        "opt_costs": list(curve.opt),
        "ratios": [float(r) for r in curve.ratios],
        "ratios_exact": [str(r) for r in curve.ratios],
        "marginals": [_exact(m) for m in curve.marginals],
        "slope": None if curve.slope is None else float(curve.slope),
        "slope_exact": _exact(curve.slope),
        "unbounded": curve.unbounded,
        "added_per_request": float(curve.rate),
        "seeds": curve.seeds,
        "added_policy_ci95": curve.slope_ci95,
    }


def run(
    inputs: Sequence[str | Path],
    results: str | Path,
    *,
    top: int = 50,
    baseline: int = 40,
    behaviour_baseline: int = 15,
    copies: int = 8,
    cycle_copies: int = 24,
    max_period: int = 16,
    amplify_baseline: int = 5,
    seeds: int = 200,
    seed: int = 0,
    log: bool = False,
) -> None:
    """E4 over the top sequences of the input files, one JSON row per line to `results`."""
    rows = load_sequences(inputs, top)
    if not rows:
        raise ValueError(f"no E2 sequences in {[str(p) for p in inputs]}")
    results = Path(results)
    results.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[tuple, tuple[list, list]] = {}  # instance key -> (sequences, OPT schedules)
    ranks: dict[str, int] = {}
    repeats: dict[tuple, list[amplify.Curve]] = {}  # (policy, instance key) -> random curves
    with results.open("w") as out:

        def emit(row: Mapping[str, Any]) -> None:
            out.write(json.dumps(row) + "\n")
            out.flush()

        for row in rows:
            began = time.perf_counter()
            rank = ranks[row["policy"]] = ranks.get(row["policy"], 0) + 1
            meta = _meta(row, rank)
            policy, instance = row["policy"], instance_of(row)
            seq = sequence_of(row)
            if any(r.start != i for i, r in enumerate(seq)):
                emit({**meta, "row": "skipped", "reason": "not a generated sequence"})
                continue
            moves = amplify.moves_of(seq)

            key = (instance, len(seq), tuple(row["durations"]))
            if key not in cache:
                randoms = random_sequences(
                    instance, len(seq), row["durations"], baseline, seed
                )
                traced = randoms[:behaviour_baseline] if instance.reuse == "immediate" else []
                cache[key] = (randoms, [opt_schedule(s, instance) for s in traced])
            randoms, schedules = cache[key]

            static = sequence_features(seq, instance)
            behaviour = {}  # tracing OPT back needs immediate reuse
            if instance.reuse == "immediate":
                behaviour = behaviour_features(policy, seq, instance, opt_schedule(seq, instance))
            values = {**static, **behaviour}
            random_mean, pct = _compare(static, [sequence_features(s, instance) for s in randoms])
            mean_b, pct_b = _compare(
                behaviour,
                [
                    behaviour_features(policy, s, instance, sch, seeds=5)
                    for s, sch in zip(randoms, schedules)
                ],
            )
            shuffled_seqs = shuffles(instance, moves, baseline, seed)
            shuffled_mean, shuffled_pct = _compare(
                static,
                [sequence_features(s, instance) for s in shuffled_seqs],
            )
            emit(
                {
                    **meta,
                    "row": "features",
                    "values": values,
                    "random_mean": {**random_mean, **mean_b},
                    "percentile": {**pct, **pct_b},
                    "shuffled_mean": shuffled_mean,
                    "shuffled_percentile": shuffled_pct,
                    "shuffled_count": len(shuffled_seqs),
                    "baseline": baseline,
                    "behaviour_baseline": len(schedules),
                }
            )

            curve = amplify.whole(policy, instance, moves, copies, seeds)
            if (policy, key) not in repeats:
                repeats[policy, key] = [
                    amplify.whole(
                        policy, instance, amplify.moves_of(s), copies, min(seeds, 50)
                    )
                    for s in randoms[:amplify_baseline]
                ]
            chance = repeats[policy, key]
            unclamped = build(instance.universe, moves * 2)
            emit(
                {
                    **meta,
                    "row": "amplify",
                    "family": "whole",
                    "start": 0,
                    "period": len(moves),
                    "seam_fits_unclamped": fits(unclamped, instance.capacity),
                    "random_ratios": [[float(x) for x in c.ratios] for c in chance],
                    "random_slopes": [
                        None if c.slope is None else float(c.slope) for c in chance
                    ],
                    **curve_fields(curve),
                }
            )
            best = amplify.best_cycle(
                policy, instance, moves,
                max_period=max_period, copies=cycle_copies, seeds=seeds,
            )  # fmt: skip
            if best is not None:
                segment = moves[best.start : best.start + best.period]
                emit(
                    {
                        **meta,
                        "row": "amplify",
                        "family": "cycle",
                        "start": best.start,
                        "period": best.period,
                        "moves": [list(m) for m in segment],  # (last block, duration)
                        "cycle": [list(c) for c in amplify.canonical(instance.universe, segment)],
                        **curve_fields(best.curve),
                    }
                )
            if log:
                print(f"{meta['id']}: {time.perf_counter() - began:.1f}s", flush=True)


def run_config(config: Any) -> None:
    """`config.run`: inputs (list of E2 results files) and any keyword of `run`."""
    settings = dict(config.run)
    inputs = settings.pop("inputs", None)
    if not inputs:
        raise ValueError("E4 needs run.inputs: a list of E2 results files")
    known = {"top", "baseline", "behaviour_baseline", "amplify_baseline", "copies",
             "cycle_copies", "max_period", "seeds", "seed"}  # fmt: skip
    if unknown := sorted(set(settings) - known):
        raise ValueError(f"unknown run keys for E4: {unknown}")
    run([inputs] if isinstance(inputs, str) else inputs, config.results, log=True, **settings)


# --- figures --------------------------------------------------------------------------------

PANELS = (
    ("reuse_just_beyond_k", "reuses at distance in (K, 1.5K]"),
    ("stalest_switch_rate", "switches to the stalest session"),
    ("non_belady_eviction_rate", "evictions Belady would not make"),
    ("idle_share_excess", "idle cache share, policy minus OPT"),
)


def _rows(rows: Iterable[Row], kind: str, where: Mapping[str, Any] | None) -> list[Row]:
    picked = select([r for r in rows if r.get("row") == kind], where)
    if not picked:
        raise ValueError(f"no {kind!r} rows match {dict(where or {})}")
    return picked


def pattern_features(rows: Iterable[Row], where: Mapping[str, Any] | None = None) -> Figure:
    """Four features per policy: the found sequences against random ones (means)."""
    picked = _rows(rows, "features", where)
    policies = sorted({r["policy"] for r in picked})
    fig = Figure(figsize=(8, 5.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2).flat
    xs = range(len(policies))
    for ax, (name, title) in zip(axes, PANELS):
        having = [r for r in picked if name in r["values"] and name in r["random_mean"]]
        for offset, field, label in ((-0.2, "values", "found"), (0.2, "random_mean", "random")):
            heights = []
            for p in policies:
                found = [r[field][name] for r in having if r["policy"] == p]
                heights.append(statistics.fmean(found) if found else 0.0)
            ax.bar([x + offset for x in xs], heights, width=0.4, label=label)
        ax.set_title(title, fontsize="medium")
        ax.set_xticks(list(xs), policies, rotation=30, ha="right", fontsize="small")
        ax.grid(True, axis="y", alpha=0.3)
    fig.axes[0].legend(fontsize="small")
    return fig


def amplification(rows: Iterable[Row], where: Mapping[str, Any] | None = None) -> Figure:
    """Ratio against the number of copies, per policy: the median over sequences of the whole
    repeat (left), and the highest over the repeated segments (right, log scale). Dashed lines
    are the median of the random sequences of that policy's own instances, in its colour (the
    instances differ between policies, so one pooled control would compare unlike things)."""
    picked = _rows(rows, "amplify", where)
    fig = Figure(figsize=(8.5, 3.5), layout="constrained")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    for ax, family, agg, title in (
        (left, "whole", statistics.median, "whole sequence repeated (median)"),
        (right, "cycle", max, "best segment repeated (max)"),
    ):
        chance_drawn = False
        for policy in sorted({r["policy"] for r in picked}):
            mine = [r for r in picked if r["policy"] == policy and r["family"] == family]
            if not mine:
                continue
            points = [agg(column) for column in zip(*(r["ratios"] for r in mine))]
            (line,) = ax.plot(range(1, len(points) + 1), points, label=policy)
            chance = [c for r in mine for c in r.get("random_ratios", [])]
            if chance:
                points = [statistics.median(column) for column in zip(*chance)]
                ax.plot(range(1, len(points) + 1), points, "--", color=line.get_color(),
                        label=f"_{policy} random")  # fmt: skip
                chance_drawn = True
        if chance_drawn:
            ax.plot([], [], "k--", label="random sequences (policy's colour)")
        ax.set(title=title, xlabel="copies", ylabel="policy cost / OPT cost")
        ax.grid(True, alpha=0.3)
    right.set_yscale("log")
    left.legend(fontsize="small")
    return fig


PLOTS = {"e4_features": pattern_features, "e4_amplification": amplification}
