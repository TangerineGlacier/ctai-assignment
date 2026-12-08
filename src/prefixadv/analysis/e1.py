"""E1 scaffold (N11): compute saving and hit ratio of one policy over one trace slice, at a
list of cache capacities. Rows follow the schema the E1 plots read:

    {"experiment": "E1", "trace": str, "policy": str, "capacity": int,
     "compute_saving": float, "hit_ratio": float}

compute_saving = 1 - policy cost / cost with every block missed (no cache at all);
hit_ratio = block_hits / (block_hits + block_misses).

`run_config` is the E1 runner behind `python -m prefixadv.experiments <config> --run`: it reads
the config's `run` mapping (slices, capacity multiples, reader arguments, policies, seed and an
optional PrefixSim series) and adds `source`, `cost_model` and `multiple` to every row.
"""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prefixadv import prefixsim, trace_io
from prefixadv.analysis.concurrency import suggest_capacity
from prefixadv.model import REUSE_MODES, CostModel, Instance, TimedRequest, Universe
from prefixadv.policies.base import available, make_policy
from prefixadv.simulator import simulate

if TYPE_CHECKING:
    from prefixadv.experiments import Config


def no_cache_cost(seq: Sequence[TimedRequest], cost: CostModel) -> int:
    """What the trace costs when every block of every request is recomputed."""
    return sum(cost.cost(d) for r in seq for d in range(1, len(r.blocks) + 1))


def run_e1(
    policy: str,
    trace: str,
    universe: Universe,
    seq: Sequence[TimedRequest],
    capacities: Iterable[int],
    cost: CostModel | None = None,
    seed: int = 0,
    reuse: str = "immediate",
) -> list[dict[str, Any]]:
    """One row per capacity, in the order given. A fresh policy is made for every run.
    `reuse` is "immediate" (version 1) or "delayed" (version 2, docs/delayed_reuse.md)."""
    cost = cost or CostModel()
    baseline = no_cache_cost(seq, cost)
    rows = []
    for capacity in capacities:
        inst = Instance(universe, capacity, cost, reuse)
        res = simulate(make_policy(policy), seq, inst, seed=seed)
        accesses = res.block_hits + res.block_misses
        rows.append(
            {
                "experiment": "E1",
                "trace": trace,
                "policy": policy,
                "capacity": int(capacity),
                "compute_saving": 1.0 - res.cost / baseline,
                "hit_ratio": res.block_hits / accesses,
                "reuse": reuse,
            }
        )
    return rows


def capacities(peak: int, multiples: Sequence[float]) -> list[int]:
    return [max(1, round(m * peak)) for m in multiples]


def prefixsim_row(trace: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """One E1 row. The policy names PrefixSim, so plots never mix it into our own series."""
    if result.get("n_unexpected_eviction", 0) != 0:
        raise ValueError(f"untrustworthy run (n_unexpected_eviction != 0): {result}")
    return {
        "experiment": "E1",
        "trace": trace,
        "policy": f"{result['algo']} (PrefixSim)",
        "capacity": int(result["cache_size"]),
        "compute_saving": float(result["compute_saving_ratio"]),
        "hit_ratio": float(result["block_hit_ratio"]),
        "source": "prefixsim",
        "cost_model": str(result["cost_model"]),
    }


def _is_lcp(path: Path) -> bool:
    name = Path(path).name
    if name.endswith(".jsonl"):
        return False
    if name.endswith((".lcp", ".lcp.zst")):
        return True
    raise ValueError(f"{path}: expected .jsonl, .lcp or .lcp.zst")


def load_slice(
    path: Path, requests: int, **reader_kwargs: Any
) -> tuple[Universe, list[TimedRequest]]:
    """The first `requests` requests of a trace in file order, with the universe they define."""
    if _is_lcp(path):
        return trace_io.read_lcp(path, limit=requests, **reader_kwargs)
    # read_trace has no limit, so read the first lines from a copy, not the whole file
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir) / "slice.jsonl"
        with Path(path).open() as f, tmp.open("w") as out:
            out.writelines(itertools.islice((ln for ln in f if ln.strip()), requests))
        return trace_io.read_trace(tmp, **reader_kwargs)


# --- the runner -----------------------------------------------------------------------------


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_run(run: Mapping[str, Any]) -> list[str]:
    """Validate the `run` mapping; returns the policies to run."""
    from prefixadv.experiments import ConfigError, _keys  # experiments imports this module

    if not run:
        raise ConfigError("E1 needs a 'run' mapping in its config")
    _keys(run, {"slices", "multiples"},
          {"read_trace", "read_lcp", "policies", "seed", "prefixsim", "reuse"}, "run")  # fmt: skip
    slices = run["slices"]
    if not isinstance(slices, list) or not slices:
        raise ConfigError("run: 'slices' must be a non-empty list")
    for i, sl in enumerate(slices, start=1):
        where = f"slice {i}"
        if not isinstance(sl, dict):
            raise ConfigError(f"{where}: must be a mapping")
        _keys(sl, {"name", "path", "requests"}, set(), where)
        if not isinstance(sl["name"], str) or not isinstance(sl["path"], str):
            raise ConfigError(f"{where}: 'name' and 'path' must be strings")
        if not _is_int(sl["requests"]) or sl["requests"] < 1:
            raise ConfigError(f"{where}: 'requests' must be a positive integer")
        _is_lcp(Path(sl["path"]))
    mults = run["multiples"]
    if (not isinstance(mults, list) or not mults
            or not all(isinstance(m, int | float) and not isinstance(m, bool) and m > 0
                       for m in mults)):  # fmt: skip
        raise ConfigError("run: 'multiples' must be a non-empty list of positive numbers")
    for key in ("read_trace", "read_lcp"):
        if not isinstance(run.get(key, {}), dict):
            raise ConfigError(f"run: {key!r} must be a mapping")
    if "limit" in run.get("read_lcp", {}):
        raise ConfigError("run: 'read_lcp' must not set 'limit'")
    known = available()
    policies = run.get("policies", known)
    if not isinstance(policies, list):
        raise ConfigError("run: 'policies' must be a list of policy names")
    for p in policies:
        if p not in known:
            raise ConfigError(f"run: unknown policy {p!r}; registered: {known}")
    if not policies:
        raise ConfigError("no policies registered: register some or list them in run.policies")
    if run.get("reuse", "immediate") not in REUSE_MODES:
        raise ConfigError(f"run: 'reuse' must be one of {REUSE_MODES}")
    if run.get("reuse", "immediate") != "immediate" and "prefixsim" in run:
        raise ConfigError("run: PrefixSim has no delayed reuse; drop 'prefixsim' or 'reuse'")
    if not _is_int(run.get("seed", 0)):
        raise ConfigError("run: 'seed' must be an integer")
    if "prefixsim" in run:
        ps = run["prefixsim"]
        if not isinstance(ps, dict):
            raise ConfigError("run.prefixsim: must be a mapping")
        _keys(ps, {"bin", "algos"}, set(), "run.prefixsim")
        algos = ps["algos"]
        if not isinstance(algos, list) or not algos or not all(isinstance(a, str) for a in algos):
            raise ConfigError("run.prefixsim: 'algos' must be a non-empty list of names")
    return policies


def run_config(config: Config) -> None:
    """Run E1 as `config.run` describes and write every row to `config.results`."""
    run = config.run
    policies = _check_run(run)
    multiples = run["multiples"]
    seed = run.get("seed", 0)
    reuse = run.get("reuse", "immediate")
    ps = run.get("prefixsim")
    if ps is not None and not prefixsim.have_binaries(Path(ps["bin"])):
        print(f"PrefixSim binaries not found in {ps['bin']}: skipping the PrefixSim series",
              file=sys.stderr)  # fmt: skip
        ps = None
    rows: list[dict[str, Any]] = []
    for sl in run["slices"]:
        label = f"{sl['name']}[:{sl['requests']}]"
        path = Path(sl["path"])
        kwargs = run.get("read_lcp" if _is_lcp(path) else "read_trace", {})
        uni, seq = load_slice(path, sl["requests"], **kwargs)
        caps = capacities(suggest_capacity(seq), multiples)
        for policy in policies:
            for row, m in zip(run_e1(policy, label, uni, seq, caps, seed=seed, reuse=reuse),
                              multiples):  # fmt: skip
                rows.append({**row, "source": "ours", "cost_model": "uniform", "multiple": m})
        if ps is not None:
            results = prefixsim.run(Path(ps["bin"]), seq, caps, ps["algos"], "uniform")
            if len(results) != len(caps) * len(ps["algos"]):
                raise RuntimeError(
                    f"{label}: PrefixSim gave {len(results)} results, "
                    f"expected {len(caps)} capacities x {len(ps['algos'])} algos"
                )
            for i, res in enumerate(results):
                m = multiples[i // len(ps["algos"])]
                # PrefixSim reuses blocks at once in completion order (docs/delayed_reuse.md)
                rows.append({**prefixsim_row(label, res), "multiple": m, "reuse": "immediate"})
    config.results.parent.mkdir(parents=True, exist_ok=True)
    config.results.write_text("".join(json.dumps(r) + "\n" for r in rows))
