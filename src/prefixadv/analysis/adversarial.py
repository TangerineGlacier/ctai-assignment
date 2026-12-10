"""Runners for the adversarial experiments E2, E3 and E7 (plan §6, §8).

E2 and E3 share one runner. Its `run:` mapping describes a grid, every combination of which
is one cell: one search for one policy on one instance. A cell writes one results row.

    run:
      universes: [[3, 4, 0], [2, 2, 0]]   # [sessions, depth, shared], plan §6.1 chains
      capacities: [min, mid, max]         # keywords, ints, or "all" (D+s .. |U|-1)
      lengths: [10, 20]
      costs: [uniform, "linear:1,1"]
      durations: [[1], [1, 2, 4]]         # {1} is one-at-a-time; more values allow overlap
      reuses: [immediate, delayed]        # version 1 and version 2 (plan §2.5); default immediate
      holes: [false, true]                # stretch B (plan §2.7): any unpinned block may go;
                                          # default false (prefix-closed)
      policies: [lru, fifo]
      methods: [local_search]             # random_search, cruel, local_search, beam, mcts,
                                          # exhaustive
      budgets: [3600]                     # objective evaluations per search
      seeds: [0]                          # search seeds; each is a separate cell
      restarts: 3                         # local search restarts
      search_seeds: 10                    # policy seeds per evaluation (randomised policies)
      final_seeds: 1000                   # fresh seeds to re-score the best sequence
      exhaustive_limit: 1000000           # most sequences exhaustive may score per cell
      workers: 0                          # processes; 0 means every core

When instances need different settings (E3: exhaustive search only on the smallest), `grids:`
lists several grids. Each is merged over the other keys of `run:` and the cells of all of them
are run; a cell listed twice runs once. Search settings (restarts, search_seeds, final_seeds,
exhaustive_limit, workers, resume) apply to the whole run and cannot be set per grid.

    run:
      policies: [lru, lfu]
      budgets: [100, 1000]
      grids:
        - {universes: [[3, 2, 0]], capacities: [3], lengths: [6], methods: [exhaustive]}
        - {universes: [[3, 4, 0]], capacities: [6], lengths: [20], methods: [local_search]}

E2 is the grid with local search; E3 runs every method at budgets from 1e2 to 1e5 on a few
instances. E7 compares each E2 cell with durations {1} against {1, 2, 4}, so it reuses E2's
rows instead of searching again: its `run:` names E2's results file.

Rows follow analysis/plots.py: `ratio` is the best ratio found, `evaluations` is the budget
the search was given, `overlap` is whether any duration exceeds 1. For a randomised policy
`ratio` is re-scored on `final_seeds` fresh seeds (plan §6.2) and `search_ratio` is what the
search saw. Every row also carries the instance, the sequence with its timing, both costs and
the git commit (plan §3.3), so E4 can take the worst sequences from it.

cruel reads the cache, so it is skipped for randomised policies (the oblivious rule). cruel
and exhaustive do not depend on the budget or the search seed, so each runs once per instance
and policy, at the first seed; E3 draws them as flat lines. cruel's row carries the largest
budget; exhaustive's carries `exhaustive_limit`, and it refuses an instance with more legal
sequences than that.

Delayed reuse is run only on duration sets that allow overlap. With every duration 1, request
i ends at tick i + 1, before request i + 1 starts, so every block is ready by the next start
and version 2 is version 1: the same search would return the same row. Holes are run with
immediate reuse only: delayed reuse is defined for prefix-closed caches (rule 14).
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prefixadv.adversary.beam import Beam
from prefixadv.adversary.cruel import Cruel
from prefixadv.adversary.exhaustive import Exhaustive
from prefixadv.adversary.local_search import LocalSearch
from prefixadv.adversary.mcts import MCTS
from prefixadv.adversary.objective import FINAL_SEEDS, Objective
from prefixadv.adversary.random_search import RandomSearch
from prefixadv.model import REUSE_MODES, CostModel, Instance, Universe
from prefixadv.policies.base import available, make_policy

if TYPE_CHECKING:
    from prefixadv.experiments import Config

METHODS = ("random_search", "cruel", "local_search", "beam", "mcts", "exhaustive")
BUDGET_FREE = ("cruel", "exhaustive")  # neither the budget nor the search seed changes them
RUN_SETTINGS = ("restarts", "search_seeds", "final_seeds", "exhaustive_limit", "workers",
                "resume")  # fmt: skip
CAPACITY_KEYWORDS = ("min", "mid", "max", "all")


@dataclass(frozen=True)
class Cell:
    sessions: int
    depth: int
    shared: int
    capacity: int
    length: int
    cost: str
    durations: tuple[int, ...]
    policy: str
    method: str
    budget: int
    seed: int
    reuse: str = "immediate"
    holes: bool = False


def capacities(universe: Universe, depth: int, shared: int, spec: list[Any]) -> list[int]:
    """Cache sizes for one universe: plan §6.1 runs K from D + s (one request fits) to one less
    than the universe (something must be evicted). Keywords pick the min, middle or max of
    that range, or all of it; ints are taken as given if they are in range."""
    lo, hi = depth + shared, len(universe) - 1
    if lo > hi:
        raise ValueError(f"universe of {len(universe)} blocks has no K in [{lo}, {hi}]")
    out: set[int] = set()
    for item in spec:
        if item == "all":
            out.update(range(lo, hi + 1))
        elif item == "min":
            out.add(lo)
        elif item == "mid":
            out.add((lo + hi) // 2)
        elif item == "max":
            out.add(hi)
        elif isinstance(item, int) and not isinstance(item, bool):
            if not lo <= item <= hi:
                raise ValueError(f"capacity {item} is outside [{lo}, {hi}] for this universe")
            out.add(item)
        else:
            raise ValueError(f"capacity {item!r}: expected an int or one of {CAPACITY_KEYWORDS}")
    return sorted(out)


def cells(run: dict[str, Any]) -> list[Cell]:
    """Every cell of the grid (or of each of `grids`), in a fixed order. Combinations that are
    invalid by rule (cruel on a randomised policy) or identical to another cell (delayed reuse
    without overlap; budget-free methods at other budgets and seeds) are left out."""
    if "grids" not in run:
        return _grid_cells(run)
    grids = run["grids"]
    if not isinstance(grids, list) or not grids or not all(isinstance(g, dict) for g in grids):
        raise ValueError("run: 'grids' must be a non-empty list of mappings")
    base = {k: v for k, v in run.items() if k != "grids"}
    out: dict[tuple, Cell] = {}
    for g in grids:
        clash = sorted(set(g) & set(RUN_SETTINGS))
        if clash:
            raise ValueError(f"run: {', '.join(clash)} apply to the whole run, not one grid")
        for c in _grid_cells({**base, **g}):
            out.setdefault(_cell_key(c), c)
    return list(out.values())


def _grid_cells(run: dict[str, Any]) -> list[Cell]:
    def need(key: str) -> list[Any]:
        value = run.get(key)
        if not isinstance(value, list) or not value:
            raise ValueError(f"run: {key!r} must be a non-empty list")
        return value

    policies, methods = need("policies"), need("methods")
    for p in policies:
        if p not in available():
            raise ValueError(f"run: unknown policy {p!r}; known: {', '.join(available())}")
    for m in methods:
        if m not in METHODS:
            raise ValueError(f"run: unknown method {m!r}; expected one of {METHODS}")
    for c in need("costs"):
        CostModel.parse(c)
    reuses = run.get("reuses", ["immediate"])
    if not isinstance(reuses, list) or not reuses or not set(reuses) <= set(REUSE_MODES):
        raise ValueError(f"run: 'reuses' must be a non-empty list of {REUSE_MODES}, got {reuses!r}")
    holes = run.get("holes", [False])
    if not isinstance(holes, list) or not holes or not all(isinstance(h, bool) for h in holes):
        raise ValueError(f"run: 'holes' must be a non-empty list of true/false, got {holes!r}")
    randomised = {p for p in policies if make_policy(p).randomized}
    budgets, seeds = need("budgets"), run.get("seeds", [0])
    free_budget = {"cruel": max(budgets), "exhaustive": run.get("exhaustive_limit", 10**6)}

    out = []
    for sessions, depth, shared in need("universes"):
        uni = Universe.chains(sessions, depth, shared)
        for k, n, cost, durs, reuse, hole, policy, method, budget, seed in itertools.product(
            capacities(uni, depth, shared, need("capacities")), need("lengths"), need("costs"),
            need("durations"), reuses, holes, policies, methods, budgets, seeds,
        ):
            if reuse == "delayed" and hole:
                continue  # rule 14: delayed reuse is for prefix-closed caches only
            if method == "cruel" and policy in randomised:
                continue
            if reuse == "delayed" and max(durs) == 1:
                continue
            if method in BUDGET_FREE:
                if budget != budgets[0] or seed != seeds[0]:
                    continue  # the same search: run it once
                budget = free_budget[method]
            out.append(Cell(sessions, depth, shared, k, n, cost, tuple(sorted(set(durs))),
                            policy, method, budget, seed, reuse, hole))  # fmt: skip
    return out


def settings(run: dict[str, Any]) -> dict[str, int]:
    """The `run:` options that change a cell's result without being part of the cell. A row
    records them, and a resumed run keeps only rows made with the same values."""
    return {
        "restarts": run.get("restarts", 3),
        "search_seeds": run.get("search_seeds", 10),
        "final_seeds": run.get("final_seeds", FINAL_SEEDS),
    }


def _method(cell: Cell, run: dict[str, Any]) -> Any:
    search_seeds = run.get("search_seeds", 10)
    if cell.method == "random_search":
        return RandomSearch(keep=1, seeds=search_seeds)
    if cell.method == "cruel":
        return Cruel()
    if cell.method == "beam":
        return Beam(keep=1, seeds=search_seeds)
    if cell.method == "mcts":
        return MCTS(keep=1, seeds=search_seeds)
    if cell.method == "exhaustive":
        return Exhaustive(keep=1, seeds=search_seeds)
    return LocalSearch(restarts=run.get("restarts", 3), seeds=search_seeds)


def run_cell(cell: Cell, run: dict[str, Any], experiment: str, commit: str) -> dict | None:
    """Search one cell and return its row, or None if no legal sequence was found."""
    inst = Instance(
        Universe.chains(cell.sessions, cell.depth, cell.shared),
        cell.capacity,
        CostModel.parse(cell.cost),
        reuse=cell.reuse,
        holes=cell.holes,
    )
    t0 = time.perf_counter()
    finds = _method(cell, run).search(
        cell.policy, inst, cell.length, cell.durations, cell.budget, cell.seed
    )
    if not finds:
        return None
    best = finds[0]
    result = best.result
    if result.seeds > 1 or make_policy(cell.policy).randomized:
        result = Objective(cell.policy, inst).reevaluate(
            best.seq, run.get("final_seeds", FINAL_SEEDS)
        )
    return {
        "experiment": experiment,
        "policy": cell.policy,
        "method": cell.method,
        "length": cell.length,
        "capacity": cell.capacity,
        "evaluations": cell.budget,
        "overlap": max(cell.durations) > 1,
        "ratio": float(result.ratio),
        "ratio_exact": str(result.ratio),
        "gap": result.gap,
        "seed": cell.seed,
        "search_ratio": float(best.result.ratio),
        "found_at": best.evaluations,
        "policy_cost": result.policy_cost,
        "opt_cost": result.opt_cost,
        "policy_seeds": result.seeds,
        "ci95": result.ci95,
        "sessions": cell.sessions,
        "depth": cell.depth,
        "shared": cell.shared,
        "universe_size": len(inst.universe),
        "capacity_share": round(cell.capacity / len(inst.universe), 1),
        "cost": cell.cost,
        "durations": list(cell.durations),
        "reuse": inst.reuse,
        "holes": inst.holes,
        "sequence": [[list(r.blocks), r.start, r.end] for r in best.seq],
        "settings": settings(run),
        "seconds": round(time.perf_counter() - t0, 3),
        "commit": commit,
    }


def git_commit() -> str:
    """The current commit, marked +dirty when the working tree has uncommitted changes."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head + ("+dirty" if dirty else "")


def _row_key(row: dict) -> tuple:
    """The cell a results row came from."""
    return (row["sessions"], row["depth"], row["shared"], row["capacity"], row["length"],
            row["cost"], tuple(row["durations"]), row["policy"], row["method"],
            row["evaluations"], row["seed"], row.get("reuse", "immediate"),
            row.get("holes", False))  # fmt: skip


def _cell_key(c: Cell) -> tuple:
    return (c.sessions, c.depth, c.shared, c.capacity, c.length, c.cost, c.durations,
            c.policy, c.method, c.budget, c.seed, c.reuse, c.holes)  # fmt: skip


def run_grid(run: dict[str, Any], experiment: str, results: Path) -> list[dict]:
    """Run every cell, in parallel, and write the rows to `results` in cell order.

    Rows are also appended to `<results>.partial` as they finish. If a run stops part-way,
    the next run resumes: cells that already have a row in the partial file are not run
    again (each row keeps the commit it was made at). Rows made with other search settings
    (`settings`) are run again. Set `resume: false` in `run` to start over."""
    todo = cells(run)
    commit = git_commit()
    workers = run.get("workers", 0) or os.cpu_count() or 1
    results.parent.mkdir(parents=True, exist_ok=True)
    partial = results.with_name(results.name + ".partial")
    rows: dict[int, dict] = {}
    if run.get("resume", True) and partial.exists():
        index = {_cell_key(c): i for i, c in enumerate(todo)}
        current = settings(run)
        for line in partial.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off when the run stopped
            i = index.get(_row_key(row))
            if (i is not None and row.get("experiment") == experiment
                    and row.get("settings") == current):
                rows[i] = row
        if rows:
            print(f"resuming: {len(rows)} of {len(todo)} cells already done", file=sys.stderr)
    pending = [i for i in range(len(todo)) if i not in rows]
    skipped = 0
    t0 = time.perf_counter()
    with partial.open("w") as log:
        for i in sorted(rows):
            log.write(json.dumps(rows[i]) + "\n")  # rewrite cleanly, without a cut-off line
        log.flush()
        if workers == 1:
            done = ((i, run_cell(todo[i], run, experiment, commit)) for i in pending)
            for count, (i, row) in enumerate(done, start=1):
                skipped += _keep(rows, i, row, log)
                _progress(count, len(pending), t0)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # Longest cells first (large universes, long sequences), so the run does not
                # end with a few slow cells on otherwise idle cores. Rows keep cell order.
                order = sorted(pending, key=lambda i: -_weight(todo[i]))
                futures = {
                    pool.submit(run_cell, todo[i], run, experiment, commit): i for i in order
                }
                for count, fut in enumerate(as_completed(futures), start=1):
                    skipped += _keep(rows, futures[fut], fut.result(), log)
                    _progress(count, len(pending), t0)
    ordered = [rows[i] for i in sorted(rows)]
    results.write_text("".join(json.dumps(r) + "\n" for r in ordered))
    partial.unlink()
    if skipped:
        print(f"{skipped} cells found no legal sequence and wrote no row", file=sys.stderr)
    return ordered


def _weight(cell: Cell) -> int:
    """A rough cost estimate for ordering: OPT dominates and grows with the universe and the
    sequence length."""
    return (cell.sessions * cell.depth + cell.shared) * cell.length * cell.budget


def _keep(rows: dict[int, dict], i: int, row: dict | None, log: Any) -> int:
    if row is None:
        return 1
    rows[i] = row
    log.write(json.dumps(row) + "\n")
    log.flush()
    return 0


def _progress(done: int, total: int, t0: float) -> None:
    if done == total or done % max(1, total // 20) == 0:
        elapsed = time.perf_counter() - t0
        eta = elapsed / done * (total - done)
        print(f"  {done}/{total} cells, {elapsed:.0f}s elapsed, ~{eta:.0f}s left",
              file=sys.stderr, flush=True)  # fmt: skip


def run_config(config: Config) -> None:
    """E2 and E3: run the grid that `config.run` describes."""
    run_grid(config.run, config.experiment, config.results)


def run_e7(config: Config) -> None:
    """E7 reuses E2's rows (plan §8: every E2 cell with durations {1} and with {1, 2, 4}, and
    the overlapping ones again under delayed reuse), relabelled as E7. `run: {from: <E2
    results file>}`."""
    source = config.run.get("from")
    if not source:
        raise ValueError("E7: run.from must name E2's results file")
    path = Path(source)
    if not path.exists():
        raise ValueError(f"E7: {path} not found; run E2 first")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [{**r, "experiment": "E7"} for r in rows if r.get("experiment") == "E2"]
    if not {r["overlap"] for r in rows} >= {False, True}:
        raise ValueError(f"E7: {path} needs E2 rows both with and without overlap")
    config.results.parent.mkdir(parents=True, exist_ok=True)
    config.results.write_text("".join(json.dumps(r) + "\n" for r in rows))

