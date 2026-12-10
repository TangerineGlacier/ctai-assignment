"""One command per experiment, driven by its YAML config (plan N10).

    python -m prefixadv.experiments experiments/configs/e2.yaml          # figures only
    python -m prefixadv.experiments experiments/configs/e2.yaml --run    # run, then figures

A config names the experiment, its results file and one or two figures:

    experiment: E2
    results: experiments/results/e2.jsonl
    figures:
      - kind: ratio_vs_length          # a key of prefixadv.analysis.plots.PLOTS
        output: experiments/figures/e2_length.pdf
        where: {overlap: false}        # optional row filter
      - kind: ratio_vs_capacity
        output: experiments/figures/e2_capacity.pdf

Relative paths are relative to the working directory (run from the repo root). Only rows
whose `experiment` matches the config are plotted.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from prefixadv.analysis import (
    adversarial,
    attacker,
    e1,
    hardened_eval,
    p2_policies,
    patterns,
    plots,
    trace_match,
)

plots.PLOTS.update(patterns.PLOTS)
plots.PLOTS.update(trace_match.PLOTS)
plots.PLOTS.update(attacker.PLOTS)
plots.PLOTS.update(hardened_eval.PLOTS)
plots.PLOTS.update(p2_policies.PLOTS)

EXPERIMENTS = (*(f"E{i}" for i in range(1, 8)), "holes")  # holes: stretch B (plan §2.7)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class FigureSpec:
    kind: str
    output: Path
    where: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    experiment: str
    results: Path
    figures: list[FigureSpec]
    run: dict[str, Any] = field(default_factory=dict)


def _keys(d: dict[str, Any], required: set[str], optional: set[str], where: str) -> None:
    for key in sorted(required - d.keys()):
        raise ConfigError(f"{where}: missing key {key!r}")
    for key in sorted(d.keys() - required - optional):
        raise ConfigError(f"{where}: unknown key {key!r}")


def _figure(raw: Any, where: str) -> FigureSpec:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: must be a mapping")
    _keys(raw, {"kind", "output"}, {"where"}, where)
    if raw["kind"] not in plots.PLOTS:
        raise ConfigError(
            f"{where}: unknown plot kind {raw['kind']!r}; expected one of {sorted(plots.PLOTS)}"
        )
    filt = raw.get("where") or {}
    if not isinstance(filt, dict):
        raise ConfigError(f"{where}: 'where' must be a mapping of field to value(s)")
    return FigureSpec(raw["kind"], Path(raw["output"]), filt)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: config must be a mapping")
    _keys(raw, {"experiment", "results", "figures"}, {"run"}, str(path))
    if raw["experiment"] not in EXPERIMENTS:
        raise ConfigError(f"{path}: unknown experiment {raw['experiment']!r}; expected E1-E7 or holes")
    figs = raw["figures"]
    if not isinstance(figs, list) or not 1 <= len(figs) <= 2:
        raise ConfigError(f"{path}: 'figures' must list one or two figures")
    run = raw.get("run", {})
    if not isinstance(run, dict):
        raise ConfigError(f"{path}: 'run' must be a mapping")
    return Config(
        raw["experiment"],
        Path(raw["results"]),
        [_figure(f, f"{path} figure {i + 1}") for i, f in enumerate(figs)],
        run,
    )


# --- run step -------------------------------------------------------------------------------
# Each experiment's runner reads config.run and writes its rows to config.results.
def _run_e5(config: Config) -> None:
    # E5 has three runners (trace_match's pattern counts, attacker's cost curves and
    # p2_policies' simulated misses on the P2 matches), all writing rows labelled
    # experiment='E5', so RUNNERS cannot tell them apart by experiment alone. Dispatch on the
    # results stem instead: e5_attacker.jsonl is the attacker run, e5_p2_policies.jsonl the
    # policy check.
    if "attacker" in config.results.stem:
        attacker.run_config(config)
    elif "p2_policies" in config.results.stem:
        p2_policies.run_config(config)
    else:
        trace_match.run_config(config)


RUNNERS: dict[str, Callable[[Config], None]] = {
    "E1": e1.run_config,
    "E2": adversarial.run_config,
    "E3": adversarial.run_config,
    "E4": patterns.run_config,
    "E5": _run_e5,
    "E6": hardened_eval.run_config,
    "E7": adversarial.run_e7,  # reuses E2's rows
    "holes": adversarial.run_config,  # stretch B: the E2 grid with and without holes
}


def run_experiment(config: Config) -> None:
    runner = RUNNERS.get(config.experiment)
    if runner is None:
        raise ConfigError(
            f"no runner for {config.experiment} yet; add it to prefixadv.experiments.RUNNERS, "
            f"or write {config.results} another way and rerun without --run"
        )
    runner(config)


# --- figures --------------------------------------------------------------------------------


def make_figures(config: Config) -> list[Path]:
    if not config.results.exists():
        raise ConfigError(
            f"results file {config.results} not found; run the experiment first (--run)"
        )
    rows = plots.select(plots.read_results(config.results), {"experiment": config.experiment})
    written = []
    for spec in config.figures:
        fig = plots.PLOTS[spec.kind](rows, where=spec.where)
        written.append(plots.save(fig, spec.output))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m prefixadv.experiments",
        description="Regenerate an experiment's figures from its YAML config.",
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--run", action="store_true", help="run the experiment first")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.run:
            run_experiment(config)
        for path in make_figures(config):
            print(path)
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
