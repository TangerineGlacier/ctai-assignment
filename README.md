# prefixadv

Adversarial stress-testing of prefix-cache eviction policies for LLM serving. We search for
request sequences on which a policy does badly, and measure how badly against the exact offline
optimum. CTAI group project, SUTD.

**The report** is [`docs/paper/Adversarial-Prefix-Cache-Eviction-Report.pdf`](docs/paper/Adversarial-Prefix-Cache-Eviction-Report.pdf)
(the editable Word file is next to it). [`docs/paper/experiment_map.md`](docs/paper/experiment_map.md)
maps each of its experiments to the configs, results and figures in this repository.

## What is here

- A simulator of a prefix KV cache as a tree, with overlapping requests, pinning, leaf-only or
  unrestricted eviction, and immediate or delayed reuse.
- Eviction policies: LRU, FIFO, LFU, cost-aware, RLT (randomised marking), random, and hardened
  LFU.
- Five exact solvers for the offline optimum that check each other: dynamic programming, two
  integer programs, SAT and brute force, plus an LP bound.
- Search methods for bad sequences: random, cruel, local search, beam search, MCTS, and
  exhaustive search on small cases.
- Experiments on six real traces, including validation against
  [PrefixSim](https://github.com/cacheMon/PrefixSim).

## Setup

Needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/TangerineGlacier/ctai-assignment.git
cd ctai-assignment
make setup             # venv, the six traces (about 600 MB) and a PrefixSim build
source .venv/bin/activate
make check             # ruff and the test suite
```

`docs/setup.md` lists the system packages the PrefixSim build needs and how to reuse traces or a
PrefixSim checkout you already have. For the code alone, without traces or PrefixSim:
`uv sync && uv run make check`. Add packages with `uv add`, not `uv pip install`: `uv sync`
removes anything else from `.venv`.

`pytest -m slow` runs the slower regression and solver cross-checks, which are skipped by default.

## Running

One instance from the command line:

```bash
# A policy's cost against the optimum on a given sequence
python -m prefixadv.cli ratio --policy lru --chains 3x4 --capacity 6 --seq-file example.jsonl

# Search for a bad sequence
python -m prefixadv.cli search --policy lfu --chains 3x2 --capacity 2 --length 20 \
    --method local_search --budget 2000 --seed 0
```

A whole experiment, from its config:

```bash
python -m prefixadv.experiments experiments/configs/e2.yaml --run   # run, then draw the figures
python -m prefixadv.experiments experiments/configs/e2.yaml         # redraw the figures only
```

`experiments/configs/smoke/` has small versions of the configs for a quick try.

## Layout

| Path | Contents |
|---|---|
| `src/prefixadv/` | The package: `simulator.py`, `policies/`, `opt/` (exact solvers), `adversary/` (search methods), `analysis/` (experiments) |
| `experiments/configs/` | One YAML config per experiment |
| `experiments/results/` | Results, one JSON row per test case, with the worst sequence found, both costs and the git commit |
| `experiments/figures/` | Figures used in the report |
| `scripts/` | Setup, trace download, PrefixSim runs and checks |
| `tests/` | The test suite |
| `docs/` | The report (`paper/`), the proposal, design notes (`setup.md`, `delayed_reuse.md`, `real_systems.md`, `opt_solvers.md`, `prefixsim_parity.md`, `concurrency.md`) and working notes (`notes/`) |
