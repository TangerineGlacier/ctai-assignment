# Setup

One command takes a fresh clone to a state where every figure can be rebuilt.

## Prerequisites

Python 3.11+ as `python3`, [uv](https://docs.astral.sh/uv/), and on Fedora:

```bash
sudo dnf install git curl coreutils zstd gcc gcc-c++ pkgconf-pkg-config glib2-devel libzstd-devel
```

Debian/Ubuntu:
`sudo apt install git curl coreutils zstd gcc g++ pkg-config libglib2.0-dev libzstd-dev`.

`python3 scripts/setup_checkout.py --check` lists anything missing with its install hint.

## The command

```bash
make setup                     # or: python3 scripts/setup_checkout.py
```

It runs, from the repo root, only the steps that are not already done:

1. `uv venv --python 3.11 .venv` if there is no `.venv`, then `uv sync`, which installs the
   project and the `dev` dependency group (pytest, hypothesis, ruff).
2. `bash scripts/fetch_traces.sh`: downloads the six traces into `data/` that are missing and
   checks every sha256. About 600 MB on disk and to download: about 300 MB of Bailian JSONL
   (`data/bailian/`) and about 300 MB of Madsys `.lcp.zst` (`data/madsys/`).
3. Clones PrefixSim into `external/PrefixSim` at the pinned commit
   `160d5f81724dd9ec28b10d6abb64615e6adbb332` (see `docs/prefixsim_parity.md`) and its
   libCacheSim submodule, unless `external/PrefixSim` exists.
4. Installs cmake and ninja into the venv and builds `prefixsim`, `traceConvLLM` and
   `tracePrint` in `external/PrefixSim/_build`, unless `prefixsim` and `traceConvLLM` are
   already in `_build/bin`.
   The next `uv sync` removes cmake and ninja again; that is fine, they are only needed for
   this build.

To reuse traces or a PrefixSim checkout from another directory instead of downloading them,
pass `--data-dir PATH` (a directory with `bailian/` and `madsys/`) and `--prefixsim-dir PATH`
(make: `DATA_DIR=...` and `PREFIXSIM_DIR=...`). They are symlinked as `data` and
`external/PrefixSim`; the sha256 check still runs on the linked traces.

`--dry-run` prints the steps without running them. The setup never deletes `data/` or
`external/`: if either exists and is not the requested link, it stops with an error.

## Verify on a fresh clone

For the figure freeze, with an existing checkout at `<existing>`:

```bash
git clone <repo> /tmp/prefixadv-fresh
cd /tmp/prefixadv-fresh
git checkout <branch>
python3 scripts/setup_checkout.py --data-dir <existing>/data \
  --prefixsim-dir <existing>/external/PrefixSim   # omit --prefixsim-dir to test the build too
.venv/bin/python -m pytest -q
.venv/bin/python -m prefixadv.experiments experiments/configs/<e>.yaml [--run]
.venv/bin/python scripts/e1_compare_plots.py
```

Then compare the regenerated figures with the committed ones.
