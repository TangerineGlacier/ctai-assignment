"""Take a fresh clone to a state where every figure can be rebuilt (see docs/setup.md).

    python3 scripts/setup_checkout.py [--data-dir PATH] [--prefixsim-dir PATH] [--check | --dry-run]

Creates .venv with .[dev], fetches and verifies the six traces in data/, and clones and builds
PrefixSim at the pinned commit in external/PrefixSim. --data-dir and --prefixsim-dir link an
existing data/ and PrefixSim checkout instead of downloading them. Nothing is ever deleted.
Standard library only: it runs with the system python3 before any venv exists.
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXSIM_URL = "https://github.com/cacheMon/PrefixSim"
PREFIXSIM_COMMIT = "160d5f81724dd9ec28b10d6abb64615e6adbb332"  # docs/prefixsim_parity.md
PREFIXSIM = "external/PrefixSim"
VENV_PYTHON = ".venv/bin/python"

COMMANDS = [
    ("git", "sudo dnf install git"),
    ("curl", "sudo dnf install curl"),
    ("sha256sum", "sudo dnf install coreutils"),
    ("zstd", "sudo dnf install zstd"),
    ("uv", "https://docs.astral.sh/uv/"),
    ("cc", "sudo dnf install gcc"),
    ("c++", "sudo dnf install gcc-c++"),
    ("pkg-config", "sudo dnf install pkgconf-pkg-config"),
]
PKG_CONFIG_MODULES = [
    ("glib-2.0", "sudo dnf install glib2-devel"),
    ("libzstd", "sudo dnf install libzstd-devel"),
]


class SetupError(ValueError):
    pass


def has_pkg_config_module(module: str) -> bool:
    return subprocess.run(["pkg-config", "--exists", module], check=False).returncode == 0


def missing_prerequisites() -> list[tuple[str, str]]:
    missing = [(name, hint) for name, hint in COMMANDS if shutil.which(name) is None]
    have_pkg_config = shutil.which("pkg-config") is not None
    for module, hint in PKG_CONFIG_MODULES:
        if not have_pkg_config or not has_pkg_config_module(module):
            missing.append((module, hint))
    return missing


def _link(root: Path, target: Path, name: str) -> list[list[str]]:
    """The ln step that makes root/name point at target, or none if it already does."""
    path = root / name
    if not os.path.lexists(path):
        return [["ln", "-s", str(target.resolve()), name]]
    if path.is_symlink() and path.resolve() == target.resolve():
        return []
    raise SetupError(f"{path} already exists and is not a link to {target}; leaving it alone")


def plan(root: Path, data_dir: Path | None, prefixsim_dir: Path | None) -> list[list[str]]:
    steps = []
    if not (root / ".venv").exists():
        steps.append(["uv", "venv", "--python", "3.11", ".venv"])
    steps.append(["uv", "pip", "install", "--python", VENV_PYTHON, "-e", ".[dev]"])

    if data_dir is not None:
        if not all((data_dir / sub).is_dir() for sub in ("bailian", "madsys")):
            raise SetupError(f"--data-dir {data_dir} must be a directory with bailian/ and madsys/")
        steps += _link(root, data_dir, "data")
    steps.append(["bash", "scripts/fetch_traces.sh"])

    if prefixsim_dir is not None:
        if not (prefixsim_dir / "CMakeLists.txt").is_file():
            raise SetupError(f"--prefixsim-dir {prefixsim_dir} has no CMakeLists.txt")
        link = _link(root, prefixsim_dir, PREFIXSIM)
        if link:
            steps += [["mkdir", "-p", "external"], *link]
        src = prefixsim_dir
    else:
        if not os.path.lexists(root / PREFIXSIM):
            steps += [
                ["git", "clone", PREFIXSIM_URL, PREFIXSIM],
                ["git", "-C", PREFIXSIM, "checkout", "--detach", PREFIXSIM_COMMIT],
                ["git", "-C", PREFIXSIM, "submodule", "update", "--init", "--recursive"],
            ]
        src = root / PREFIXSIM

    bin_dir = src / "_build" / "bin"
    if not all((bin_dir / exe).exists() for exe in ("prefixsim", "traceConvLLM")):
        steps += [
            ["uv", "pip", "install", "--python", VENV_PYTHON, "cmake", "ninja"],
            ["cmake", "-G", "Ninja", "-S", PREFIXSIM, "-B", f"{PREFIXSIM}/_build",
             "-DCMAKE_BUILD_TYPE=Release"],
            ["ninja", "-C", f"{PREFIXSIM}/_build", "prefixsim", "traceConvLLM", "tracePrint"],
        ]
    return steps


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, metavar="PATH", help="link an existing data/")
    ap.add_argument("--prefixsim-dir", type=Path, metavar="PATH",
                    help="link an existing PrefixSim checkout")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="only check the prerequisites")
    mode.add_argument("--dry-run", action="store_true", help="print the steps, run nothing")
    args = ap.parse_args(argv)

    missing = missing_prerequisites()
    for name, hint in missing:
        print(f"missing: {name} ({hint})", file=sys.stderr)
    if args.check:
        if not missing:
            print("all prerequisites found")
        return 1 if missing else 0

    try:
        steps = plan(ROOT, args.data_dir, args.prefixsim_dir)
    except SetupError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.dry_run:
        for cmd in steps:
            print("+ " + shlex.join(cmd))
        return 0
    if missing:
        return 1

    path = f"{ROOT / '.venv' / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    env = {**os.environ, "PATH": path}
    for cmd in steps:
        print("+ " + shlex.join(cmd), flush=True)
        rc = subprocess.run(cmd, check=False, cwd=ROOT, env=env).returncode
        if rc != 0:
            print(f"error: step failed (exit {rc}): {shlex.join(cmd)}", file=sys.stderr)
            return 1
    print("setup done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
