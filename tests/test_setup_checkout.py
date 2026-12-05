"""Tests for scripts/setup_checkout.py: prerequisite checks, the setup plan and the runner.
The script is not a package, so it is loaded from its path. Nothing here touches the network."""

from __future__ import annotations

import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "setup_checkout.py"
_spec = importlib.util.spec_from_file_location("setup_checkout", _PATH)
sc = importlib.util.module_from_spec(_spec)
sys.modules["setup_checkout"] = sc
_spec.loader.exec_module(sc)

VENV = ["uv", "venv", "--python", "3.11", ".venv"]
INSTALL = ["uv", "pip", "install", "--python", ".venv/bin/python", "-e", ".[dev]"]
FETCH = ["bash", "scripts/fetch_traces.sh"]
CLONE = ["git", "clone", sc.PREFIXSIM_URL, "external/PrefixSim"]
CHECKOUT = ["git", "-C", "external/PrefixSim", "checkout", "--detach", sc.PREFIXSIM_COMMIT]
SUBMODULE = ["git", "-C", "external/PrefixSim", "submodule", "update", "--init", "--recursive"]
BUILD_TOOLS = ["uv", "pip", "install", "--python", ".venv/bin/python", "cmake", "ninja"]
CMAKE = [
    "cmake", "-G", "Ninja", "-S", "external/PrefixSim", "-B", "external/PrefixSim/_build",
    "-DCMAKE_BUILD_TYPE=Release",
]
NINJA = ["ninja", "-C", "external/PrefixSim/_build", "prefixsim", "traceConvLLM", "tracePrint"]
MKDIR = ["mkdir", "-p", "external"]


def _which_all_but(*absent):
    return lambda name: None if name in absent else f"/usr/bin/{name}"


def _pkg_all_but(*absent):
    return lambda module: module not in absent


@pytest.fixture
def found(monkeypatch):
    monkeypatch.setattr(sc.shutil, "which", _which_all_but())
    monkeypatch.setattr(sc, "has_pkg_config_module", _pkg_all_but())


def _data_dir(tmp_path):
    d = tmp_path / "shared_data"
    (d / "bailian").mkdir(parents=True)
    (d / "madsys").mkdir()
    return d


def _prefixsim_dir(tmp_path, built):
    d = tmp_path / "shared_prefixsim"
    d.mkdir()
    (d / "CMakeLists.txt").write_text("")
    if built:
        (d / "_build" / "bin").mkdir(parents=True)
        (d / "_build" / "bin" / "prefixsim").write_text("")
        (d / "_build" / "bin" / "traceConvLLM").write_text("")
    return d


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "root"
    r.mkdir()
    monkeypatch.setattr(sc, "ROOT", r)
    return r


def test_pinned_prefixsim():
    assert sc.PREFIXSIM_URL == "https://github.com/cacheMon/PrefixSim"
    assert sc.PREFIXSIM_COMMIT == "160d5f81724dd9ec28b10d6abb64615e6adbb332"
    assert issubclass(sc.SetupError, ValueError)


def test_has_pkg_config_module_uses_returncode(monkeypatch):
    calls = []

    def run(cmd, *args, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0 if cmd[-1] == "glib-2.0" else 1)

    monkeypatch.setattr(sc.subprocess, "run", run)
    assert sc.has_pkg_config_module("glib-2.0") is True
    assert sc.has_pkg_config_module("libzstd") is False
    assert calls == [["pkg-config", "--exists", "glib-2.0"], ["pkg-config", "--exists", "libzstd"]]


def test_check_all_found(found, capsys):
    assert sc.missing_prerequisites() == []
    assert sc.main(["--check"]) == 0
    assert "all prerequisites found" in capsys.readouterr().out


def test_check_missing_zstd(monkeypatch, capsys):
    monkeypatch.setattr(sc.shutil, "which", _which_all_but("zstd"))
    monkeypatch.setattr(sc, "has_pkg_config_module", _pkg_all_but())
    assert sc.missing_prerequisites() == [("zstd", "sudo dnf install zstd")]
    assert sc.main(["--check"]) == 1
    err = capsys.readouterr().err
    assert "missing: zstd" in err
    assert "dnf install zstd" in err


@pytest.mark.parametrize(
    ("absent_cmd", "absent_mod", "name", "hint"),
    [
        (None, "glib-2.0", "glib-2.0", "glib2-devel"),
        (None, "libzstd", "libzstd", "libzstd-devel"),
        ("c++", None, "c++", "gcc-c++"),
    ],
)
def test_missing_hints(monkeypatch, absent_cmd, absent_mod, name, hint):
    monkeypatch.setattr(sc.shutil, "which", _which_all_but(absent_cmd))
    monkeypatch.setattr(sc, "has_pkg_config_module", _pkg_all_but(absent_mod))
    missing = sc.missing_prerequisites()
    assert len(missing) == 1
    assert missing[0][0] == name
    assert hint in missing[0][1]


def test_missing_order_and_hints(monkeypatch):
    monkeypatch.setattr(sc.shutil, "which", lambda name: None)

    def never(module):
        raise AssertionError("pkg-config must not be called when it is missing")

    monkeypatch.setattr(sc, "has_pkg_config_module", never)
    assert sc.missing_prerequisites() == [
        ("git", "sudo dnf install git"),
        ("curl", "sudo dnf install curl"),
        ("sha256sum", "sudo dnf install coreutils"),
        ("zstd", "sudo dnf install zstd"),
        ("uv", "https://docs.astral.sh/uv/"),
        ("cc", "sudo dnf install gcc"),
        ("c++", "sudo dnf install gcc-c++"),
        ("pkg-config", "sudo dnf install pkgconf-pkg-config"),
        ("glib-2.0", "sudo dnf install glib2-devel"),
        ("libzstd", "sudo dnf install libzstd-devel"),
    ]


def test_missing_pkg_config_reports_modules_without_calling_it(monkeypatch):
    monkeypatch.setattr(sc.shutil, "which", _which_all_but("pkg-config"))

    def never(module):
        raise AssertionError("pkg-config must not be called when it is missing")

    monkeypatch.setattr(sc, "has_pkg_config_module", never)
    names = [name for name, _ in sc.missing_prerequisites()]
    assert names == ["pkg-config", "glib-2.0", "libzstd"]


def test_plan_empty_root(tmp_path):
    steps = sc.plan(tmp_path, None, None)
    assert steps == [VENV, INSTALL, FETCH, CLONE, CHECKOUT, SUBMODULE, BUILD_TOOLS, CMAKE, NINJA]
    assert not any(step[0] == "ln" for step in steps)


def test_plan_existing_venv(tmp_path):
    (tmp_path / ".venv").mkdir()
    steps = sc.plan(tmp_path, None, None)
    assert VENV not in steps
    assert steps[0] == INSTALL


def test_plan_links_data_dir_before_fetch(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    data = _data_dir(tmp_path)
    steps = sc.plan(root, data, None)
    link = ["ln", "-s", str(data.resolve()), "data"]
    assert link in steps
    assert steps[steps.index(link) + 1] == FETCH


def test_plan_data_already_linked(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    data = _data_dir(tmp_path)
    (root / "data").symlink_to(data.resolve())
    steps = sc.plan(root, data, None)
    assert not any(step[0] == "ln" and step[-1] == "data" for step in steps)
    assert FETCH in steps


def test_plan_data_conflict(tmp_path):
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    with pytest.raises(sc.SetupError, match="already exists"):
        sc.plan(root, _data_dir(tmp_path), None)


def test_main_data_conflict(root, tmp_path, found, capsys):
    (root / "data").mkdir()
    assert sc.main(["--dry-run", "--data-dir", str(_data_dir(tmp_path))]) == 2
    assert "error:" in capsys.readouterr().err


def test_plan_data_dir_without_madsys(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    data = tmp_path / "partial"
    (data / "bailian").mkdir(parents=True)
    with pytest.raises(sc.SetupError) as exc:
        sc.plan(root, data, None)
    assert "--data-dir" in str(exc.value)
    assert str(data) in str(exc.value)


def test_plan_data_dir_missing(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    data = tmp_path / "nowhere"
    with pytest.raises(sc.SetupError) as exc:
        sc.plan(root, data, None)
    assert "--data-dir" in str(exc.value)
    assert str(data) in str(exc.value)


def test_main_bad_data_dir(root, tmp_path, found, capsys):
    assert sc.main(["--data-dir", str(tmp_path / "nowhere")]) == 2
    assert "error:" in capsys.readouterr().err


def test_plan_prefixsim_dir_built(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    ps = _prefixsim_dir(tmp_path, built=True)
    steps = sc.plan(root, None, ps)
    link = ["ln", "-s", str(ps.resolve()), "external/PrefixSim"]
    assert steps.index(MKDIR) + 1 == steps.index(link)
    assert steps[-1] == link
    for absent in (CLONE, CHECKOUT, SUBMODULE, BUILD_TOOLS, CMAKE, NINJA):
        assert absent not in steps


def test_plan_prefixsim_dir_unbuilt(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    ps = _prefixsim_dir(tmp_path, built=False)
    steps = sc.plan(root, None, ps)
    link = ["ln", "-s", str(ps.resolve()), "external/PrefixSim"]
    assert steps[-5:] == [MKDIR, link, BUILD_TOOLS, CMAKE, NINJA]
    assert CLONE not in steps


def test_plan_prefixsim_dir_already_linked(tmp_path):
    root = tmp_path / "root"
    (root / "external").mkdir(parents=True)
    ps = _prefixsim_dir(tmp_path, built=True)
    (root / "external" / "PrefixSim").symlink_to(ps.resolve())
    steps = sc.plan(root, None, ps)
    assert not any(step[0] == "ln" for step in steps)
    assert CLONE not in steps


def test_plan_prefixsim_conflict(tmp_path):
    root = tmp_path / "root"
    (root / "external" / "PrefixSim").mkdir(parents=True)
    ps = _prefixsim_dir(tmp_path, built=True)
    with pytest.raises(sc.SetupError, match="already exists"):
        sc.plan(root, None, ps)


def test_plan_prefixsim_dir_without_cmakelists(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    ps = tmp_path / "not_prefixsim"
    ps.mkdir()
    with pytest.raises(sc.SetupError, match="--prefixsim-dir"):
        sc.plan(root, None, ps)


def test_plan_existing_clone_unbuilt(tmp_path):
    (tmp_path / "external" / "PrefixSim").mkdir(parents=True)
    steps = sc.plan(tmp_path, None, None)
    assert steps == [VENV, INSTALL, FETCH, BUILD_TOOLS, CMAKE, NINJA]


def test_plan_existing_clone_partly_built(tmp_path):
    bin_dir = tmp_path / "external" / "PrefixSim" / "_build" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "prefixsim").write_text("")
    steps = sc.plan(tmp_path, None, None)
    assert steps[-3:] == [BUILD_TOOLS, CMAKE, NINJA]


def test_plan_existing_clone_built(tmp_path):
    bin_dir = tmp_path / "external" / "PrefixSim" / "_build" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "prefixsim").write_text("")
    (bin_dir / "traceConvLLM").write_text("")
    assert sc.plan(tmp_path, None, None) == [VENV, INSTALL, FETCH]


def _no_run(*args, **kwargs):
    raise AssertionError("subprocess.run must not be called")


@pytest.mark.parametrize("missing", [[], [("zstd", "sudo dnf install zstd")]])
def test_dry_run_prints_plan(root, monkeypatch, capsys, missing):
    monkeypatch.setattr(sc, "missing_prerequisites", lambda: missing)
    monkeypatch.setattr(sc.subprocess, "run", _no_run)
    assert sc.main(["--dry-run"]) == 0
    out = capsys.readouterr().out.splitlines()
    expected = ["+ " + shlex.join(step) for step in sc.plan(root, None, None)]
    assert [line for line in out if line.startswith("+ ")] == expected


def test_run_stops_when_prerequisite_missing(root, monkeypatch):
    monkeypatch.setattr(sc, "missing_prerequisites", lambda: [("uv", "https://docs.astral.sh/uv/")])
    monkeypatch.setattr(sc.subprocess, "run", _no_run)
    assert sc.main([]) == 1


def _recorder(calls, fail_at=None, code=5):
    def run(cmd, *args, **kwargs):
        calls.append((cmd, kwargs))
        rc = code if len(calls) == fail_at else 0
        return subprocess.CompletedProcess(cmd, rc)

    return run


def test_run_executes_every_step(root, monkeypatch, capsys):
    monkeypatch.setattr(sc, "missing_prerequisites", list)
    expected = sc.plan(root, None, None)
    calls = []
    monkeypatch.setattr(sc.subprocess, "run", _recorder(calls))
    assert sc.main([]) == 0
    assert [cmd for cmd, _ in calls] == expected
    for _, kwargs in calls:
        assert Path(kwargs["cwd"]) == root
        assert kwargs["env"]["PATH"].startswith(str(root / ".venv" / "bin"))
    assert "setup done" in capsys.readouterr().out


def test_run_stops_at_failed_step(root, monkeypatch, capsys):
    monkeypatch.setattr(sc, "missing_prerequisites", list)
    calls = []
    monkeypatch.setattr(sc.subprocess, "run", _recorder(calls, fail_at=2, code=5))
    assert sc.main([]) == 1
    assert len(calls) == 2
    assert "step failed (exit 5)" in capsys.readouterr().err


def test_check_and_dry_run_are_exclusive():
    with pytest.raises(SystemExit) as exc:
        sc.main(["--check", "--dry-run"])
    assert exc.value.code == 2
