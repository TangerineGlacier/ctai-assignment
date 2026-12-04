"""prefixadv.prefixsim: the I/O around the PrefixSim binaries, run against fake binaries so
neither the real build nor data/ is needed."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from prefixadv import prefixsim
from prefixadv.model import TimedRequest

SEQ = [
    TimedRequest((0, 1), 0, 5, 7),
    TimedRequest((0, 2), 1, 3, 2),
    TimedRequest((3,), 2, 5, 0),
]

TRACECONV = """\
#!{python}
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
with open({log!r}, "a") as f:
    f.write(json.dumps(sys.argv) + "\\n")
shutil.copy(args[args.index("--input") + 1], {seen!r})
Path(args[args.index("--output") + 1] + ".zst").touch()
"""

PREFIXSIM = """\
#!{python}
import json, sys
args = sys.argv[1:]
with open({log!r}, "a") as f:
    f.write(json.dumps(sys.argv) + "\\n")
if {exit_code}:
    sys.exit({exit_code})
k = args[args.index("--cache-size") + 1]
cost = args[args.index("--cost-model") + 1]
for algo in args[args.index("--algo") + 1].split(","):
    print(f"{{algo:<10}} block hit ratio 0.5")
    print(f"RESULT algo={{algo}} cache_size={{k}} cost_model={{cost}} compute_saving_ratio=0.5 "
          "block_hit_ratio=0.5 n_unexpected_eviction=0 n_req_skipped=0")
"""


def write_fake_bin(
    root: Path, exit_code: int = 0, traceconv: bool = True, sim: bool = True
) -> tuple[Path, Path, Path]:
    """Fake traceConvLLM and prefixsim in root/bin. Both append their argv to root/log.jsonl;
    traceConvLLM also copies its input to root/seen.jsonl. Returns (bin, log, seen)."""
    bin_dir, log, seen = root / "bin", root / "log.jsonl", root / "seen.jsonl"
    bin_dir.mkdir()
    scripts = {}
    if traceconv:
        scripts["traceConvLLM"] = TRACECONV.format(python=sys.executable, log=str(log),
                                                   seen=str(seen))
    if sim:
        scripts["prefixsim"] = PREFIXSIM.format(python=sys.executable, log=str(log),
                                                exit_code=exit_code)
    for name, text in scripts.items():
        path = bin_dir / name
        path.write_text(text)
        path.chmod(0o755)
    return bin_dir, log, seen


def calls(log: Path, binary: str) -> list[list[str]]:
    argvs = [json.loads(line) for line in log.read_text().splitlines()]
    return [a[1:] for a in argvs if Path(a[0]).name == binary]


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def test_write_jsonl_sorts_by_end_and_shifts_ids(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    prefixsim.write_jsonl(SEQ, path)
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    assert recs == [
        {"timestamp": 3, "timestamp_arrival": 1, "hash_ids": [1, 3], "output_length": 2},
        {"timestamp": 5, "timestamp_arrival": 0, "hash_ids": [1, 2], "output_length": 7},
        {"timestamp": 5, "timestamp_arrival": 2, "hash_ids": [4], "output_length": 0},
    ]


def test_parse_results_one_dict_per_result_line() -> None:
    text = (
        "lru  block hit ratio 0.5\n"
        "RESULT algo=lru cache_size=8 cost_model=linear:865,2 block_hit_ratio=0.25\n"
        "TIME elapsed_s=1.5\n"
        "RESULT algo=fifo cache_size=16 cost_model=uniform block_hit_ratio=0.5\n"
    )
    first, second = prefixsim.parse_results(text)
    assert first == {"algo": "lru", "cache_size": 8, "cost_model": "linear:865,2",
                     "block_hit_ratio": 0.25}
    assert type(first["cache_size"]) is int
    assert type(first["block_hit_ratio"]) is float
    assert second["algo"] == "fifo" and second["cache_size"] == 16
    assert prefixsim.parse_results("no results here\n") == []


@pytest.mark.parametrize(
    ("traceconv", "sim", "want"), [(True, True, True), (True, False, False),
                                   (False, True, False), (False, False, False)]
)
def test_have_binaries_needs_both(tmp_path: Path, traceconv: bool, sim: bool, want: bool) -> None:
    bin_dir, _, _ = write_fake_bin(tmp_path, traceconv=traceconv, sim=sim)
    assert prefixsim.have_binaries(bin_dir) is want


def test_run_returns_results_in_capacity_then_algo_order(tmp_path: Path) -> None:
    bin_dir, log, _ = write_fake_bin(tmp_path)
    got = prefixsim.run(bin_dir, SEQ, [3, 4], ["lru", "fifo"])
    assert [(r["cache_size"], r["algo"]) for r in got] == [
        (3, "lru"), (3, "fifo"), (4, "lru"), (4, "fifo")
    ]
    assert all(r["compute_saving_ratio"] == 0.5 and r["cost_model"] == "uniform" for r in got)
    sims = calls(log, "prefixsim")
    assert [flag(a, "--cache-size") for a in sims] == ["3", "4"]
    for a in sims:
        assert flag(a, "--cost-model") == "uniform"
        assert flag(a, "--algo") == "lru,fifo"
        assert flag(a, "--trace").endswith(".lcp.zst")


def test_run_converts_the_write_jsonl_file(tmp_path: Path) -> None:
    bin_dir, log, seen = write_fake_bin(tmp_path)
    prefixsim.run(bin_dir, SEQ, [3], ["lru"], cost_model="uniform")
    (conv,) = calls(log, "traceConvLLM")
    src, out = Path(flag(conv, "--input")), Path(flag(conv, "--output"))
    assert src.name == "x.jsonl" and out.name == "x.lcp"
    (sim,) = calls(log, "prefixsim")
    assert flag(sim, "--trace") == str(out) + ".zst"
    want = tmp_path / "want.jsonl"
    prefixsim.write_jsonl(SEQ, want)
    assert seen.read_text() == want.read_text()


def test_run_passes_the_cost_model(tmp_path: Path) -> None:
    bin_dir, log, _ = write_fake_bin(tmp_path)
    got = prefixsim.run(bin_dir, SEQ, [3], ["lru"], cost_model="linear:865,2")
    assert got[0]["cost_model"] == "linear:865,2"
    (sim,) = calls(log, "prefixsim")
    assert flag(sim, "--cost-model") == "linear:865,2"


def test_run_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir, _, _ = write_fake_bin(tmp_path)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    before = sorted(os.listdir(bin_dir))
    prefixsim.run(bin_dir, SEQ, [3, 4], ["lru"])
    assert os.listdir(cwd) == []
    assert sorted(os.listdir(bin_dir)) == before


def test_run_raises_on_a_failing_binary(tmp_path: Path) -> None:
    bin_dir, _, _ = write_fake_bin(tmp_path, exit_code=3)
    with pytest.raises(subprocess.CalledProcessError):
        prefixsim.run(bin_dir, SEQ, [3], ["lru"])


def test_run_without_binaries_names_the_dir(tmp_path: Path) -> None:
    bin_dir, log, _ = write_fake_bin(tmp_path, traceconv=False)
    with pytest.raises(FileNotFoundError, match=re.escape(str(bin_dir))):
        prefixsim.run(bin_dir, SEQ, [3], ["lru"])
    assert not log.exists()
