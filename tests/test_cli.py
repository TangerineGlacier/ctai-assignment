"""SIM-13: `cli ratio`. Until "lru" lands, this runs the CLI with the test-only SmallestLeaf
policy."""

import json
from pathlib import Path

import pytest
from reference import SmallestLeaf

from prefixadv import cli
from prefixadv.policies.base import register

EXAMPLE = Path(__file__).resolve().parents[1] / "example.jsonl"

register("test_smallest_leaf")(SmallestLeaf)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("method", ["auto", "dp", "ilp", "gap", "sat", "brute"])
def test_ratio_prints_both_costs_ratio_and_gap(
    capsys: pytest.CaptureFixture[str], method: str
) -> None:
    code, out, _ = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(EXAMPLE), "--opt", method,
    )
    assert code == 0
    lines = dict(line.split(":", 1) for line in out.strip().splitlines())
    policy_cost, opt_cost = int(lines["policy cost"]), int(lines["OPT cost"])
    assert policy_cost >= opt_cost > 0
    assert int(lines["gap"]) == policy_cost - opt_cost
    assert "=" in lines["ratio"]


def test_unknown_opt_method_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(EXAMPLE), "--opt", "nope",
    )
    assert code == 1
    assert "unknown OPT method" in err


def test_unknown_policy_lists_the_known_ones(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(
        capsys, "ratio", "--policy", "nope", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(EXAMPLE),
    )
    assert code == 1
    assert "unknown policy 'nope'" in err
    assert "test_smallest_leaf" in err


def test_sequence_must_fit_the_universe(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"timestamp": 0, "hash_ids": [1, 2]}\n')
    code, _, err = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(bad),
    )
    assert code == 1
    assert "not a path" in err


def test_chains_spec_with_shared_prefix() -> None:
    assert len(cli.parse_chains("3x4+2")) == 14


def test_holes_flag(capsys: pytest.CaptureFixture[str]) -> None:
    costs = {}
    for flag in ([], ["--holes"]):
        code, out, _ = run(
            capsys, "ratio", "--policy", "lru", "--chains", "3x4",
            "--capacity", "6", "--seq-file", str(EXAMPLE), *flag,
        )
        assert code == 0
        lines = dict(line.split(":", 1) for line in out.strip().splitlines())
        costs[bool(flag)] = int(lines["OPT cost"])
    assert costs[True] <= costs[False]


def test_delayed_reuse_flag(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(EXAMPLE), "--reuse", "delayed",
    )
    assert code == 0
    lines = dict(line.split(":", 1) for line in out.strip().splitlines())
    assert int(lines["policy cost"]) >= int(lines["OPT cost"]) > 0


def test_overflow_still_prints_the_policy_cost(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "4", "--seq-file", str(EXAMPLE),
    )
    assert code == 2
    assert "policy cost:" in out
    assert "not defined" in out
    assert "rule 9 overflow" in err


def test_search_prints_the_worst_sequence_and_appends_a_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "demo.jsonl"
    argv = ["search", "--policy", "lru", "--chains", "3x2", "--capacity", "3", "--length", "6",
            "--durations", "1,2", "--budget", "200", "--out", str(out)]  # fmt: skip
    assert cli.main(argv) == 0
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert "ratio:" in text and "OPT cost:" in text and "appended to" in text
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["ratio_exact"] == rows[1]["ratio_exact"]  # seeded
    assert rows[0]["experiment"] == "search" and rows[0]["durations"] == [1, 2]
    assert rows[0]["method"] == "local_search" and rows[0]["commit"]


def test_search_refuses_bad_input(capsys: pytest.CaptureFixture[str]) -> None:
    base = ["search", "--chains", "3x2", "--capacity", "3", "--length", "4"]
    assert cli.main([*base, "--policy", "random", "--method", "cruel"]) == 1
    assert "randomised" in capsys.readouterr().err
    assert cli.main([*base, "--policy", "lru", "--method", "genetic"]) == 1
    assert "unknown method" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([*base, "--policy", "lru", "--durations", "0,1"])
