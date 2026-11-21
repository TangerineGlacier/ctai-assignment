"""SIM-13: `cli ratio`. Until "lru" and opt_cost land, this runs the CLI with the test-only
SmallestLeaf policy and the brute-force optimum from tests/reference.py."""

from pathlib import Path

import pytest
from reference import SmallestLeaf, brute_opt

from prefixadv import cli
from prefixadv.policies.base import register

EXAMPLE = Path(__file__).resolve().parents[1] / "example.jsonl"

register("test_smallest_leaf")(SmallestLeaf)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_ratio_prints_both_costs_ratio_and_gap(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.opt, "opt_cost", lambda seq, inst, method="dp": brute_opt(seq, inst))
    code, out, _ = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(EXAMPLE),
    )
    assert code == 0
    lines = dict(line.split(":", 1) for line in out.strip().splitlines())
    policy_cost, opt_cost = int(lines["policy cost"]), int(lines["OPT cost"])
    assert policy_cost >= opt_cost > 0
    assert int(lines["gap"]) == policy_cost - opt_cost
    assert "=" in lines["ratio"]


def test_missing_opt_is_reported_not_crashed(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(
        capsys, "ratio", "--policy", "test_smallest_leaf", "--chains", "3x4",
        "--capacity", "6", "--seq-file", str(EXAMPLE),
    )
    if code == 2:  # opt_cost is still a stub
        assert "not available yet" in out
    else:
        assert code == 0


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
