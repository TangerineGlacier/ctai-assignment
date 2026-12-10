"""N10: one command regenerates an experiment's figures from its YAML config."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from prefixadv import experiments

REPO = Path(__file__).resolve().parents[1]

ROWS = [
    {"experiment": "E2", "policy": "lru", "method": "random", "length": 10, "capacity": 6,
     "evaluations": 100, "overlap": False, "ratio": 1.4, "gap": 2, "seed": 0},
    {"experiment": "E2", "policy": "lru", "method": "random", "length": 20, "capacity": 6,
     "evaluations": 100, "overlap": False, "ratio": 1.6, "gap": 3, "seed": 0},
    {"experiment": "E2", "policy": "lru", "method": "random", "length": 20, "capacity": 8,
     "evaluations": 100, "overlap": True, "ratio": 1.9, "gap": 4, "seed": 0},
    # Another experiment's row in the same file must not leak into E2's figures.
    {"experiment": "E3", "policy": "lru", "method": "random", "length": 10, "capacity": 6,
     "evaluations": 100, "overlap": False, "ratio": 9.0, "gap": 9, "seed": 0},
]


def write_config(tmp_path: Path, **overrides: object) -> Path:
    results = tmp_path / "e2.jsonl"
    results.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    cfg: dict[str, object] = {
        "experiment": "E2",
        "results": str(results),
        "figures": [
            {"kind": "ratio_vs_length", "output": str(tmp_path / "out" / "length.png"),
             "where": {"overlap": False}},
            {"kind": "ratio_vs_capacity", "output": str(tmp_path / "out" / "capacity.pdf")},
        ],
    }
    cfg.update(overrides)
    cfg = {k: v for k, v in cfg.items() if v is not None}
    path = tmp_path / "e2.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_load_config(tmp_path: Path) -> None:
    cfg = experiments.load_config(write_config(tmp_path))
    assert cfg.experiment == "E2"
    assert cfg.results == tmp_path / "e2.jsonl"
    assert [f.kind for f in cfg.figures] == ["ratio_vs_length", "ratio_vs_capacity"]
    assert cfg.figures[0].where == {"overlap": False}
    assert cfg.figures[1].where == {}


def test_make_figures_writes_each_output(tmp_path: Path) -> None:
    cfg = experiments.load_config(write_config(tmp_path))
    written = experiments.make_figures(cfg)
    assert written == [tmp_path / "out" / "length.png", tmp_path / "out" / "capacity.pdf"]
    assert written[0].read_bytes()[:4] == b"\x89PNG"
    assert written[1].read_bytes()[:4] == b"%PDF"


def test_make_figures_uses_only_this_experiments_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[dict[str, object]]] = []
    real = experiments.plots.PLOTS["ratio_vs_length"]

    def spy(rows, where=None):  # type: ignore[no-untyped-def]
        seen.append(rows)
        return real(rows, where=where)

    monkeypatch.setitem(experiments.plots.PLOTS, "ratio_vs_length", spy)
    experiments.make_figures(experiments.load_config(write_config(tmp_path)))
    assert seen and all(r["experiment"] == "E2" for r in seen[0])
    assert len(seen[0]) == 3


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"experiment": None}, "missing key 'experiment'"),
        ({"results": None}, "missing key 'results'"),
        ({"figures": None}, "missing key 'figures'"),
        ({"experiment": "E9"}, "unknown experiment 'E9'"),
        ({"figures": []}, "one or two figures"),
        ({"figures": [{"kind": "ratio_vs_length", "output": "a.png"}] * 3}, "one or two figures"),
        ({"figures": [{"kind": "pie", "output": "a.png"}]}, "unknown plot kind 'pie'"),
        ({"figures": [{"kind": "ratio_vs_length"}]}, "missing key 'output'"),
        ({"figures": [{"kind": "ratio_vs_length", "output": "a.png", "colour": "red"}]},
         "unknown key 'colour'"),
        ({"figures": [{"kind": "ratio_vs_length", "output": "a.png", "where": [1]}]},
         "'where' must be a mapping"),
        ({"seeds": 3}, "unknown key 'seeds'"),
    ],
)
def test_config_errors(tmp_path: Path, overrides: dict[str, object], message: str) -> None:
    with pytest.raises(experiments.ConfigError, match=message):
        experiments.load_config(write_config(tmp_path, **overrides))


def test_config_must_be_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(experiments.ConfigError, match="mapping"):
        experiments.load_config(path)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = experiments.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_cli_regenerates_figures(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, str(write_config(tmp_path)))
    assert code == 0, err
    assert str(tmp_path / "out" / "length.png") in out
    assert (tmp_path / "out" / "capacity.pdf").exists()


def test_cli_bad_config_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, str(write_config(tmp_path, experiment="E9")))
    assert code == 1
    assert "unknown experiment 'E9'" in err


def test_cli_missing_results_exits_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, str(write_config(tmp_path, results=str(tmp_path / "none.jsonl"))))
    assert code == 1
    assert "none.jsonl" in err and "--run" in err


def test_cli_run_flag_without_runner_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every experiment E1-E7 has a runner now; remove one to exercise the error path.
    monkeypatch.delitem(experiments.RUNNERS, "E4")
    code, _, err = run(capsys, str(write_config(tmp_path, experiment="E4")), "--run")
    assert code == 1
    assert "no runner for E4 yet" in err


def test_cli_usage_error_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        experiments.main([])
    assert e.value.code == 2


@pytest.mark.parametrize(
    "name", ["e1.yaml", "e2.yaml", "e3.yaml", "e4.yaml", "e5.yaml", "e5_attacker.yaml",
             "e6.yaml", "e7.yaml"]
)
def test_shipped_configs_are_valid(name: str) -> None:
    cfg = experiments.load_config(REPO / "experiments" / "configs" / name)
    # e5_attacker.yaml is a second E5 config: experiment is the part before the underscore,
    # while its results file keeps the full stem (e5_attacker.jsonl).
    assert cfg.experiment == name.removesuffix(".yaml").split("_")[0].upper()
    assert cfg.results == Path("experiments/results") / name.replace(".yaml", ".jsonl")


def test_run_mapping_is_kept_unvalidated(tmp_path: Path) -> None:
    cfg = experiments.load_config(write_config(tmp_path, run={"a": 1}))
    assert cfg.run == {"a": 1}
    assert experiments.load_config(write_config(tmp_path)).run == {}


def test_run_must_be_a_mapping(tmp_path: Path) -> None:
    with pytest.raises(experiments.ConfigError, match="'run' must be a mapping"):
        experiments.load_config(write_config(tmp_path, run=[1]))


def test_runners_are_registered() -> None:
    from prefixadv.analysis import e1, hardened_eval, patterns

    assert experiments.RUNNERS["E1"] is e1.run_config
    assert experiments.RUNNERS["E4"] is patterns.run_config
    assert experiments.RUNNERS["E6"] is hardened_eval.run_config
    assert callable(experiments.RUNNERS["E5"])  # dispatches trace_match vs attacker
    # E2, E3 and E7: tests/test_adversarial_runner.py


def test_cli_reports_a_failed_subprocess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(config: experiments.Config) -> None:
        raise subprocess.CalledProcessError(3, ["prefixsim"])

    monkeypatch.setitem(experiments.RUNNERS, "E2", fail)
    code, out, err = run(capsys, str(write_config(tmp_path)), "--run")
    assert code == 1
    assert err.startswith("error:")
    assert out == ""


def _concurrency_table():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "concurrency_table_for_e1_config", REPO / "scripts" / "concurrency_table.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shipped_e1_config_runs_every_slice() -> None:
    ct = _concurrency_table()
    cfg = experiments.load_config(REPO / "experiments" / "configs" / "e1.yaml")
    assert [f.kind for f in cfg.figures] == ["saving_grid", "saving_vs_lru_grid"]
    assert [f.output for f in cfg.figures] == [
        Path("experiments/figures/e1_saving.pdf"),
        Path("experiments/figures/e1_saving_vs_lru.pdf"),
    ]
    run_ = cfg.run
    assert set(run_) == {"slices", "multiples", "read_trace", "read_lcp", "seed", "prefixsim"}
    assert run_["slices"] == [
        {"name": "traceA", "path": "data/bailian/qwen_traceA_blksz_16.jsonl", "requests": 4000},
        {"name": "traceB", "path": "data/bailian/qwen_traceB_blksz_16.jsonl", "requests": 4000},
        {"name": "thinking", "path": "data/bailian/qwen_thinking_blksz_16.jsonl",
         "requests": 3000},
        {"name": "coder", "path": "data/bailian/qwen_coder_blksz_16.jsonl", "requests": 3000},
        {"name": "freeinference", "path": "data/madsys/freeinference.lcp.zst", "requests": 2000},
        {"name": "chutes", "path": "data/madsys/chutes.lcp.zst", "requests": 2000},
    ]
    assert run_["multiples"] == [0.5, 1, 2, 4, 8]
    assert run_["read_trace"] == {"tick_seconds": ct.TICK_SECONDS, "intern": True,
                                  "ticks_per_token": ct.TICKS_PER_TOKEN, "base": ct.BASE}
    assert run_["read_lcp"] == {"tick_us": ct.TICK_US}
    assert run_["seed"] == 0
    assert run_["prefixsim"] == {"bin": "external/PrefixSim/_build/bin",
                                 "algos": ["lru", "fifo", "lfu", "random", "belady"]}
