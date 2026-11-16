"""The shared signatures of plan §3.2 exist and import. Delete a check once its real tests land."""

import inspect

from prefixadv import model, simulator, timing
from prefixadv.adversary import base as adversary_base
from prefixadv.adversary import objective
from prefixadv.opt import opt_cost
from prefixadv.policies import base as policy_base


def test_model_types_exist() -> None:
    for name in ("TimedRequest", "CostModel", "Universe", "Instance"):
        assert inspect.isclass(getattr(model, name))


def test_timing_functions_exist() -> None:
    for name in ("sequential", "with_durations", "pinned_sets", "fits"):
        assert callable(getattr(timing, name))


def test_policy_protocol_has_every_hook() -> None:
    hooks = ("reset", "on_start", "on_admit", "choose_victim", "on_evict", "on_end", "clone")
    for hook in hooks:
        assert hasattr(policy_base.Policy, hook)


def test_entry_points_exist() -> None:
    assert callable(simulator.simulate)
    assert callable(opt_cost)
    assert callable(objective.ratio)
    assert hasattr(adversary_base.Adversary, "search")


def test_plain_dataclasses_construct() -> None:
    req = model.TimedRequest(blocks=(1, 2), start=0, end=1)
    assert req.blocks == (1, 2)
    assert simulator.SimResult(0, 0, 0, 0, 0).per_request_cost == []
