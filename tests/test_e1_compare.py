"""Tests for scripts/e1_compare_plots.py: pairing our rows with PrefixSim's to get the gaps."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "e1_compare_plots.py"
_spec = importlib.util.spec_from_file_location("e1_compare_plots", _PATH)
cmp = importlib.util.module_from_spec(_spec)
sys.modules["e1_compare_plots"] = cmp
_spec.loader.exec_module(cmp)


def row(trace, policy, cap, saving):
    return {"trace": trace, "policy": policy, "capacity": cap, "compute_saving": saving}


def test_gap_is_ours_minus_prefixsim():
    rows = [row("t", "lru (stand-in)", 10, 0.50), row("t", "lru (PrefixSim)", 10, 0.40)]
    assert cmp.slice_gaps(rows) == {("t", "lru", 10): pytest.approx(0.10)}


def test_rows_without_a_partner_are_ignored():
    rows = [row("t", "lru (stand-in)", 10, 0.5), row("t", "fifo (PrefixSim)", 10, 0.4)]
    assert cmp.slice_gaps(rows) == {}


def test_real_policies_pair_the_same_way_as_stand_ins():
    rows = [row("t", "fifo (ours)", 7, 0.30), row("t", "fifo (PrefixSim)", 7, 0.35)]
    assert cmp.slice_gaps(rows) == {("t", "fifo", 7): pytest.approx(-0.05)}


def test_grid_rows_group_by_trace_and_policy_sorted_by_capacity():
    rows = [row("t", "lru (PrefixSim)", 20, 0.6), row("t", "lru (PrefixSim)", 10, 0.5)]
    series = cmp.series_by_policy(rows, "t")
    assert series["lru"] == [(10, 0.5), (20, 0.6)]
