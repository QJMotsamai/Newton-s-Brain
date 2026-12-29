"""Hypothesis-tree views, ledger logging from discovery, and invariant discovery."""

import numpy as np
import pytest

from newton_engine import discovery
from newton_engine.discovery import evaluate_candidate_formulas
from newton_engine.hypothesis_tree import HypothesisLedger
from newton_engine.invariants import check_invariants, discover_linear_invariants


@pytest.fixture
def temp_ledger(tmp_path, monkeypatch):
    ledger = HypothesisLedger(tmp_path / "ledger.json")
    monkeypatch.setattr(discovery, "get_default_ledger", lambda: ledger)
    return ledger


# ---------- discovery -> ledger ----------

def test_discovery_results_reach_ledger(temp_ledger):
    x = [float(v) for v in range(1, 11)]
    y = [3 * v + 2 for v in x]
    res = evaluate_candidate_formulas(["x", "x**2"], {"x": x}, y, log_to_ledger=True)
    assert res["status"] == "tested", res
    items = temp_ledger.get_ledger()["hypotheses"]
    assert sorted(h["status"] for h in items) == ["falsified", "survived_testing"]
    assert all(h["history"][-1]["to"] == h["status"] for h in items)
    paths = temp_ledger.surviving_paths()["paths"]
    assert len(paths) == 1 and paths[0][-1]["status"] == "survived_testing"


# ---------- hypothesis tree ----------

def test_tree_nests_children_and_lists_rivals(tmp_path):
    ledger = HypothesisLedger(tmp_path / "t.json")
    root = ledger.log_hypothesis("root", "energy is conserved", [], [])["id"]
    a = ledger.log_hypothesis("a", "E = k*x**2", [], [], parent_id=root)["id"]
    b = ledger.log_hypothesis("b", "E = k*|x|", [], [], parent_id=root)["id"]
    roots = ledger.get_tree()["roots"]
    assert len(roots) == 1 and {c["id"] for c in roots[0]["children"]} == {a, b}
    assert [h["id"] for h in ledger.competing(a)["rivals"]] == [b]


def test_surviving_path_keeps_falsified_ancestor(tmp_path):
    ledger = HypothesisLedger(tmp_path / "t.json")
    root = ledger.log_hypothesis("root", "c", [], [])["id"]
    mid = ledger.log_hypothesis("mid", "c2", [], [], parent_id=root)["id"]
    leaf = ledger.log_hypothesis("leaf", "c3", [], [], parent_id=mid)["id"]
    ledger.update_hypothesis(root, "falsified", "bad premise")
    ledger.update_hypothesis(leaf, "survived_testing", "held-out data")
    paths = ledger.surviving_paths()["paths"]
    assert len(paths) == 1
    assert [step["title"] for step in paths[0]] == ["root", "mid", "leaf"]
    assert paths[0][0]["status"] == "falsified"


def test_ledger_rejects_unknown_parent(tmp_path):
    ledger = HypothesisLedger(tmp_path / "t.json")
    assert ledger.log_hypothesis("x", "y", [], [], parent_id="nope")["status"] == "error"


# ---------- invariant discovery ----------

def test_oscillator_invariant_found():
    t = np.linspace(0, 10, 60)
    traj = {"x": np.cos(t).tolist(), "v": (-np.sin(t)).tolist()}
    r = discover_linear_invariants(traj, max_terms=2)
    assert r["status"] == "found"
    top = r["invariants"][0]
    assert set(top["terms"]) == {"x**2", "v**2"}
    assert abs(top["constant_value"] - 1.0) < 1e-6


def test_projectile_energy_invariant_found():
    g, vx0, vy0 = 9.81, 3.0, 7.0
    tt = np.linspace(0, 1.2, 50)
    traj = {"vx": [vx0] * 50, "vy": (vy0 - g * tt).tolist(), "y": (vy0 * tt - 0.5 * g * tt ** 2).tolist()}
    r = discover_linear_invariants(traj, max_terms=3)
    assert r["constant_variables"] == ["vx"]
    assert r["status"] == "found"
    top = r["invariants"][0]
    assert set(top["terms"]) == {"vy**2", "y"}
    # vy**2/(2g) + y is constant, equal to vy0**2/(2g)
    assert abs(top["terms"]["vy**2"] - 1 / (2 * g)) < 1e-6
    assert abs(top["constant_value"] - vy0 ** 2 / (2 * g)) < 1e-6


def test_check_invariants_accepts_energy_and_rejects_position():
    g, vx0, vy0 = 9.81, 3.0, 7.0
    tt = np.linspace(0, 1.2, 50)
    traj = {"vx": [vx0] * 50, "vy": (vy0 - g * tt).tolist(), "y": (vy0 * tt - 0.5 * g * tt ** 2).tolist()}
    r = check_invariants(traj, ["0.5*vy**2 + 9.81*y", "y"])
    by = {c["candidate"]: c["status"] for c in r["results"]}
    assert by["0.5*vy**2 + 9.81*y"] == "conserved"
    assert by["y"] == "not_conserved"


def test_check_invariants_reports_bad_input():
    assert check_invariants({"x": [1, 2], "v": [1, 2, 3]}, ["x"])["status"] == "error"
