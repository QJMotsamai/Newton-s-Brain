import pytest

from newton_engine.critic import generate_falsification_checklist
from newton_engine.hypothesis_tree import HypothesisLedger
from newton_engine.law_finder import discover_law, discover_law_nd
from newton_engine.logic_checker import check_logic, fuzz_logic
from newton_engine.math_verifier import check_dimensions, verify_math
from newton_engine.safety import check_text
from newton_engine.sim_sandbox import run_simulation
from newton_engine.universal_adapter import dispatch_tool, get_openai_tools


# ---------- exact math ----------

def test_equivalent_expressions():
    r = verify_math("equivalent", "(x+1)**2", target="x**2+2*x+1")
    assert r["status"] == "verified" and r["is_equivalent"] is True


def test_non_equivalent_expressions():
    r = verify_math("equivalent", "x**2", target="x**3")
    assert r["is_equivalent"] is False


def test_solve_quadratic():
    r = verify_math("solve", "x**2 - 4")
    assert sorted(r["solutions"]) == ["-2", "2"]


def test_attribute_access_rejected():
    r = verify_math("simplify", "x.__class__")
    assert r["status"] == "error"


def test_text_guard_blocks_dunder_and_quotes():
    with pytest.raises(ValueError):
        check_text("__import__('os')")
    with pytest.raises(ValueError):
        check_text("'a'")


# ---------- dimensional analysis ----------

def test_newton_second_law_consistent():
    r = check_dimensions({"F": "M*L*T^-2", "m": "M", "a": "L*T^-2"}, "F = m * a")
    assert r["status"] == "consistent"


def test_gravity_consistent():
    r = check_dimensions(
        {"F": "M*L*T^-2", "G": "M^-1*L^3*T^-2", "m1": "M", "m2": "M", "r": "L"},
        "F = G * m1 * m2 / r**2",
    )
    assert r["dimensionally_consistent"] is True


def test_adding_mass_to_speed_falsified():
    r = check_dimensions({"m": "M", "v": "L*T^-1"}, "m = m + v")
    assert r["status"] == "falsified"


def test_unknown_variable_is_error_not_falsified():
    r = check_dimensions({"m": "M"}, "m = q")
    assert r["status"] == "error"


# ---------- logic: Z3 ----------

def test_z3_proves_simple_implication():
    r = check_logic({"x": "int"}, ["x > 5"], "x > 2")
    assert r["status"] == "verified"


def test_z3_finds_real_counterexample():
    r = check_logic({"x": "real"}, [], "x * x >= x")
    assert r["status"] == "falsified"
    assert "counterexample" in r


def test_z3_flags_vacuous_premises():
    r = check_logic({"x": "int"}, ["x > 1", "x < 0"], "x == 99")
    assert r["status"] == "vacuous"


# ---------- logic: fuzzing ----------

def test_fuzz_finds_counterexample():
    r = fuzz_logic({"x": "float"}, ["x > 0"], "x**2 >= x")
    assert r["status"] == "falsified"
    assert r["counterexample"]["x"] > 0


def test_fuzz_survives_true_claim():
    r = fuzz_logic({"x": "int"}, ["x > 0"], "x*x >= x")
    assert r["status"] == "survived_fuzzing"
    assert r["tested"] > 0


def test_fuzz_never_hangs_on_huge_power():
    r = fuzz_logic({"x": "int"}, ["x > 0"], "x**(x**x) > 0", trials=50)
    assert r["status"] in {"survived_fuzzing", "inconclusive", "falsified"}


def test_fuzz_rejects_unknown_function():
    r = fuzz_logic({"x": "int"}, [], "gamma(x) > 0")
    assert r["status"] == "error"


# ---------- law discovery ----------

def test_1d_power_law_recovers_inverse_square():
    x = [1, 2, 3, 4]
    y = [100, 25, 100 / 9, 6.25]
    r = discover_law(x, y)
    best = r["best"]
    assert best["family"] == "power"
    assert best["params"]["exponent"] == -2
    assert best["max_abs_error"] < 1e-6  # 100/9 is rounded in the data, so the fit is near-exact, not exact


def test_nd_law_recovers_newton_gravity_shape():
    features = {"m1": [1, 2, 3, 4, 5], "m2": [2, 3, 1, 5, 2], "r": [1, 2, 1, 2, 3]}
    target = [2, 1.5, 3, 5, 10 / 9]  # m1*m2/r^2 exactly
    r = discover_law_nd(features, target)
    best = r["best"]
    assert best["family"] == "power_law"
    assert best["params"]["exponents"] == {"m1": 1, "m2": 1, "r": -2}
    assert best["exact_fit"] is True


def test_nd_law_rejects_too_few_points():
    r = discover_law_nd({"a": [1, 2], "b": [3, 4]}, [1, 2])
    assert r["status"] == "error"


# ---------- simulation ----------

def test_simulation_runs():
    r = run_simulation("print(sum(range(101)))")
    assert r["status"] == "completed"
    assert r["stdout"].strip() == "5050"


def test_simulation_blocks_os_import():
    r = run_simulation("import os\nprint(os.getcwd())")
    assert r["status"] == "rejected"


def test_simulation_timeout():
    r = run_simulation("while True:\n    pass", timeout_seconds=1)
    assert r["status"] in {"timeout", "error"}


# ---------- critic and ledger ----------

def test_critic_checklist_contains_domain_items():
    r = generate_falsification_checklist("F = m*v", domain="physics", assumptions=["m is constant"])
    assert r["status"] == "ok"
    assert any("check_dimensions" in item for item in r["checklist"])
    assert any("m is constant" in item for item in r["checklist"])


def test_ledger_keeps_falsified_entries(tmp_path):
    ledger = HypothesisLedger(tmp_path / "ledger.json")
    logged = ledger.log_hypothesis("H1", "x is always positive", ["x is real"], ["x**2 >= 0"])
    hid = logged["id"]
    ledger.update_hypothesis(hid, "falsified", "counterexample x=-1")
    data = HypothesisLedger(tmp_path / "ledger.json").get_ledger()
    assert data["count"] == 1
    assert data["hypotheses"][0]["status"] == "falsified"
    assert len(data["hypotheses"][0]["history"]) == 1


def test_ledger_rejects_bad_status(tmp_path):
    ledger = HypothesisLedger(tmp_path / "ledger.json")
    hid = ledger.log_hypothesis("H", "c", [], [])["id"]
    assert ledger.update_hypothesis(hid, "solved", "n")["status"] == "error"


# ---------- adapter ----------

def test_dispatch_unknown_tool():
    assert dispatch_tool("nope", {})["status"] == "error"


def test_dispatch_bad_json():
    assert dispatch_tool("verify_math", "{not json")["status"] == "error"


def test_openai_schema_lists_all_tools():
    names = {t["function"]["name"] for t in get_openai_tools()}
    assert {"verify_math", "check_dimensions", "check_logic", "fuzz_logic", "discover_law_nd"} <= names


# ---------- HTTP API auth ----------

def test_api_fails_closed_and_checks_key(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from newton_engine.api_server import app

    client = TestClient(app)
    body = {"operation": "simplify", "expression": "x+x"}

    monkeypatch.delenv("NEWTON_API_KEY", raising=False)
    assert client.get("/health").status_code == 200
    assert client.post("/verify_math", json=body).status_code == 503

    monkeypatch.setenv("NEWTON_API_KEY", "secret")
    assert client.post("/verify_math", json=body).status_code == 401
    ok = client.post("/verify_math", json=body, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200 and "result" in ok.json()


def test_api_simulation_disabled_by_default(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from newton_engine.api_server import app

    monkeypatch.setenv("NEWTON_API_KEY", "secret")
    monkeypatch.delenv("NEWTON_ENABLE_SIMULATION", raising=False)
    r = TestClient(app).post("/run_simulation", json={"code": "print(1)"}, headers={"X-API-Key": "secret"})
    assert r.status_code == 403


# ---------- CLI ----------

def test_cli_math_exit_code(capsys):
    from newton_engine.cli import main

    assert main(["math", "--op", "simplify", "--expr", "x+x"]) == 0
    out = capsys.readouterr().out
    assert '"status": "verified"' in out
    assert '"2*x"' in out

