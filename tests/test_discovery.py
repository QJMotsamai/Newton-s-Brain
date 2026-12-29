import numpy as np

from newton_engine.discovery import evaluate_candidate_formulas, search_formulas


def _gravity_data(n=14, seed=1, c=1.5):
    rng = np.random.default_rng(seed)
    m1 = rng.uniform(1, 5, n)
    m2 = rng.uniform(1, 5, n)
    r = rng.uniform(1, 5, n)
    return {"m1": list(m1), "m2": list(m2), "r": list(r)}, list(c * m1 * m2 / r ** 2)


def test_search_recovers_inverse_square_1d():
    x = list(range(1, 9))
    y = [100 / (v * v) for v in x]
    r = search_formulas({"x": x}, y, max_size=5)
    assert r["status"] == "fitted", r
    assert r["best"]["expression"] in ("x**(-2)", "1/x**2")
    assert abs(r["best"]["scale"] - 100) < 1e-6
    assert r["best"]["validation_r2"] >= 0.99


def test_search_finds_gravity_shape_without_units():
    features, target = _gravity_data()
    r = search_formulas(features, target, max_size=7, time_limit=120)
    assert r["status"] == "fitted", r
    assert r["best"]["expression"] == "m1*m2/r**2"
    assert abs(r["best"]["scale"] - 1.5) < 1e-6


def test_units_prune_search_and_find_gravity_shape():
    features, target = _gravity_data()
    r = search_formulas(features, target, units={"m1": "M", "m2": "M", "r": "L"},
                        target_units="M^2*L^-2", max_size=7, time_limit=120)
    assert r["status"] == "fitted", r
    assert r["best"]["expression"] == "m1*m2/r**2"
    assert r["truncated"] is False


def test_evaluate_rejects_unit_mismatches_and_accepts_correct_law():
    features, target = _gravity_data()
    r = evaluate_candidate_formulas(
        ["m1*m2/r**2", "m1*m2/r", "m1+r"],
        features,
        target,
        units={"m1": "M", "m2": "M", "r": "L"},
        target_units="M^2*L^-2",
    )
    statuses = [c["status"] for c in r["results"]]
    assert statuses == ["survived_testing", "falsified", "falsified"], r
    assert "do not match target" in r["results"][1]["reason"]
    assert "unit mismatch" in r["results"][2]["reason"]


def test_evaluate_falsifies_wrong_law_on_held_out_rows():
    x = list(range(1, 9))
    y = [100 / (v * v) for v in x]
    r = evaluate_candidate_formulas(["x**2"], {"x": x}, y)
    assert r["results"][0]["status"] == "falsified"
    assert "held-out" in r["results"][0]["reason"]


def test_evaluate_reports_domain_failures():
    x = list(range(1, 9))
    y = [3 / v for v in x]
    r = evaluate_candidate_formulas(["1/x"], {"x": x}, y)
    res = r["results"][0]
    assert res["status"] == "survived_testing"
    assert res["domain_failure_fraction"] > 0  # x = 0 is in the probe grid


def test_evaluate_flags_undefined_on_data():
    x = list(range(1, 9))
    y = [1.0] * 8
    r = evaluate_candidate_formulas(["log(x - 5)"], {"x": x}, y)
    assert r["results"][0]["status"] == "falsified"
    assert "undefined" in r["results"][0]["reason"]


def test_evaluate_rejects_unsafe_candidate():
    x = list(range(1, 9))
    r = evaluate_candidate_formulas(["__import__('os')"], {"x": x}, [1.0] * 8)
    assert r["results"][0]["status"] == "error"


def test_noise_does_not_produce_a_generalising_formula():
    rng = np.random.default_rng(7)
    x = list(rng.uniform(0, 1, 30))
    y = list(rng.normal(size=30))
    r = search_formulas({"x": x}, y, max_size=3)
    assert r["status"] == "no_generalizing_formula"


def test_too_few_rows_is_an_error():
    r = search_formulas({"x": [1, 2, 3]}, [1, 2, 3])
    assert r["status"] == "error"
