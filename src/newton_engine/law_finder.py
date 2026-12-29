"""Empirical law discovery.

Candidate formulas are ranked by BIC, which rewards fit and penalises parameter count.
Every result is status 'fitted': a hypothesis to test on held-out data, not a proof.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SNAP_VALUES = np.array([-3, -2, -1.5, -1, -0.5, -1 / 3, 0, 1 / 3, 0.5, 2 / 3, 1, 1.5, 2, 3])
SNAP_TOL = 0.02

NOTE = (
    "Empirical fit. Lower BIC is better. Treat the best formula as a hypothesis: confirm it on "
    "held-out data and attack it with fuzz_logic or the critic before claiming a law."
)


def _snap(p: float) -> tuple[float, bool]:
    """Snap an exponent to a simple rational if it is very close to one."""
    nearest = float(SNAP_VALUES[int(np.argmin(np.abs(SNAP_VALUES - p)))])
    if abs(nearest - p) <= SNAP_TOL:
        return nearest, True
    return float(p), False


def _bic(n: int, rss: float, scale: float, k: int) -> float:
    floor = max(1e-12 * scale, 1e-300)
    return n * math.log(max(rss, floor) / n) + k * math.log(n)


def _err(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message}


def _record(family: str, formula: str, params: dict[str, Any], y: np.ndarray,
            pred: np.ndarray, k: int, scale: float) -> dict[str, Any]:
    resid = y - pred
    rss = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / sst if sst > 0 else (1.0 if rss <= 1e-24 else 0.0)
    max_err = float(np.max(np.abs(resid)))
    return {
        "family": family,
        "formula": formula,
        "params": params,
        "parameter_count": k,
        "r2": r2,
        "rss": rss,
        "bic": _bic(len(y), rss, scale, k),
        "max_abs_error": max_err,
        "exact_fit": bool(max_err <= 1e-9 * max(1.0, float(np.max(np.abs(y))))),
    }


def _finalize(cands: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    cands.sort(key=lambda c: c["bic"])
    return {"status": "fitted", "best": cands[0], "candidates": cands[:top_k], "note": NOTE}


def discover_law(x_values: list[float], y_values: list[float], top_k: int = 5) -> dict[str, Any]:
    """Fit y = f(x) with several families and rank them by BIC."""
    try:
        x = np.asarray(x_values, dtype=float)
        y = np.asarray(y_values, dtype=float)
        if x.ndim != 1 or x.shape != y.shape:
            return _err("x_values and y_values must be equal-length 1D lists")
        if len(x) < 3:
            return _err("need at least 3 observations")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            return _err("values must be finite")

        n = len(x)
        scale = float(np.sum(y ** 2)) or 1.0
        cands: list[dict[str, Any]] = []

        c0 = float(y.mean())
        cands.append(_record("constant", f"y = {c0:.6g}", {"c": c0}, y, np.full(n, c0), 1, scale))

        slope, intercept = np.polyfit(x, y, 1)
        cands.append(_record(
            "linear", f"y = {slope:.6g}*x {intercept:+.6g}",
            {"slope": float(slope), "intercept": float(intercept)},
            y, slope * x + intercept, 2, scale,
        ))

        a2, b2, c2 = np.polyfit(x, y, 2)
        cands.append(_record(
            "quadratic", f"y = {a2:.6g}*x^2 {b2:+.6g}*x {c2:+.6g}",
            {"a": float(a2), "b": float(b2), "c": float(c2)},
            y, a2 * x ** 2 + b2 * x + c2, 3, scale,
        ))

        if np.all(x > 0) and np.all(y > 0):
            A = np.column_stack([np.ones(n), np.log(x)])
            coef = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
            p, snapped = _snap(float(coef[1]))
            a = float(np.exp(np.mean(np.log(y) - p * np.log(x))))
            cands.append(_record(
                "power", f"y = {a:.6g} * x^{p:.6g}",
                {"coefficient": a, "exponent": p, "exponent_raw": float(coef[1]), "snapped": snapped},
                y, a * x ** p, 2, scale,
            ))

        if np.all(y > 0):
            A = np.column_stack([np.ones(n), x])
            coef = np.linalg.lstsq(A, np.log(y), rcond=None)[0]
            a, b = float(np.exp(coef[0])), float(coef[1])
            cands.append(_record(
                "exponential", f"y = {a:.6g} * exp({b:.6g}*x)",
                {"coefficient": a, "rate": b},
                y, a * np.exp(b * x), 2, scale,
            ))

        return _finalize(cands, top_k)
    except Exception as exc:  # noqa: BLE001
        return _err(f"law discovery failed: {exc}")


def discover_law_nd(features: dict[str, list[float]], target: list[float], top_k: int = 5) -> dict[str, Any]:
    """Fit target = f(features) with linear and multiplicative power-law models."""
    try:
        if not isinstance(features, dict) or not features:
            return _err("features must be a non-empty object of name -> list of numbers")
        names = list(features.keys())
        cols = [np.asarray(features[k], dtype=float) for k in names]
        y = np.asarray(target, dtype=float)
        if y.ndim != 1 or any(c.ndim != 1 or len(c) != len(y) for c in cols):
            return _err("all feature lists and the target must be 1D and of equal length")
        n, m = len(y), len(names)
        if n <= m + 1:
            return _err(f"need more than {m + 1} observations for {m} features")
        if not (np.all(np.isfinite(y)) and all(np.all(np.isfinite(c)) for c in cols)):
            return _err("values must be finite")

        X = np.column_stack(cols)
        scale = float(np.sum(y ** 2)) or 1.0
        cands: list[dict[str, Any]] = []

        A = np.column_stack([np.ones(n), X])
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        linear_formula = f"y = {coef[0]:.6g} " + " ".join(
            f"{w:+.6g}*{nm}" for w, nm in zip(coef[1:], names))
        cands.append(_record(
            "linear", linear_formula,
            {"intercept": float(coef[0]), "weights": {nm: float(w) for nm, w in zip(names, coef[1:])}},
            y, A @ coef, m + 1, scale,
        ))

        if np.all(X > 0) and np.all(y > 0):
            L = np.log(X)
            ly = np.log(y)
            A2 = np.column_stack([np.ones(n), L])
            coef2 = np.linalg.lstsq(A2, ly, rcond=None)[0]
            exps: dict[str, float] = {}
            raw: dict[str, float] = {}
            for nm, p in zip(names, coef2[1:]):
                exps[nm], _ = _snap(float(p))
                raw[nm] = float(p)
            exp_vec = np.array([exps[nm] for nm in names])
            c = math.exp(float(np.mean(ly - L @ exp_vec)))
            pred = c * np.prod(X ** exp_vec, axis=1)
            formula = f"y = {c:.6g} * " + " * ".join(f"{nm}^{exps[nm]:.6g}" for nm in names)
            cands.append(_record(
                "power_law", formula,
                {"coefficient": c, "exponents": exps, "exponents_raw": raw},
                y, pred, m + 1, scale,
            ))

        return _finalize(cands, top_k)
    except Exception as exc:  # noqa: BLE001
        return _err(f"law discovery failed: {exc}")
