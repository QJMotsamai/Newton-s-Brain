"""Formula discovery: systematic search plus testing of proposed formulas.

Two entry points:

- search_formulas: enumerates formulas bottom-up from your features and a few constants.
  Duplicate formulas (same values on the data) and unit-inconsistent terms are pruned.
  Each formula gets a free scale and offset, is checked on held-out rows, and is ranked by BIC.
- evaluate_candidate_formulas: you (or an LLM) propose formulas as text. The engine checks
  them for syntax, units, data-domain errors, and held-out fit, then probes the domain.

Limits: the search only combines the features and constants you pass in. It cannot invent a
new variable. Propose one, add its data as a feature, and run the search again.
"""

from __future__ import annotations

import hashlib
import itertools
import time
from typing import Any, Optional

import numpy as np

from .hypothesis_tree import get_default_ledger
from .law_finder import _bic
from .math_verifier import (
    BASE_UNITS,
    DimensionMismatch,
    _eval_dim_ast,
    _format_dim,
    _parse_dim_spec,
    _same_dim,
)
from .safety import SAFE_FUNCS, compile_safe, eval_safe, parse_python_expr

ZERO = (0.0,) * len(BASE_UNITS)
CONSTANTS = {"1": 1.0, "2": 2.0, "3": 3.0, "0.5": 0.5}
R2_THRESHOLD = 0.99
MAX_FEATURES = 6
_PROBE_GRID = (0.0, 1.0, -1.0, 2.0, 0.5, 1e-6, 1e6, -1e3)

NUMPY_FUNCS: dict[str, Any] = {
    "abs": np.abs, "min": np.minimum, "max": np.maximum,
    "sqrt": np.sqrt, "exp": np.exp, "log": np.log,
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "floor": np.floor, "ceil": np.ceil,
}

NOTE = (
    "Search covers only the features and constants supplied. A surviving formula is a hypothesis: "
    "check it on new data, and check its domain, before claiming a law."
)


class _Budget(Exception):
    """Raised internally when the node or time budget is exhausted."""


def _err(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message}


def _add_dims(a: tuple, b: tuple) -> tuple:
    return tuple(x + y for x, y in zip(a, b))


def _scale_dims(a: tuple, k: float) -> tuple:
    return tuple(x * k for x in a)


def _validate_names(features: Any) -> list[str]:
    if not isinstance(features, dict) or not features:
        raise ValueError("features must be a non-empty object of name -> list of numbers")
    if len(features) > MAX_FEATURES:
        raise ValueError(f"at most {MAX_FEATURES} features are supported")
    for nm in features:
        if not isinstance(nm, str) or not nm.isidentifier() or nm in SAFE_FUNCS or nm in ("True", "False"):
            raise ValueError(f"invalid feature name '{nm}'")
    return list(features)


def _arrays(features: dict, names: list[str], target: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
    X = {nm: np.asarray(features[nm], dtype=float) for nm in names}
    y = np.asarray(target, dtype=float)
    if y.ndim != 1:
        raise ValueError("target must be a 1D list of numbers")
    for nm in names:
        if X[nm].shape != y.shape:
            raise ValueError("all feature lists and the target must have equal length")
    if len(y) < 8:
        raise ValueError("need at least 8 observations (rows)")
    if not (np.all(np.isfinite(y)) and all(np.all(np.isfinite(X[nm])) for nm in names)):
        raise ValueError("values must be finite")
    return X, y


def _unit_env(names: list[str], units: Optional[dict], target_units: Optional[str]):
    if units is None and target_units is None:
        return None, None
    if units is None or target_units is None:
        raise ValueError("units and target_units must be given together")
    missing = [nm for nm in names if nm not in units]
    if missing:
        raise ValueError(f"missing units for: {missing}")
    return {nm: _parse_dim_spec(units[nm]) for nm in names}, _parse_dim_spec(target_units)


def _split(n: int, holdout_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic train/validation split (seeded, so results are reproducible)."""
    idx = np.random.default_rng(0).permutation(n)
    n_val = min(max(3, int(round(n * holdout_frac))), n - 3)
    return idx[n_val:], idx[:n_val]


def _affine(v: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    vm, ym = float(v.mean()), float(y.mean())
    var = float(np.sum((v - vm) ** 2))
    if var <= 1e-300:
        return 0.0, ym
    a = float(np.sum((v - vm) * (y - ym)) / var)
    return a, ym - a * vm


def _evaluate_vector(v: np.ndarray, y: np.ndarray, tr: np.ndarray, va: np.ndarray) -> Optional[dict[str, float]]:
    """Fit y ~ a*v + b on training rows and score on all rows and on validation rows."""
    a, b = _affine(v[tr], y[tr])
    pred = a * v + b
    if not np.all(np.isfinite(pred)):
        return None
    resid = y - pred
    scale = float(np.sum(y ** 2)) or 1.0
    rss = float(np.sum(resid ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / sst if sst > 0 else (1.0 if rss <= 1e-24 * scale else 0.0)
    yv, rv = y[va], resid[va]
    sst_v = float(np.sum((yv - yv.mean()) ** 2))
    rss_v = float(np.sum(rv ** 2))
    val_r2 = 1.0 - rss_v / sst_v if sst_v > 0 else (1.0 if rss_v <= 1e-24 * scale else 0.0)
    return {
        "scale": a,
        "offset": b,
        "r2": r2,
        "validation_r2": val_r2,
        "bic": _bic(len(y), rss, scale, 2),
        "max_abs_error": float(np.max(np.abs(resid))),
    }


def _pretty(expr: str, names: list[str]) -> str:
    """Simplify the expression for display with SymPy. Falls back to the raw text."""
    try:
        from sympy import Symbol
        from sympy.parsing.sympy_parser import parse_expr

        return str(parse_expr(expr, local_dict={n: Symbol(n) for n in names}))
    except Exception:  # noqa: BLE001
        return expr


def _formula_text(a: float, b: float, pretty: str, y: np.ndarray) -> str:
    body = f"({pretty})" if abs(a - 1.0) < 1e-9 else f"{a:.6g}*({pretty})"
    if abs(b) > 1e-9 * max(1.0, float(np.max(np.abs(y)))):
        body += f" {b:+.6g}"
    return f"y = {body}"


def _probe_domain(expr: str, names: list[str]) -> tuple[Optional[float], list[dict[str, float]]]:
    """Evaluate the formula on a grid of edge inputs (0, +-1, tiny, huge, negative).

    Returns the fraction of probe points where the result is undefined (NaN or infinite),
    plus a few examples. This shows where the formula's domain ends. It is not a proof.
    """
    try:
        code = compile_safe(parse_python_expr(expr, names))
        k = len(names)
        if len(_PROBE_GRID) ** k <= 4096:
            combos = np.array(list(itertools.product(_PROBE_GRID, repeat=k)), dtype=float)
        else:
            combos = np.random.default_rng(0).choice(np.array(_PROBE_GRID), size=(4096, k))
        env = {nm: combos[:, i] for i, nm in enumerate(names)}
        with np.errstate(all="ignore"):
            vals = np.broadcast_to(np.asarray(eval_safe(code, env, NUMPY_FUNCS), dtype=float), (len(combos),))
        bad = ~np.isfinite(vals)
        examples = [{nm: float(combos[i, j]) for j, nm in enumerate(names)} for i in np.flatnonzero(bad)[:3]]
        return float(bad.mean()), examples
    except Exception:  # noqa: BLE001
        return None, []


def _test_one(cand: str, names: list[str], X: dict, y: np.ndarray, env, tdims, tr, va) -> dict[str, Any]:
    out: dict[str, Any] = {"candidate": cand}
    try:
        tree = parse_python_expr(cand, names)
    except Exception as exc:  # noqa: BLE001
        return {**out, "status": "error", "reason": f"invalid expression: {exc}"}

    if env is not None:
        try:
            dims = _eval_dim_ast(tree.body, env)
        except DimensionMismatch as exc:
            return {**out, "status": "falsified", "reason": f"unit mismatch: {exc}"}
        except ValueError as exc:
            return {**out, "status": "error", "reason": f"cannot check units: {exc}"}
        if not _same_dim(dims, tdims):
            return {**out, "status": "falsified",
                    "reason": f"units [{_format_dim(dims)}] do not match target [{_format_dim(tdims)}]"}

    try:
        with np.errstate(all="ignore"):
            raw = eval_safe(compile_safe(tree), X, NUMPY_FUNCS)
        vals = np.broadcast_to(np.asarray(raw, dtype=float), y.shape)
    except Exception as exc:  # noqa: BLE001
        return {**out, "status": "error", "reason": f"evaluation failed: {exc}"}

    bad = int(np.sum(~np.isfinite(vals)))
    if bad:
        return {**out, "status": "falsified",
                "reason": f"undefined on {bad} of {len(y)} data rows (division by zero, or log/sqrt of an invalid value)"}

    res = _evaluate_vector(vals, y, tr, va)
    if res is None:
        return {**out, "status": "error", "reason": "fitted values are not finite"}

    pretty = _pretty(cand, names)
    fail_frac, examples = _probe_domain(cand, names)
    out.update({
        "expression": pretty,
        "formula": _formula_text(res["scale"], res["offset"], pretty, y),
        "scale": res["scale"],
        "offset": res["offset"],
        "fit_r2": res["r2"],
        "validation_r2": res["validation_r2"],
        "domain_failure_fraction": fail_frac,
        "domain_failure_examples": examples,
    })
    if res["validation_r2"] >= R2_THRESHOLD:
        return {**out, "status": "survived_testing",
                "reason": f"fits held-out rows (validation R² = {res['validation_r2']:.6f})"}
    return {**out, "status": "falsified",
            "reason": f"fails held-out rows (validation R² = {res['validation_r2']:.4f}, need >= {R2_THRESHOLD})"}


def evaluate_candidate_formulas(
    candidates: list[str],
    features: dict,
    target: list[float],
    units: Optional[dict] = None,
    target_units: Optional[str] = None,
    holdout_frac: float = 0.3,
    log_to_ledger: bool = False,
) -> dict[str, Any]:
    """Test proposed formulas against data. Each result is survived_testing, falsified, or error.

    candidates: formula strings using the feature names, e.g. "m1*m2/r**2".
    units: feature name -> unit string (e.g. {"m1": "M", "r": "L"}), with target_units for the target.
    """
    try:
        if not isinstance(candidates, list) or not candidates:
            return _err("candidates must be a non-empty list of formula strings")
        names = _validate_names(features)
        X, y = _arrays(features, names, target)
        env, tdims = _unit_env(names, units, target_units)
        tr, va = _split(len(y), holdout_frac)
        results = [_test_one(str(c), names, X, y, env, tdims, tr, va) for c in candidates[:50]]
        if log_to_ledger:
            _log_results(results)
        counts = {s: sum(1 for r in results if r["status"] == s)
                  for s in ("survived_testing", "falsified", "error")}
        return {"status": "tested", "counts": counts, "results": results, "note": NOTE}
    except ValueError as exc:
        return _err(str(exc))
    except Exception as exc:  # noqa: BLE001
        return _err(f"evaluation failed: {exc}")


def search_formulas(
    features: dict,
    target: list[float],
    units: Optional[dict] = None,
    target_units: Optional[str] = None,
    max_size: int = 5,
    top_k: int = 5,
    holdout_frac: float = 0.3,
    time_limit: float = 30.0,
    max_nodes: int = 200000,
    log_to_ledger: bool = False,
) -> dict[str, Any]:
    """Enumerate formulas up to `max_size` nodes and rank the ones that generalise by BIC.

    Size counts nodes, so m1*m2/r**2 has size 7. Sizes above 5 get slow quickly; raise
    time_limit if the result is marked truncated.
    """
    t0 = time.monotonic()
    try:
        if not isinstance(max_size, int) or not 1 <= max_size <= 7:
            return _err("max_size must be an integer from 1 to 7")
        names = _validate_names(features)
        X, y = _arrays(features, names, target)
        env, tdims = _unit_env(names, units, target_units)
        tr, va = _split(len(y), holdout_frac)

        seen: set = set()
        by_size: dict[int, list] = {}
        scored: list[tuple] = []  # (bic, expr, scale, offset, r2, validation_r2)
        total = 0
        truncated = False

        def budget() -> None:
            if total >= max_nodes or time.monotonic() - t0 > time_limit:
                raise _Budget()

        def add(bucket: list, expr: str, vals: np.ndarray, dims: tuple) -> None:
            nonlocal total
            if not np.all(np.isfinite(vals)):
                return
            key = (
                hashlib.blake2b((np.round(vals, 9) + 0.0).tobytes(), digest_size=16).digest(),
                tuple(round(d, 6) for d in dims),
            )
            if key in seen:
                return
            seen.add(key)
            bucket.append((expr, vals, dims))
            total += 1
            if tdims is None or _same_dim(dims, tdims):
                res = _evaluate_vector(vals, y, tr, va)
                if res is not None:
                    scored.append((res["bic"], expr, res["scale"], res["offset"], res["r2"], res["validation_r2"]))

        by_size[1] = []
        for nm in names:
            add(by_size[1], nm, X[nm], env[nm] if env else ZERO)
        for ce, cv in CONSTANTS.items():
            add(by_size[1], ce, np.full(len(y), cv), ZERO)

        try:
            for s in range(2, max_size + 1):
                bucket: list = []
                by_size[s] = bucket
                for expr, vals, dims in by_size[s - 1]:
                    budget()
                    for fname, fn in (("sqrt", np.sqrt), ("log", np.log), ("exp", np.exp)):
                        if fname == "sqrt":
                            nd = _scale_dims(dims, 0.5)
                        elif _same_dim(dims, ZERO):
                            nd = ZERO
                        else:
                            continue
                        with np.errstate(all="ignore"):
                            add(bucket, f"{fname}({expr})", fn(vals), nd)
                for sa in range(1, s - 1):
                    sb = s - 1 - sa
                    for ea, va_, da in by_size[sa]:
                        for eb, vb, db in by_size[sb]:
                            budget()
                            with np.errstate(all="ignore"):
                                if _same_dim(da, db):
                                    add(bucket, f"({ea}) + ({eb})", va_ + vb, da)
                                    add(bucket, f"({ea}) - ({eb})", va_ - vb, da)
                                add(bucket, f"({ea}) * ({eb})", va_ * vb, _add_dims(da, db))
                                add(bucket, f"({ea}) / ({eb})", va_ / vb, _add_dims(da, _scale_dims(db, -1)))
                                if eb in CONSTANTS:
                                    p = CONSTANTS[eb]
                                    add(bucket, f"({ea})**({eb})", va_ ** p, _scale_dims(da, p))
        except _Budget:
            truncated = True

        generalising = sorted(
            (s for s in scored if s[4] >= R2_THRESHOLD and s[5] >= R2_THRESHOLD), key=lambda s: s[0]
        )
        results = []
        for bic, expr, a, b, r2, vr2 in generalising[:top_k]:
            pretty = _pretty(expr, names)
            fail_frac, examples = _probe_domain(expr, names)
            results.append({
                "expression": pretty,
                "formula": _formula_text(a, b, pretty, y),
                "scale": a,
                "offset": b,
                "fit_r2": r2,
                "validation_r2": vr2,
                "bic": bic,
                "domain_failure_fraction": fail_frac,
                "domain_failure_examples": examples,
            })

        out: dict[str, Any] = {
            "status": "fitted" if results else "no_generalizing_formula",
            "best": results[0] if results else None,
            "candidates": results,
            "searched": total,
            "truncated": truncated,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "note": NOTE,
        }
        if not results:
            rejected = sorted(scored, key=lambda s: s[0])[:3]
            out["best_training_fits_rejected"] = [
                {"expression": _pretty(expr, names), "bic": bic, "fit_r2": r2, "validation_r2": vr2}
                for bic, expr, _a, _b, r2, vr2 in rejected
            ]
            out["explanation"] = (
                "No formula in the searched space reproduces the held-out rows. The fits above look good "
                "on training rows but fail validation, which is typical of overfitting."
            )
        if log_to_ledger and results:
            _log_results([{"status": "survived_testing", "expression": r["expression"], "formula": r["formula"],
                           "reason": f"fits held-out rows (validation R² = {r['validation_r2']:.6f})"}
                          for r in results])
        return out
    except ValueError as exc:
        return _err(str(exc))
    except Exception as exc:  # noqa: BLE001
        return _err(f"search failed: {exc}")


def _log_results(results: list[dict[str, Any]]) -> None:
    """Record surviving and falsified formulas in the ledger. Failures are kept."""
    ledger = get_default_ledger()
    for r in results:
        if r.get("status") not in ("survived_testing", "falsified"):
            continue
        logged = ledger.log_hypothesis(
            title=f"formula: {r.get('expression', r.get('candidate'))}",
            claim=r.get("formula", r.get("candidate", "")),
            assumptions_questioned=["the sampled data represent the stated domain", "no hidden variables"],
            risky_predictions=["predicts held-out rows with the stated validation R²"],
        )
        if logged.get("status") == "logged":
            ledger.update_hypothesis(logged["id"], r["status"], r.get("reason", ""))
