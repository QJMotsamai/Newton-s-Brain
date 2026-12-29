"""Invariant discovery along trajectories.

An invariant is a quantity that stays constant over time, such as energy in a frictionless system.

- check_invariants: test candidate expressions (you propose them) for constancy.
- discover_linear_invariants: search for linear combinations of basis terms (x, x**2, x*y, ...)
  that are constant over the trajectory. This is a singular-value test, so it is exact up to tol.

Limits: the search only combines the variables and products you supply. A trajectory from a
numerical integrator has small errors, so tol must be loose enough to allow for them.
"""

from __future__ import annotations

import itertools
from typing import Any, Optional

import numpy as np

from .discovery import NUMPY_FUNCS, _validate_names
from .safety import compile_safe, eval_safe, parse_python_expr


def _err(message: str) -> dict[str, Any]:
    return {"status": "error", "message": message}


def _trajectory(trajectory: Any) -> tuple[list[str], dict[str, np.ndarray]]:
    names = _validate_names(trajectory)
    arrays = {nm: np.asarray(trajectory[nm], dtype=float) for nm in names}
    lengths = {len(a) for a in arrays.values()}
    if len(lengths) != 1:
        raise ValueError("all trajectory series must have the same length")
    n = lengths.pop()
    if n < 4:
        raise ValueError("need at least 4 time points")
    if not all(np.all(np.isfinite(a)) for a in arrays.values()):
        raise ValueError("values must be finite")
    for nm in names:
        if arrays[nm].ndim != 1:
            raise ValueError(f"'{nm}' must be a 1D list over time")
    return names, arrays


def _drift(vals: np.ndarray) -> float:
    """Spread of the quantity over time, relative to its largest magnitude."""
    scale = float(np.max(np.abs(vals))) or 1.0
    return float((np.max(vals) - np.min(vals)) / scale)


def check_invariants(trajectory: dict[str, list[float]], candidates: list[str],
                     rel_tol: float = 1e-6) -> dict[str, Any]:
    """Check whether each candidate expression stays constant along the trajectory."""
    try:
        names, arrays = _trajectory(trajectory)
        if not isinstance(candidates, list) or not candidates:
            return _err("candidates must be a non-empty list of expression strings")
        results = []
        for cand in candidates[:50]:
            entry: dict[str, Any] = {"candidate": cand}
            try:
                tree = parse_python_expr(cand, names)
                with np.errstate(all="ignore"):
                    raw = eval_safe(compile_safe(tree), arrays, NUMPY_FUNCS)
                vals = np.broadcast_to(np.asarray(raw, dtype=float), (len(next(iter(arrays.values()))),))
            except Exception as exc:  # noqa: BLE001
                results.append({**entry, "status": "error", "reason": str(exc)})
                continue
            if not np.all(np.isfinite(vals)):
                results.append({**entry, "status": "falsified",
                                "reason": "undefined at some time points"})
                continue
            drift = _drift(vals)
            entry.update({"relative_drift": drift, "first_value": float(vals[0]), "last_value": float(vals[-1])})
            if drift <= rel_tol:
                results.append({**entry, "status": "conserved",
                                "reason": f"relative drift {drift:.3g} <= {rel_tol:g}"})
            else:
                results.append({**entry, "status": "not_conserved",
                                "reason": f"relative drift {drift:.3g} exceeds {rel_tol:g}"})
        return {"status": "checked", "results": results}
    except ValueError as exc:
        return _err(str(exc))
    except Exception as exc:  # noqa: BLE001
        return _err(f"invariant check failed: {exc}")


def _default_basis(names: list[str], arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    basis: dict[str, np.ndarray] = {}
    for nm in names:
        basis[nm] = arrays[nm]
    for nm in names:
        basis[f"{nm}**2"] = arrays[nm] ** 2
    for a, b in itertools.combinations(names, 2):
        basis[f"{a}*{b}"] = arrays[a] * arrays[b]
    return basis


def discover_linear_invariants(trajectory: dict[str, list[float]], basis: Optional[list[str]] = None,
                               max_terms: int = 3, tol: float = 1e-5, top_k: int = 20) -> dict[str, Any]:
    """Find linear combinations of basis terms that are constant over the trajectory.

    basis: optional list of expressions in the variables (e.g. ["vx**2", "vy**2", "y"]).
           Defaults to each variable, its square, and pairwise products.
    max_terms: largest number of terms in one combination (1 to 4).
    tol: a combination counts as conserved when its smallest singular value is below tol times the largest.
    """
    try:
        names, arrays = _trajectory(trajectory)
        if not 1 <= max_terms <= 4:
            return _err("max_terms must be between 1 and 4")
        n = len(next(iter(arrays.values())))

        constant_vars = [nm for nm in names
                         if float(np.std(arrays[nm])) <= 1e-12 * max(1.0, float(np.max(np.abs(arrays[nm]))))]
        if basis is None:
            # A constant variable makes products with it look like invariants (e.g. y*vx = y*3).
            terms = _default_basis([nm for nm in names if nm not in constant_vars], arrays)
        else:
            if not isinstance(basis, list) or not basis or len(basis) > 12:
                return _err("basis must be a list of 1 to 12 expressions")
            terms = {}
            for expr in basis:
                tree = parse_python_expr(expr, names)
                with np.errstate(all="ignore"):
                    raw = eval_safe(compile_safe(tree), arrays, NUMPY_FUNCS)
                vals = np.broadcast_to(np.asarray(raw, dtype=float), (n,)).copy()
                if not np.all(np.isfinite(vals)):
                    return _err(f"basis term '{expr}' is undefined at some time points")
                terms[expr] = vals

        # Terms that never change are already absorbed by the constant column; report them apart.
        constant_terms = [lab for lab, v in terms.items()
                          if float(np.std(v)) <= 1e-12 * max(1.0, float(np.max(np.abs(v))))]
        labels = [lab for lab in terms if lab not in constant_terms]
        found: list[dict[str, Any]] = []
        for size in range(1, max_terms + 1):
            if n < size + 3:
                break
            for combo in itertools.combinations(labels, size):
                cols = [terms[c] for c in combo] + [np.ones(n)]
                M = np.column_stack(cols)
                norms = np.sqrt(np.sum(M ** 2, axis=0))
                norms[norms == 0] = 1.0
                _, sv, vt = np.linalg.svd(M / norms, full_matrices=False)
                if sv[0] == 0:
                    continue
                ratio = float(sv[-1] / sv[0])
                if ratio > tol:
                    continue
                coef = vt[-1] / norms
                pivot = int(np.argmax(np.abs(coef[:-1])))
                if abs(coef[pivot]) < 1e-12:
                    continue
                coef = coef / coef[pivot]
                if np.any(np.abs(coef[:-1]) < 1e-9):
                    continue  # a term with zero weight means a smaller combination already covers it
                # coef . [terms, 1] = 0  =>  sum(c_i * term_i) = -c_const
                terms_out = {combo[i]: float(coef[i]) for i in range(size)}
                found.append({
                    "terms": terms_out,
                    "constant_value": float(-coef[-1]),
                    "expression": " + ".join(f"({c:.6g})*{t}" for t, c in terms_out.items())
                                  + f" = {float(-coef[-1]):.6g}",
                    "relative_residual": ratio,
                    "terms_count": size,
                })
        found.sort(key=lambda f: (f["terms_count"], f["relative_residual"]))
        return {
            "status": "found" if found else "none_found",
            "invariants": found[:top_k],
            "total_found": len(found),
            "searched_terms": labels,
            "constant_terms": constant_terms,
            "constant_variables": constant_vars,
            "note": ("A linear combination of the terms is constant on this trajectory. Check that it holds "
                     "for other initial conditions before calling it a conservation law."),
        }
    except ValueError as exc:
        return _err(str(exc))
    except Exception as exc:  # noqa: BLE001
        return _err(f"invariant search failed: {exc}")
