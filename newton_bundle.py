#!/usr/bin/env python3
"""newton_bundle.py: zero-install, standard-library-only subset of Newton Engine.

Upload this one file to a chat with a Python sandbox (ChatGPT, Claude, Gemini code
execution), then run:  python newton_bundle.py --selftest

Provides:
  check_dimensions(variables, equation)   unit consistency (necessary condition only)
  fuzz_logic(variables, premises, claim)  counterexample search (can falsify, never verify)
  discover_power_law(features, target)    linear and power-law fits, ranked by BIC
  search_formulas(features, target)       stdlib formula search with held-out validation
  check_invariant(trajectory, expression) is the expression constant over time?
  falsification_checklist(claim, domain)  structured attack plan

Limits: no Z3, no SymPy, no NumPy. Results from this file can be at most
[SURVIVED TESTING] or [FALSIFIED]. Use the full engine for proofs.
"""

from __future__ import annotations

import ast
import itertools
import json
import math
import random
import sys
from typing import Any

BASE = ("M", "L", "T", "I", "Theta", "N", "J")
ZERO = (0.0,) * len(BASE)


class DimensionMismatch(ValueError):
    pass


# ---------- dimensional analysis ----------

def _add(a: tuple, b: tuple) -> tuple:
    return tuple(x + y for x, y in zip(a, b))


def _scale(a: tuple, k: float) -> tuple:
    return tuple(x * k for x in a)


def _same(a: tuple, b: tuple) -> bool:
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def _fmt(v: tuple) -> str:
    parts = []
    for unit, e in zip(BASE, v):
        if abs(e) > 1e-9:
            parts.append(unit if abs(e - 1) < 1e-9 else f"{unit}^{e:g}")
    return " * ".join(parts) if parts else "dimensionless"


def _exponent(node: ast.AST) -> float:
    value = ast.literal_eval(node)
    if not isinstance(value, (int, float)):
        raise ValueError("exponent must be a number")
    return float(value)


def _unit(spec: str) -> tuple:
    spec = spec.strip().replace("^", "**")
    if spec in ("", "1", "dimensionless"):
        return ZERO

    def ev(n: ast.AST) -> tuple:
        if isinstance(n, ast.Name):
            if n.id not in BASE:
                raise ValueError(f"unknown base unit '{n.id}'")
            v = [0.0] * len(BASE)
            v[BASE.index(n.id)] = 1.0
            return tuple(v)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            return _add(ev(n.left), ev(n.right))
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            return _add(ev(n.left), _scale(ev(n.right), -1))
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            return _scale(ev(n.left), _exponent(n.right))
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return ZERO
        raise ValueError("unsupported unit expression")

    return ev(ast.parse(spec, mode="eval").body)


def _dim(node: ast.AST, env: dict) -> tuple:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return ZERO
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in ("pi", "e"):
            return ZERO
        raise ValueError(f"unknown variable '{node.id}'")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _dim(node.operand, env)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return _scale(_dim(node.left, env), _exponent(node.right))
        left, right = _dim(node.left, env), _dim(node.right, env)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if not _same(left, right):
                raise DimensionMismatch(f"cannot add or subtract [{_fmt(left)}] and [{_fmt(right)}]")
            return left
        if isinstance(node.op, ast.Mult):
            return _add(left, right)
        if isinstance(node.op, ast.Div):
            return _add(left, _scale(right, -1))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        arg = _dim(node.args[0], env)
        if fn == "sqrt":
            return _scale(arg, 0.5)
        if fn == "abs":
            return arg
        if fn in ("exp", "log", "sin", "cos"):
            if not _same(arg, ZERO):
                raise DimensionMismatch(f"argument of {fn} must be dimensionless, got [{_fmt(arg)}]")
            return ZERO
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


def check_dimensions(variables: dict, equation: str) -> dict:
    """Check that both sides of '=' have the same units. Units: M, L, T, I, Theta, N, J."""
    try:
        if "=" not in equation:
            raise ValueError("equation must contain '='")
        lhs, rhs = equation.split("=", 1)
        env = {k: _unit(v) for k, v in variables.items()}
        dl = _dim(ast.parse(lhs.strip().replace("^", "**"), mode="eval").body, env)
        dr = _dim(ast.parse(rhs.strip().replace("^", "**"), mode="eval").body, env)
        ok = _same(dl, dr)
        return {"status": "consistent" if ok else "falsified", "dimensionally_consistent": ok,
                "lhs": _fmt(dl), "rhs": _fmt(dr),
                "note": "Necessary condition only: matching units do not prove the equation."}
    except DimensionMismatch as exc:
        return {"status": "falsified", "dimensionally_consistent": False, "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


# ---------- counterexample fuzzer ----------

_OK_NODES = (
    ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Name, ast.Load,
    ast.Constant, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
)


def _pow(a: Any, b: Any) -> Any:
    if isinstance(a, int) and isinstance(b, int) and b > 0 and abs(a) > 1 and b * math.log2(abs(a)) > 4096:
        raise ValueError("integer power too large")
    return a ** b


class _PowRewrite(ast.NodeTransformer):
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(ast.Call(func=ast.Name(id="_pow", ctx=ast.Load()),
                                              args=[node.left, node.right], keywords=[]), node)
        return node


def _compile(expr: str, names: list) -> Any:
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 2000:
        raise ValueError("expression must be a non-empty string under 2000 characters")
    if "__" in expr or "." in expr or any(c in expr for c in "[]{};'\"`\\"):
        raise ValueError("expression contains forbidden tokens")
    tree = ast.parse(expr.replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _OK_NODES):
            raise ValueError(f"disallowed syntax {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in names and node.id not in ("True", "False", "abs", "min", "max"):
            raise ValueError(f"unknown symbol '{node.id}'")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in ("abs", "min", "max")):
            raise ValueError("only abs, min, and max may be called")
    tree = ast.fix_missing_locations(_PowRewrite().visit(tree))
    return compile(tree, "<newton>", "eval")


def _run(code: Any, env: dict) -> Any:
    return eval(code, {"__builtins__": {}}, {"_pow": _pow, "abs": abs, "min": min, "max": max, **env})


EDGE = {
    "int": [0, 1, -1, 2, -2, 3, 5, 7, 11, 13, 100, -100, 10**9, -10**9],
    "float": [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1e-9, -1e-9, 1e9, -1e9, math.pi, 1 / 3],
    "bool": [True, False],
}


def fuzz_logic(variables: dict, premises: list, claim: str, trials: int = 2000, seed: int = 0) -> dict:
    """Search edge cases and random inputs for a case where the premises hold and the claim fails."""
    try:
        kinds = {}
        for name, t in variables.items():
            tl = t.lower()
            kinds[name] = {"int": "int", "integer": "int", "float": "float", "real": "float",
                           "bool": "bool", "boolean": "bool"}.get(tl)
            if kinds[name] is None:
                raise ValueError(f"unsupported type '{t}'")
        names = list(kinds)
        pre = [_compile(p, names) for p in premises]
        cl = _compile(claim, names)
        rng = random.Random(seed)

        def rnd(kind: str) -> Any:
            if kind == "int":
                return rng.randint(-10**6, 10**6)
            if kind == "float":
                return rng.uniform(-1e3, 1e3)
            return rng.random() < 0.5

        def cases():
            for combo in itertools.islice(itertools.product(*(EDGE[kinds[n]] for n in names)), 5000):
                yield dict(zip(names, combo))
            for _ in range(max(0, min(int(trials), 20000))):
                yield {n: rnd(kinds[n]) for n in names}

        tested = skipped = 0
        for env in cases():
            try:
                if not all(_run(p, env) for p in pre):
                    continue
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            try:
                ok = _run(cl, env)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            tested += 1
            if not ok:
                return {"status": "falsified", "counterexample": env, "tested": tested}
        if tested == 0:
            return {"status": "inconclusive", "tested": 0, "skipped": skipped,
                    "note": "premises were never satisfied by sampled inputs"}
        return {"status": "survived_fuzzing", "tested": tested, "skipped": skipped,
                "note": "No counterexample found. This is not a proof."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


# ---------- law fitting (stdlib least squares) ----------

def _lstsq(rows: list, target: list) -> list:
    n = len(rows[0])
    M = [[sum(r[i] * r[j] for r in rows) for j in range(n)] for i in range(n)]
    v = [sum(r[i] * t for r, t in zip(rows, target)) for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            raise ValueError("singular design: features are collinear or constant")
        M[c], M[p] = M[p], M[c]
        v[c], v[p] = v[p], v[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
                v[r] -= f * v[c]
    return [v[i] / M[i][i] for i in range(n)]


def _snap_half(p: float) -> float:
    r = round(p * 2) / 2
    return r if abs(r - p) <= 0.02 else p


def _record(family: str, formula: str, pred: list, y: list, k: int, scale: float, extra: dict) -> dict:
    rss = sum((a - b) ** 2 for a, b in zip(y, pred))
    floor = max(1e-12 * scale, 1e-300)
    n = len(y)
    bic = n * math.log(max(rss, floor) / n) + k * math.log(n)
    max_err = max(abs(a - b) for a, b in zip(y, pred))
    return {"family": family, "formula": formula, "bic": bic, "max_abs_error": max_err,
            "exact_fit": max_err <= 1e-9 * max(1.0, max(abs(v) for v in y)), "params": extra}


def discover_power_law(features: dict, target: list) -> dict:
    """Fit target = f(features) with a linear model and a multiplicative power law. Lower BIC is better."""
    try:
        names = list(features)
        cols = [[float(v) for v in features[k]] for k in names]
        y = [float(v) for v in target]
        n, m = len(y), len(names)
        if any(len(c) != n for c in cols) or n <= m + 1:
            raise ValueError(f"need equal-length lists with more than {m + 1} observations")
        scale = sum(v * v for v in y) or 1.0
        results = []

        rows = [[1.0] + [c[i] for c in cols] for i in range(n)]
        w = _lstsq(rows, y)
        pred = [sum(a * b for a, b in zip(row, w)) for row in rows]
        results.append(_record("linear", f"y = {w[0]:.6g} " + " ".join(
            f"{wi:+.6g}*{nm}" for wi, nm in zip(w[1:], names)), pred, y, m + 1, scale,
            {"intercept": w[0], "weights": dict(zip(names, w[1:]))}))

        if all(v > 0 for v in y) and all(x > 0 for c in cols for x in c):
            logs = [[1.0] + [math.log(c[i]) for c in cols] for i in range(n)]
            ly = [math.log(v) for v in y]
            e = _lstsq(logs, ly)
            exps = [_snap_half(p) for p in e[1:]]
            logc = sum(ly[i] - sum(ex * math.log(cols[j][i]) for j, ex in enumerate(exps)) for i in range(n)) / n
            c = math.exp(logc)
            pred = [c * math.prod(cols[j][i] ** ex for j, ex in enumerate(exps)) for i in range(n)]
            formula = f"y = {c:.6g} * " + " * ".join(f"{nm}^{ex:g}" for nm, ex in zip(names, exps))
            results.append(_record("power_law", formula, pred, y, m + 1, scale,
                                   {"coefficient": c, "exponents": dict(zip(names, exps))}))

        results.sort(key=lambda r: r["bic"])
        return {"status": "fitted", "best": results[0], "candidates": results,
                "note": "Empirical fit. Treat as a hypothesis until tested on held-out data."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


# ---------- formula search (stdlib, no units) ----------

def _ap(fn: Any, values: list) -> list:
    out = []
    for x in values:
        try:
            r = fn(x)
            # Python 3 returns complex for (-1.0) ** 0.5; treat anything non-real as undefined.
            out.append(float(r) if isinstance(r, (int, float)) else float("nan"))
        except (ValueError, OverflowError, ZeroDivisionError):
            out.append(float("nan"))
    return out


def search_formulas(features: dict, target: list, max_size: int = 5, top_k: int = 5,
                    node_cap: int = 50000) -> dict:
    """Enumerate formulas over the features and constants 1, 2, 0.5.

    Each formula gets a free scale and offset, is fitted on training rows (2 of every 3),
    and must also fit the held-out rows (every 3rd row). Ranked by BIC. No units, no proofs.
    """
    try:
        if not 1 <= max_size <= 5:
            raise ValueError("max_size must be 1 to 5 in the bundle")
        names = list(features)
        cols = {k: [float(v) for v in features[k]] for k in names}
        y = [float(v) for v in target]
        n = len(y)
        if n < 8 or any(len(c) != n for c in cols.values()):
            raise ValueError("need at least 8 rows, and all lists must have equal length")
        val = [i for i in range(n) if i % 3 == 0]
        tr = [i for i in range(n) if i % 3 != 0]
        y_mean = sum(y) / n
        sst = sum((q - y_mean) ** 2 for q in y)
        scale_y = sum(q * q for q in y) or 1.0
        seen: set = set()
        scored: list = []
        state = {"total": 0, "truncated": False}

        def score(expr: str, v: list) -> None:
            vt = [v[i] for i in tr]
            yt = [y[i] for i in tr]
            mv, my = sum(vt) / len(vt), sum(yt) / len(yt)
            var = sum((a - mv) ** 2 for a in vt)
            a = 0.0 if var <= 1e-300 else sum((p - mv) * (q - my) for p, q in zip(vt, yt)) / var
            b = my - a * mv
            pred = [a * x + b for x in v]
            if not all(math.isfinite(p) for p in pred):
                return
            rss = sum((p - q) ** 2 for p, q in zip(pred, y))
            r2 = 1.0 - rss / sst if sst > 0 else 0.0
            yv = [y[i] for i in val]
            pv = [pred[i] for i in val]
            mv_y = sum(yv) / len(yv)
            sst_v = sum((q - mv_y) ** 2 for q in yv)
            rss_v = sum((p - q) ** 2 for p, q in zip(pv, yv))
            vr2 = 1.0 - rss_v / sst_v if sst_v > 0 else (1.0 if rss_v <= 1e-24 else 0.0)
            floor = max(1e-12 * scale_y, 1e-300)
            bic = n * math.log(max(rss, floor) / n) + 2 * math.log(n)
            scored.append((bic, expr, a, b, r2, vr2))

        def add(bucket: list, expr: str, v: list) -> None:
            if state["total"] >= node_cap:
                state["truncated"] = True
                return
            if not all(math.isfinite(x) for x in v):
                return
            key = tuple(round(x, 9) + 0.0 for x in v)
            if key in seen:
                return
            seen.add(key)
            bucket.append((expr, v))
            state["total"] += 1
            try:
                score(expr, v)
            except (OverflowError, ValueError, ZeroDivisionError):
                pass  # a candidate whose scores overflow cannot be a valid fit

        by: dict[int, list] = {1: []}
        for k in names:
            add(by[1], k, cols[k])
        for ce, cv in (("1", 1.0), ("2", 2.0), ("0.5", 0.5)):
            add(by[1], ce, [cv] * n)
        for size in range(2, max_size + 1):
            bucket: list = []
            by[size] = bucket
            for e, v in by[size - 1]:
                add(bucket, f"sqrt({e})", _ap(math.sqrt, v))
                add(bucket, f"log({e})", _ap(lambda x: math.log(x) if x > 0 else float("nan"), v))
                add(bucket, f"exp({e})", _ap(math.exp, v))
            for sa in range(1, size - 1):
                sb = size - 1 - sa
                for ea, va in by[sa]:
                    for eb, vb in by[sb]:
                        add(bucket, f"({ea})+({eb})", [p + q for p, q in zip(va, vb)])
                        add(bucket, f"({ea})-({eb})", [p - q for p, q in zip(va, vb)])
                        add(bucket, f"({ea})*({eb})", [p * q for p, q in zip(va, vb)])
                        add(bucket, f"({ea})/({eb})",
                            [p / q if q != 0 else float("nan") for p, q in zip(va, vb)])
                        if eb in ("1", "2", "0.5"):
                            c = {"1": 1.0, "2": 2.0, "0.5": 0.5}[eb]
                            add(bucket, f"({ea})**({eb})", _ap(lambda x, c=c: math.pow(x, c), va))

        good = sorted((r for r in scored if r[4] >= 0.99 and r[5] >= 0.99), key=lambda r: r[0])
        results = [{"expression": e, "scale": a, "offset": b, "fit_r2": r2, "validation_r2": vr2, "bic": bic}
                   for bic, e, a, b, r2, vr2 in good[:top_k]]
        return {"status": "fitted" if results else "no_generalizing_formula",
                "best": results[0] if results else None, "candidates": results,
                "searched": state["total"], "truncated": state["truncated"],
                "note": "Empirical and unit-free. Confirm on new data before trusting it."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


def check_invariant(trajectory: dict, expression: str, rel_tol: float = 1e-6) -> dict:
    """Is `expression` constant along the trajectory? trajectory maps names to equal-length lists."""
    try:
        names = list(trajectory)
        n = len(trajectory[names[0]])
        code = _compile(expression, names)
        vals = [float(_run(code, {k: float(trajectory[k][i]) for k in names})) for i in range(n)]
        scale = max(abs(v) for v in vals) or 1.0
        drift = (max(vals) - min(vals)) / scale
        return {"status": "conserved" if drift <= rel_tol else "not_conserved",
                "relative_drift": drift, "first_value": vals[0], "last_value": vals[-1]}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": str(exc)}


# ---------- checklist ----------

def falsification_checklist(claim: str, domain: str = "general") -> dict:
    """Structured attacks to run on a claim before believing it."""
    steps = [
        "Restate the claim as a precise, testable statement.",
        "Test boundaries: 0, negatives, very large and very small values, non-integers.",
        "Search for a counterexample. Report 'none found in N tests', never 'proved'.",
        "Check whether the result is already known before calling it new.",
    ]
    extra = {
        "physics": ["Check every equation's units.", "Check limits against known physics."],
        "math": ["Run fuzz_logic on the claim.", "Look for hidden division by zero or domain limits."],
        "empirical": ["Name the result that would falsify the claim before running the experiment.",
                      "Hold out data not used for fitting."],
    }.get(domain.lower(), [])
    return {"status": "ok", "claim": claim, "checklist": steps + extra,
            "falsifier": "Write the single observation that would make you abandon this claim."}


# ---------- self-test ----------

def selftest() -> bool:
    newton_law = discover_power_law(
        {"m1": [1, 2, 3, 4, 5], "m2": [2, 3, 1, 5, 2], "r": [1, 2, 1, 2, 3]},
        [2, 1.5, 3, 5, 10 / 9],
    )
    checks = {
        "F = m*a is dimensionally consistent":
            check_dimensions({"F": "M*L*T^-2", "m": "M", "a": "L*T^-2"}, "F = m * a")["status"] == "consistent",
        "m + v is rejected as a unit mismatch":
            check_dimensions({"m": "M", "v": "L*T^-1"}, "m = m + v")["status"] == "falsified",
        "fuzzer falsifies x**2 >= x for x > 0":
            fuzz_logic({"x": "float"}, ["x > 0"], "x**2 >= x")["status"] == "falsified",
        "fuzzer does not falsify x*x >= x for integer x > 0":
            fuzz_logic({"x": "int"}, ["x > 0"], "x*x >= x")["status"] == "survived_fuzzing",
        "power-law fit recovers Newton gravity exponents":
            newton_law["best"]["family"] == "power_law"
            and newton_law["best"]["params"]["exponents"] == {"m1": 1, "m2": 1, "r": -2},
    }
    search = search_formulas({"x": [1, 2, 3, 4, 5, 6, 7, 8]}, [100 / (v * v) for v in range(1, 9)])
    checks["formula search recovers 100/x**2 with held-out validation"] = (
        search["status"] == "fitted" and search["best"]["validation_r2"] >= 0.99)
    osc = {"x": [math.cos(0.2 * i) for i in range(50)], "v": [-math.sin(0.2 * i) for i in range(50)]}
    checks["x**2 + v**2 is conserved on an oscillator"] = (
        check_invariant(osc, "x**2 + v**2")["status"] == "conserved")
    checks["x alone is not conserved on an oscillator"] = (
        check_invariant(osc, "x")["status"] == "not_conserved")
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    return all(checks.values())


if __name__ == "__main__":
    if "--selftest" in sys.argv or len(sys.argv) == 1:
        sys.exit(0 if selftest() else 1)
    print(json.dumps({"usage": "python newton_bundle.py --selftest",
                      "functions": ["check_dimensions", "fuzz_logic", "discover_power_law",
                                    "search_formulas", "check_invariant", "falsification_checklist"]}, indent=2))
