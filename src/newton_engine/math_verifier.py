"""Exact math (SymPy) and dimensional analysis for equations."""

from __future__ import annotations

import ast
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from .safety import check_text

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

SYMPY_LOCALS: dict[str, Any] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs, "pi": sp.pi, "E": sp.E, "e": sp.E, "oo": sp.oo,
    "I": sp.I, "Rational": sp.Rational, "factorial": sp.factorial,
}

BASE_UNITS = ("M", "L", "T", "I", "Theta", "N", "J")


class DimensionMismatch(ValueError):
    """Raised when units on the two sides of an operation disagree. Means the claim is falsified."""


# Names the parser's auto-transformations emit (e.g. Symbol('x')). Builtins are removed.
_PARSER_GLOBALS: dict[str, Any] = {
    "__builtins__": {},
    **{name: getattr(sp, name) for name in ("Symbol", "Integer", "Float", "Rational", "Function")},
}


def _safe_parse(expr_str: str) -> sp.Expr:
    check_text(expr_str)
    return parse_expr(
        expr_str,
        global_dict=dict(_PARSER_GLOBALS),
        local_dict=dict(SYMPY_LOCALS),
        transformations=TRANSFORMATIONS,
    )


def verify_math(
    operation: str,
    expression: str,
    target: str | None = None,
    variable: str = "x",
    substitutions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Exact symbolic or numerical math via SymPy.

    Operations: simplify | evaluate | equivalent | solve | diff | integrate
    """
    try:
        var = sp.Symbol(variable)

        if operation == "simplify":
            expr = _safe_parse(expression)
            return {"status": "verified", "operation": operation, "result": str(sp.simplify(expr))}

        if operation == "evaluate":
            expr = _safe_parse(expression)
            if substitutions:
                expr = expr.subs({sp.Symbol(k): v for k, v in substitutions.items()})
            exact = sp.simplify(expr)
            numeric = str(expr.evalf()) if not expr.free_symbols else None
            return {"status": "verified", "operation": operation, "exact": str(exact), "numeric": numeric}

        if operation == "equivalent":
            if target is None:
                return {"status": "error", "message": "`target` is required for `equivalent`."}
            diff_expr = sp.simplify(_safe_parse(expression) - _safe_parse(target))
            return {
                "status": "verified",
                "operation": operation,
                "is_equivalent": bool(diff_expr == 0),
                "simplified_difference": str(diff_expr),
            }

        if operation == "solve":
            if "=" in expression:
                lhs_s, rhs_s = expression.split("=", 1)
                eq = sp.Eq(_safe_parse(lhs_s), _safe_parse(rhs_s))
            else:
                eq = sp.Eq(_safe_parse(expression), 0)
            solutions = sp.solve(eq, var)
            return {"status": "verified", "operation": operation, "variable": variable,
                    "solutions": [str(s) for s in solutions]}

        if operation == "diff":
            expr = _safe_parse(expression)
            return {"status": "verified", "operation": operation,
                    "result": str(sp.simplify(sp.diff(expr, var)))}

        if operation == "integrate":
            expr = _safe_parse(expression)
            return {"status": "verified", "operation": operation,
                    "result": str(sp.integrate(expr, var))}

        return {"status": "error", "message": f"Unsupported operation: {operation}"}
    except Exception as exc:  # noqa: BLE001 - report any parse/eval failure to the caller
        return {"status": "error", "message": f"Math verification failed: {exc}"}


# ---------- Dimensional analysis ----------

def _parse_dim_spec(spec: str) -> tuple[float, ...]:
    """Parse a unit string like 'M*L*T^-2' or '1' into an SI base exponent vector."""
    vec = [0.0] * len(BASE_UNITS)
    cleaned = spec.strip().replace("**", "^")
    if cleaned in ("1", "dimensionless", ""):
        return tuple(vec)

    env: dict[str, tuple[float, ...]] = {}
    for idx, unit in enumerate(BASE_UNITS):
        v = [0.0] * len(BASE_UNITS)
        v[idx] = 1.0
        env[unit] = tuple(v)

    node = ast.parse(cleaned.replace("^", "**"), mode="eval")
    return _eval_dim_ast(node.body, env, allow_add_sub=False)


def _format_dim(vec: tuple[float, ...]) -> str:
    parts = []
    for unit, exp in zip(BASE_UNITS, vec):
        if abs(exp) < 1e-9:
            continue
        exp_str = str(int(exp)) if abs(exp - round(exp)) < 1e-9 else f"{exp:.4g}"
        parts.append(unit if exp_str == "1" else f"{unit}^{exp_str}")
    return " * ".join(parts) if parts else "dimensionless"


def _same_dim(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def _eval_dim_ast(node: ast.AST, env: dict[str, tuple[float, ...]], allow_add_sub: bool = True) -> tuple[float, ...]:
    zero = (0.0,) * len(BASE_UNITS)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return zero

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in ("pi", "e", "E"):
            return zero
        raise ValueError(f"Unknown variable or unit '{node.id}'")

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _eval_dim_ast(node.operand, env, allow_add_sub)

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if not allow_add_sub:
                raise ValueError("Addition/subtraction is invalid inside a unit specification.")
            ld = _eval_dim_ast(node.left, env, allow_add_sub)
            rd = _eval_dim_ast(node.right, env, allow_add_sub)
            if not _same_dim(ld, rd):
                raise DimensionMismatch(
                    f"Dimensional mismatch in addition/subtraction: [{_format_dim(ld)}] vs [{_format_dim(rd)}]"
                )
            return ld
        if isinstance(node.op, ast.Mult):
            ld = _eval_dim_ast(node.left, env, allow_add_sub)
            rd = _eval_dim_ast(node.right, env, allow_add_sub)
            return tuple(a + b for a, b in zip(ld, rd))
        if isinstance(node.op, ast.Div):
            ld = _eval_dim_ast(node.left, env, allow_add_sub)
            rd = _eval_dim_ast(node.right, env, allow_add_sub)
            return tuple(a - b for a, b in zip(ld, rd))
        if isinstance(node.op, ast.Pow):
            ld = _eval_dim_ast(node.left, env, allow_add_sub)
            exponent = ast.literal_eval(node.right)
            if not isinstance(exponent, (int, float)):
                raise ValueError("Exponent must be a numeric constant.")
            return tuple(a * float(exponent) for a in ld)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        if fn in ("sin", "cos", "tan", "exp", "log", "ln"):
            arg_dim = _eval_dim_ast(node.args[0], env, allow_add_sub)
            if not _same_dim(arg_dim, zero):
                raise DimensionMismatch(f"Argument to '{fn}' must be dimensionless, got [{_format_dim(arg_dim)}]")
            return zero
        if fn == "sqrt":
            arg_dim = _eval_dim_ast(node.args[0], env, allow_add_sub)
            return tuple(a * 0.5 for a in arg_dim)
        if fn == "abs":
            return _eval_dim_ast(node.args[0], env, allow_add_sub)

    raise ValueError(f"Unsupported expression node in dimensional check: {type(node).__name__}")


def check_dimensions(variables: dict[str, str], equation: str) -> dict[str, Any]:
    """Check unit consistency of an equation such as 'F = G * m1 * m2 / r**2'.

    Returns status 'consistent' (necessary condition only), 'falsified' (units disagree),
    or 'error' (malformed input). Base units: M, L, T, I, Theta, N, J. Use '1' for dimensionless.
    """
    try:
        if "=" not in equation:
            return {"status": "error", "message": "Equation must contain '=' (e.g., 'F = m * a')."}
        lhs_s, rhs_s = equation.split("=", 1)
        env = {k: _parse_dim_spec(v) for k, v in variables.items()}
        lhs_dim = _eval_dim_ast(ast.parse(lhs_s.strip().replace("^", "**"), mode="eval").body, env)
        rhs_dim = _eval_dim_ast(ast.parse(rhs_s.strip().replace("^", "**"), mode="eval").body, env)
        consistent = _same_dim(lhs_dim, rhs_dim)
        return {
            "status": "consistent" if consistent else "falsified",
            "dimensionally_consistent": consistent,
            "lhs_dimensions": _format_dim(lhs_dim),
            "rhs_dimensions": _format_dim(rhs_dim),
            "note": "Necessary condition only: matching units do not prove the equation is correct.",
        }
    except DimensionMismatch as exc:
        return {"status": "falsified", "dimensionally_consistent": False, "message": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": f"Dimension check failed: {exc}"}
