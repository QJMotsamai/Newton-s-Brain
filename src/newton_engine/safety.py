"""Shared guards for user-supplied expressions.

These are guards, not a security sandbox. For untrusted remote use, run the
server on an isolated host with no network access and resource limits.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Iterable

MAX_EXPR_LEN = 2000

SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}

# Dunder names, attribute access, brackets, quotes, and statement separators are never needed.
_FORBIDDEN_TEXT = re.compile(r"__|\.[A-Za-z_]|[\[\]{};'\"`\\]")

_ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call,
    ast.Name, ast.Load, ast.Constant,
    ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
)


def check_text(expr: str) -> None:
    """Reject empty, oversized, or token-forbidden expressions."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expr) > MAX_EXPR_LEN:
        raise ValueError(f"expression longer than {MAX_EXPR_LEN} characters")
    if _FORBIDDEN_TEXT.search(expr):
        raise ValueError("expression contains forbidden tokens (dunder names, attribute access, brackets, quotes)")


def parse_python_expr(expr: str, allowed_names: Iterable[str]) -> ast.Expression:
    """Parse Python-syntax expression and verify it uses only whitelisted nodes and names."""
    check_text(expr)
    allowed = set(allowed_names) | {"True", "False"}
    tree = ast.parse(expr.replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"disallowed syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in allowed and node.id not in SAFE_FUNCS:
            raise ValueError(f"unknown symbol: {node.id}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCS):
            raise ValueError("only whitelisted functions may be called")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool)):
            raise ValueError("only numeric and boolean constants are allowed")
    return tree


def _newton_pow(a: Any, b: Any) -> Any:
    """Power with a guard against huge integer results (10**10**10 would hang the process)."""
    if isinstance(a, int) and isinstance(b, int) and b > 0 and abs(a) > 1 and b * math.log2(abs(a)) > 4096:
        raise ValueError("integer power too large")
    return a ** b


class _PowRewriter(ast.NodeTransformer):
    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            call = ast.Call(
                func=ast.Name(id="_newton_pow", ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
            return ast.copy_location(call, node)
        return node


def compile_safe(tree: ast.Expression):
    """Compile a validated tree, routing every power through the guarded helper."""
    rewritten = ast.fix_missing_locations(_PowRewriter().visit(tree))
    return compile(rewritten, "<newton>", "eval")


def eval_safe(code: Any, env: dict[str, Any], funcs: dict[str, Any] | None = None) -> Any:
    """Evaluate compiled code with no builtins and only whitelisted helpers.

    Pass `funcs` to swap in array-aware versions (e.g. NumPy) for vectorised evaluation.
    """
    return eval(code, {"__builtins__": {}}, {**(funcs or SAFE_FUNCS), "_newton_pow": _newton_pow, **env})
