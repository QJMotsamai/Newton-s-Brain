"""Formal proofs (Z3) and counterexample fuzzing (pure Python).

Status meanings:
  check_logic:  verified | falsified | unknown | vacuous (premises contradictory)
  fuzz_logic:   falsified | survived_fuzzing | inconclusive. Fuzzing never verifies.
"""

from __future__ import annotations

import ast
import itertools
import math
import operator
import random
from typing import Any

import z3

from .safety import compile_safe, eval_safe, parse_python_expr

_CMP = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
    ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
}


def _z3_var(name: str, type_name: str) -> Any:
    t = type_name.lower()
    if t in ("int", "integer"):
        return z3.Int(name)
    if t in ("real", "float"):
        return z3.Real(name)
    if t in ("bool", "boolean"):
        return z3.Bool(name)
    raise ValueError(f"unsupported type '{type_name}' for '{name}' (use int, real, or bool)")


class _Z3Translator(ast.NodeVisitor):
    """Translate a validated Python expression AST into a Z3 expression."""

    def __init__(self, env: dict[str, Any]) -> None:
        self.env = env

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"unsupported syntax for Z3: {type(node).__name__}")

    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Name(self, node: ast.Name) -> Any:
        if node.id in self.env:
            return self.env[node.id]
        raise ValueError(f"unknown symbol: {node.id}")

    def visit_Constant(self, node: ast.Constant) -> Any:
        v = node.value
        if isinstance(v, bool):
            return z3.BoolVal(v)
        if isinstance(v, int):
            return z3.IntVal(v)
        if isinstance(v, float):
            return z3.RealVal(repr(v))
        raise ValueError("unsupported constant")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        v = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.Not):
            return z3.Not(v)
        raise ValueError("unsupported unary operator")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        a, b = self.visit(node.left), self.visit(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, (ast.Div, ast.FloorDiv)):
            return a / b
        if isinstance(op, ast.Mod):
            return a % b
        if isinstance(op, ast.Pow):
            return a ** b
        raise ValueError("unsupported binary operator")

    def visit_Compare(self, node: ast.Compare) -> Any:
        left = self.visit(node.left)
        parts = []
        for op, comp in zip(node.ops, node.comparators):
            right = self.visit(comp)
            parts.append(_CMP[type(op)](left, right))
            left = right
        return parts[0] if len(parts) == 1 else z3.And(*parts)

    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        vals = [self.visit(v) for v in node.values]
        return z3.And(*vals) if isinstance(node.op, ast.And) else z3.Or(*vals)

    def visit_Call(self, node: ast.Call) -> Any:
        fn = node.func.id  # validated upstream: only names in SAFE_FUNCS reach here
        args = [self.visit(a) for a in node.args]
        if fn == "abs" and len(args) == 1:
            return z3.If(args[0] >= 0, args[0], -args[0])
        if fn == "min" and len(args) == 2:
            return z3.If(args[0] <= args[1], args[0], args[1])
        if fn == "max" and len(args) == 2:
            return z3.If(args[0] >= args[1], args[0], args[1])
        raise ValueError(f"'{fn}' is not supported by the Z3 prover; use fuzz_logic or verify_math")


def _to_z3(expr: str, env: dict[str, Any]) -> Any:
    tree = parse_python_expr(expr, env.keys())
    return _Z3Translator(env).visit(tree)


def check_logic(
    variables: dict[str, str],
    premises: list[str],
    claim: str | None = None,
    timeout_ms: int = 5000,
) -> dict[str, Any]:
    """Prove that `claim` follows from `premises` with Z3, or return a counterexample.

    variables: name -> 'int' | 'real' | 'bool'. If claim is None, only premise consistency is checked.
    """
    try:
        env = {name: _z3_var(name, t) for name, t in variables.items()}
        premise_exprs = [_to_z3(p, env) for p in premises]

        premise_solver = z3.Solver()
        premise_solver.set("timeout", int(timeout_ms))
        premise_solver.add(*premise_exprs)
        p_result = premise_solver.check()

        if claim is None:
            status = {z3.sat: "consistent", z3.unsat: "inconsistent"}.get(p_result, "unknown")
            return {"status": status, "premises_checked": len(premises)}

        if p_result == z3.unsat:
            return {"status": "vacuous",
                    "message": "Premises are contradictory, so any claim is trivially 'implied'. No proof given."}

        solver = z3.Solver()
        solver.set("timeout", int(timeout_ms))
        solver.add(*premise_exprs)
        solver.add(z3.Not(_to_z3(claim, env)))
        result = solver.check()

        if result == z3.unsat:
            return {"status": "verified", "method": "z3",
                    "note": "Proved under the formal encoding of the premises and claim."}
        if result == z3.sat:
            model = solver.model()
            counterexample = {str(d): str(model[d]) for d in model.decls()}
            return {"status": "falsified", "method": "z3", "counterexample": counterexample}
        return {"status": "unknown", "reason": solver.reason_unknown(),
                "hint": "Try fuzz_logic for a counterexample search, or simplify the claim."}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": f"Logic check failed: {exc}"}


# ---------- Counterexample fuzzer (pure Python, no Z3 needed) ----------

_EDGE_VALUES: dict[str, list[Any]] = {
    "int": [0, 1, -1, 2, -2, 3, 5, 7, 11, 13, 100, -100, 10**9, -10**9],
    "float": [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 1e-9, -1e-9, 1e9, -1e9, math.pi, 1 / 3],
    "bool": [True, False],
}


def _kind(type_name: str) -> str:
    t = type_name.lower()
    if t in ("int", "integer"):
        return "int"
    if t in ("float", "real"):
        return "float"
    if t in ("bool", "boolean"):
        return "bool"
    raise ValueError(f"unsupported type '{type_name}' (use int, float, or bool)")


def fuzz_logic(
    variables: dict[str, str],
    premises: list[str],
    claim: str,
    trials: int = 2000,
    seed: int | None = 0,
) -> dict[str, Any]:
    """Search for inputs that satisfy the premises but violate the claim.

    Tests edge combinations first (up to 5000), then `trials` random assignments.
    Can return falsified or survived_fuzzing. It can never return verified.
    """
    try:
        kinds = {name: _kind(t) for name, t in variables.items()}
        names = list(kinds)
        premise_code = [compile_safe(parse_python_expr(p, names)) for p in premises]
        claim_code = compile_safe(parse_python_expr(claim, names))
        trials = max(0, min(int(trials), 20000))
        rng = random.Random(seed)

        def random_value(kind: str) -> Any:
            if kind == "int":
                return rng.randint(-10**6, 10**6)
            if kind == "float":
                return rng.uniform(-1e3, 1e3)
            return rng.random() < 0.5

        edge_iter = itertools.islice(
            itertools.product(*(_EDGE_VALUES[kinds[n]] for n in names)), 5000
        )

        def assignments():
            for combo in edge_iter:
                yield dict(zip(names, combo))
            for _ in range(trials):
                yield {n: random_value(kinds[n]) for n in names}

        tested = skipped = 0
        for env in assignments():
            try:
                premise_ok = True
                for code in premise_code:
                    value = eval_safe(code, env)
                    if not isinstance(value, bool):
                        return {"status": "error", "message": "every premise must be a boolean expression"}
                    if not value:
                        premise_ok = False
                        break
                if not premise_ok:
                    continue
            except Exception:  # noqa: BLE001 - e.g. division by zero; this input does not count
                skipped += 1
                continue

            try:
                claim_value = eval_safe(claim_code, env)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            if not isinstance(claim_value, bool):
                return {"status": "error", "message": "claim must be a boolean expression"}

            tested += 1
            if not claim_value:
                return {
                    "status": "falsified",
                    "method": "fuzz",
                    "counterexample": {k: v for k, v in env.items()},
                    "tested": tested,
                }

        if tested == 0:
            return {"status": "inconclusive", "tested": 0, "skipped": skipped,
                    "note": "The premises were never satisfied by the sampled inputs."}
        return {
            "status": "survived_fuzzing",
            "tested": tested,
            "skipped": skipped,
            "note": "No counterexample found. Fuzzing cannot verify the claim; use check_logic for a proof.",
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "message": f"Fuzzing failed: {exc}"}
