"""Terminal interface: `newton <command> ...`. Prints JSON. Exit code 1 only on error status."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .critic import generate_falsification_checklist
from .discovery import evaluate_candidate_formulas, search_formulas
from .invariants import check_invariants, discover_linear_invariants
from .universal_adapter import dispatch_tool
from .hypothesis_tree import get_default_ledger
from .law_finder import discover_law, discover_law_nd
from .logic_checker import check_logic, fuzz_logic
from .math_verifier import check_dimensions, verify_math
from .sim_sandbox import run_simulation


def _j(text: str | None, default: Any = None) -> Any:
    return json.loads(text) if text is not None else default


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="newton", description="Newton Engine verification CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("math", help="SymPy exact math")
    m.add_argument("--op", required=True, choices=["simplify", "evaluate", "equivalent", "solve", "diff", "integrate"])
    m.add_argument("--expr", required=True)
    m.add_argument("--target")
    m.add_argument("--var", default="x")

    d = sub.add_parser("dims", help="dimensional consistency")
    d.add_argument("--vars", required=True, help='JSON map, e.g. \'{"F":"M*L*T^-2"}\'')
    d.add_argument("--eq", required=True)

    lg = sub.add_parser("logic", help="Z3 proof or counterexample")
    lg.add_argument("--vars", required=True)
    lg.add_argument("--premises", default="[]")
    lg.add_argument("--claim")

    fz = sub.add_parser("fuzz", help="counterexample search")
    fz.add_argument("--vars", required=True)
    fz.add_argument("--premises", default="[]")
    fz.add_argument("--claim", required=True)
    fz.add_argument("--trials", type=int, default=2000)

    law = sub.add_parser("law", help="1D law discovery")
    law.add_argument("--x", required=True)
    law.add_argument("--y", required=True)

    lawnd = sub.add_parser("law-nd", help="multivariable law discovery")
    lawnd.add_argument("--features", required=True)
    lawnd.add_argument("--target", required=True)

    sim = sub.add_parser("sim", help="run a simulation script")
    sim.add_argument("--code", required=True)
    sim.add_argument("--timeout", type=int, default=10)

    crit = sub.add_parser("critic", help="falsification checklist")
    crit.add_argument("--claim", required=True)
    crit.add_argument("--domain")
    crit.add_argument("--assumptions", default="[]")

    disc = sub.add_parser("search", help="search_formulas: enumerate formulas over features, validate on held-out rows")
    disc.add_argument("--features", required=True)
    disc.add_argument("--target", required=True)
    disc.add_argument("--units", help='JSON map of feature -> unit, e.g. \'{"m1":"M"}\'')
    disc.add_argument("--target-units")
    disc.add_argument("--max-size", type=int, default=5)
    disc.add_argument("--time-limit", type=float, default=30.0)
    disc.add_argument("--log", action="store_true", help="record results in the ledger")

    ev = sub.add_parser("candidates", help="evaluate_candidate_formulas: test formulas you propose")
    ev.add_argument("--candidates", required=True, help='JSON list, e.g. \'["m1*m2/r**2"]\'')
    ev.add_argument("--features", required=True)
    ev.add_argument("--target", required=True)
    ev.add_argument("--units")
    ev.add_argument("--target-units")
    ev.add_argument("--log", action="store_true", help="record results in the ledger")

    led = sub.add_parser("ledger", help="discovery ledger")
    led_sub = led.add_subparsers(dest="action", required=True)
    led_sub.add_parser("list")
    log = led_sub.add_parser("log")
    log.add_argument("--title", required=True)
    log.add_argument("--claim", required=True)
    log.add_argument("--assumptions", default="[]")
    log.add_argument("--predictions", default="[]")
    log.add_argument("--parent")
    upd = led_sub.add_parser("update")
    upd.add_argument("--id", required=True)
    upd.add_argument("--status", required=True, choices=["proposed", "verified", "survived_testing", "falsified"])
    upd.add_argument("--note", required=True)
    led_sub.add_parser("tree", help="nested view by parent_id")
    led_sub.add_parser("survivors", help="root-to-hypothesis paths that survived")
    comp = led_sub.add_parser("competing", help="rivals sharing a parent")
    comp.add_argument("--id", required=True)

    call = sub.add_parser("call", help="run any registry tool by name, e.g. newton call verify_math --args '{...}'")
    call.add_argument("tool")
    call.add_argument("--args", default="{}", help="JSON object of arguments")

    inv = sub.add_parser("invariants", help="quantities constant along a trajectory")
    inv_sub = inv.add_subparsers(dest="action", required=True)
    ic = inv_sub.add_parser("check", help="test candidate expressions")
    ic.add_argument("--trajectory", required=True, help='JSON map of series, e.g. \'{"x":[...],"v":[...]}\'')
    ic.add_argument("--candidates", required=True)
    ic.add_argument("--rel-tol", type=float, default=1e-6)
    ifind = inv_sub.add_parser("find", help="search linear combinations that stay constant")
    ifind.add_argument("--trajectory", required=True)
    ifind.add_argument("--basis")
    ifind.add_argument("--max-terms", type=int, default=3)
    ifind.add_argument("--tol", type=float, default=1e-5)
    return p


def _dispatch(a: argparse.Namespace) -> dict[str, Any]:
    if a.cmd == "math":
        return verify_math(a.op, a.expr, target=a.target, variable=a.var)
    if a.cmd == "dims":
        return check_dimensions(_j(a.vars), a.eq)
    if a.cmd == "logic":
        return check_logic(_j(a.vars), _j(a.premises, []), a.claim)
    if a.cmd == "fuzz":
        return fuzz_logic(_j(a.vars), _j(a.premises, []), a.claim, trials=a.trials)
    if a.cmd == "law":
        return discover_law(_j(a.x), _j(a.y))
    if a.cmd == "law-nd":
        return discover_law_nd(_j(a.features), _j(a.target))
    if a.cmd == "sim":
        return run_simulation(a.code, timeout_seconds=a.timeout)
    if a.cmd == "critic":
        return generate_falsification_checklist(a.claim, a.domain, _j(a.assumptions, []))
    if a.cmd == "search":
        return search_formulas(_j(a.features), _j(a.target), _j(a.units), a.target_units,
                               max_size=a.max_size, time_limit=a.time_limit, log_to_ledger=a.log)
    if a.cmd == "candidates":
        return evaluate_candidate_formulas(_j(a.candidates), _j(a.features), _j(a.target),
                                           _j(a.units), a.target_units, log_to_ledger=a.log)
    if a.cmd == "call":
        return dispatch_tool(a.tool, a.args)
    if a.cmd == "invariants":
        if a.action == "check":
            return check_invariants(_j(a.trajectory), _j(a.candidates), rel_tol=a.rel_tol)
        return discover_linear_invariants(_j(a.trajectory), basis=_j(a.basis), max_terms=a.max_terms, tol=a.tol)
    if a.cmd == "ledger":
        ledger = get_default_ledger()
        if a.action == "tree":
            return ledger.get_tree()
        if a.action == "survivors":
            return ledger.surviving_paths()
        if a.action == "competing":
            return ledger.competing(a.id)
        if a.action == "list":
            return ledger.get_ledger()
        if a.action == "log":
            return ledger.log_hypothesis(a.title, a.claim, _j(a.assumptions, []), _j(a.predictions, []), a.parent)
        return ledger.update_hypothesis(a.id, a.status, a.note)
    return {"status": "error", "message": f"unknown command {a.cmd}"}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = _dispatch(args)
    except json.JSONDecodeError as exc:
        result = {"status": "error", "message": f"invalid JSON argument: {exc}"}
    print(json.dumps(result, indent=2, default=str))
    return 1 if result.get("status") == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
