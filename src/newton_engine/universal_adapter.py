"""Provider-neutral tool schemas and a single dispatcher.

get_openai_tools()        -> OpenAI-compatible tools (OpenAI, Groq, OpenRouter, Ollama, vLLM, ...)
get_gemini_declarations() -> FunctionDeclaration dicts for google-genai
dispatch_tool(name, args) -> runs any of the tools above and returns a JSON-safe dict

The Gemini and OpenAI-compatible schemas have not been tested against live APIs in this repo.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .critic import generate_falsification_checklist
from .discovery import evaluate_candidate_formulas, search_formulas
from .invariants import check_invariants, discover_linear_invariants
from .hypothesis_tree import get_default_ledger
from .law_finder import discover_law, discover_law_nd
from .logic_checker import check_logic, fuzz_logic
from .math_verifier import check_dimensions, verify_math
from .sim_sandbox import run_simulation

RAW_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "verify_math",
        "description": "Exact symbolic or numerical math via SymPy (simplify, evaluate, equivalent, solve, diff, integrate).",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {"type": "string",
                              "enum": ["simplify", "evaluate", "equivalent", "solve", "diff", "integrate"]},
                "expression": {"type": "string", "description": "Math expression, e.g. '(x + 1)**2'."},
                "target": {"type": "string", "description": "Second expression when operation='equivalent'."},
                "variable": {"type": "string", "description": "Variable name (default 'x')."},
            },
            "required": ["operation", "expression"],
        },
    },
    {
        "name": "check_dimensions",
        "description": "Check unit consistency of an equation using SI base dimensions (M, L, T, I, Theta, N, J, or '1'). Necessary condition only.",
        "parameters": {
            "type": "object",
            "properties": {
                "variables": {"type": "object",
                              "description": "Map of variable name to unit string, e.g. {\"F\": \"M*L*T^-2\"}."},
                "equation": {"type": "string", "description": "Equation with '=', e.g. 'F = m * a'."},
            },
            "required": ["variables", "equation"],
        },
    },
    {
        "name": "check_logic",
        "description": "Prove with Z3 that a claim follows from premises, or return a counterexample.",
        "parameters": {
            "type": "object",
            "properties": {
                "variables": {"type": "object", "description": "Map of symbol to 'int' | 'real' | 'bool'."},
                "premises": {"type": "array", "items": {"type": "string"}},
                "claim": {"type": "string", "description": "Conclusion to prove or falsify."},
            },
            "required": ["variables", "premises"],
        },
    },
    {
        "name": "fuzz_logic",
        "description": "Search edge cases and random inputs for a counterexample. Can falsify, cannot verify.",
        "parameters": {
            "type": "object",
            "properties": {
                "variables": {"type": "object", "description": "Map of symbol to 'int' | 'float' | 'bool'."},
                "premises": {"type": "array", "items": {"type": "string"}},
                "claim": {"type": "string"},
                "trials": {"type": "integer"},
            },
            "required": ["variables", "claim"],
        },
    },
    {
        "name": "discover_law",
        "description": "Fit y = f(x) with several families (constant, linear, quadratic, power, exponential), ranked by BIC.",
        "parameters": {
            "type": "object",
            "properties": {
                "x_values": {"type": "array", "items": {"type": "number"}},
                "y_values": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["x_values", "y_values"],
        },
    },
    {
        "name": "discover_law_nd",
        "description": "Fit a target from several features with linear and multiplicative power-law models, ranked by BIC.",
        "parameters": {
            "type": "object",
            "properties": {
                "features": {"type": "object", "description": "Map of variable name to list of numbers."},
                "target": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["features", "target"],
        },
    },
    {
        "name": "run_simulation",
        "description": "Run a Python simulation script (pure Python / NumPy) in a subprocess and return stdout and stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "timeout_seconds": {"type": "integer"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "search_formulas",
        "description": "Systematically search formulas over the given features, ranked by BIC after held-out validation. Cannot invent new variables.",
        "parameters": {
            "type": "object",
            "properties": {
                "features": {"type": "object", "description": "Map of feature name to list of numbers."},
                "target": {"type": "array", "items": {"type": "number"}},
                "units": {"type": "object", "description": "Optional map of feature name to unit string."},
                "target_units": {"type": "string"},
                "max_size": {"type": "integer", "description": "1 to 7 nodes. Default 5."},
                "time_limit": {"type": "number"},
            },
            "required": ["features", "target"],
        },
    },
    {
        "name": "evaluate_candidate_formulas",
        "description": "Test proposed formula strings against data: units, data domain, held-out fit, and domain probing.",
        "parameters": {
            "type": "object",
            "properties": {
                "candidates": {"type": "array", "items": {"type": "string"}},
                "features": {"type": "object"},
                "target": {"type": "array", "items": {"type": "number"}},
                "units": {"type": "object"},
                "target_units": {"type": "string"},
            },
            "required": ["candidates", "features", "target"],
        },
    },
    {
        "name": "check_invariants",
        "description": "Test whether candidate expressions stay constant along a trajectory (time series per variable).",
        "parameters": {
            "type": "object",
            "properties": {
                "trajectory": {"type": "object", "description": "Map of variable name to list of numbers over time."},
                "candidates": {"type": "array", "items": {"type": "string"}},
                "rel_tol": {"type": "number"},
            },
            "required": ["trajectory", "candidates"],
        },
    },
    {
        "name": "discover_invariants",
        "description": "Search linear combinations of basis terms that are constant over a trajectory.",
        "parameters": {
            "type": "object",
            "properties": {
                "trajectory": {"type": "object"},
                "basis": {"type": "array", "items": {"type": "string"}},
                "max_terms": {"type": "integer"},
                "tol": {"type": "number"},
            },
            "required": ["trajectory"],
        },
    },
    {
        "name": "get_hypothesis_tree",
        "description": "Ledger as a tree nested by parent_id; rivals are siblings.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_surviving_paths",
        "description": "Root-to-hypothesis chains for every verified or survived hypothesis.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "adversarial_audit_plan",
        "description": "Generate a falsification checklist for a claim.",
        "parameters": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "domain": {"type": "string", "description": "physics | math | logic | simulation | empirical | general"},
                "assumptions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["claim"],
        },
    },
    {
        "name": "log_hypothesis",
        "description": "Record a hypothesis in the persistent discovery ledger.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "claim": {"type": "string"},
                "assumptions_questioned": {"type": "array", "items": {"type": "string"}},
                "risky_predictions": {"type": "array", "items": {"type": "string"}},
                "parent_id": {"type": "string"},
            },
            "required": ["title", "claim"],
        },
    },
    {
        "name": "update_hypothesis",
        "description": "Update a hypothesis status with evidence. Failures stay in the ledger.",
        "parameters": {
            "type": "object",
            "properties": {
                "hypothesis_id": {"type": "string"},
                "status": {"type": "string",
                           "enum": ["proposed", "verified", "survived_testing", "falsified"]},
                "evidence_note": {"type": "string"},
            },
            "required": ["hypothesis_id", "status", "evidence_note"],
        },
    },
    {
        "name": "get_discovery_ledger",
        "description": "Retrieve all logged hypotheses and their status history.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def get_openai_tools() -> list[dict[str, Any]]:
    return [{"type": "function", "function": spec} for spec in RAW_TOOL_SPECS]


def get_gemini_declarations() -> list[dict[str, Any]]:
    return [dict(spec) for spec in RAW_TOOL_SPECS]


def get_anthropic_tools() -> list[dict[str, Any]]:
    """Anthropic Messages API format: name, description, input_schema."""
    return [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"]}
            for s in RAW_TOOL_SPECS]


# One handler per RAW_TOOL_SPECS entry. tests/test_registry.py checks that the two sets match.
HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "verify_math": lambda a: verify_math(**a),
    "check_dimensions": lambda a: check_dimensions(**a),
    "check_logic": lambda a: check_logic(**a),
    "fuzz_logic": lambda a: fuzz_logic(**a),
    "discover_law": lambda a: discover_law(**a),
    "discover_law_nd": lambda a: discover_law_nd(**a),
    "run_simulation": lambda a: run_simulation(**a),
    "adversarial_audit_plan": lambda a: generate_falsification_checklist(**a),
    "log_hypothesis": lambda a: get_default_ledger().log_hypothesis(**a),
    "update_hypothesis": lambda a: get_default_ledger().update_hypothesis(
        a["hypothesis_id"], a["status"], a["evidence_note"]),
    "get_discovery_ledger": lambda _a: get_default_ledger().get_ledger(),
    "get_hypothesis_tree": lambda _a: get_default_ledger().get_tree(),
    "get_surviving_paths": lambda _a: get_default_ledger().surviving_paths(),
    "search_formulas": lambda a: search_formulas(**a),
    "evaluate_candidate_formulas": lambda a: evaluate_candidate_formulas(**a),
    "check_invariants": lambda a: check_invariants(**a),
    "discover_invariants": lambda a: discover_linear_invariants(**a),
}


def dispatch_tool(name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
    """Execute any newton-engine tool call. Unknown names and bad arguments return an error dict."""
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
    except json.JSONDecodeError as exc:
        return {"status": "error", "message": f"arguments are not valid JSON: {exc}"}

    if name not in HANDLERS:
        return {"status": "error", "message": f"Unknown tool '{name}'."}
    try:
        return HANDLERS[name](args)
    except TypeError as exc:
        return {"status": "error", "message": f"bad arguments for '{name}': {exc}"}
