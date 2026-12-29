"""RAW_TOOL_SPECS is the single tool registry. CLI, MCP, API, and adapters must match it."""

import asyncio
import json
import subprocess
import sys

from newton_engine.universal_adapter import HANDLERS, RAW_TOOL_SPECS, dispatch_tool, get_gemini_declarations

# Route for each tool in the HTTP API (see api_server.py).
API_ROUTES = {
    "verify_math": "/verify_math", "check_dimensions": "/check_dimensions", "check_logic": "/check_logic",
    "fuzz_logic": "/fuzz_logic", "discover_law": "/discover_law", "discover_law_nd": "/discover_law_nd",
    "run_simulation": "/run_simulation", "adversarial_audit_plan": "/adversarial_audit_plan",
    "log_hypothesis": "/ledger/hypotheses", "update_hypothesis": "/ledger/hypotheses/{hypothesis_id}/status",
    "get_discovery_ledger": "/ledger", "get_hypothesis_tree": "/ledger/tree",
    "get_surviving_paths": "/ledger/survivors", "search_formulas": "/search_formulas",
    "evaluate_candidate_formulas": "/evaluate_candidate_formulas", "check_invariants": "/check_invariants",
    "discover_invariants": "/discover_invariants",
}


def _names():
    return [s["name"] for s in RAW_TOOL_SPECS]


def test_registry_names_are_unique_and_have_handlers():
    names = _names()
    assert len(names) == len(set(names))
    assert set(names) == set(HANDLERS)


def test_every_spec_has_object_schema_and_description():
    for spec in RAW_TOOL_SPECS:
        assert spec["description"].strip(), spec["name"]
        assert spec["parameters"]["type"] == "object", spec["name"]


def test_gemini_declarations_match_registry():
    assert [d["name"] for d in get_gemini_declarations()] == _names()


def test_api_routes_cover_every_tool():
    from newton_engine.api_server import app
    paths = {getattr(r, "path", None) for r in app.routes}
    assert set(API_ROUTES) == set(_names())
    for tool, route in API_ROUTES.items():
        assert route in paths, f"{tool} has no API route {route}"


def test_mcp_tools_match_registry():
    from newton_engine.mcp_server import mcp
    tools = asyncio.run(mcp.list_tools())
    assert {t.name for t in tools} == set(_names())
    assert len(tools) == len(RAW_TOOL_SPECS)


def test_mcp_call_returns_engine_result():
    from newton_engine.mcp_server import mcp
    out = asyncio.run(mcp.call_tool("check_dimensions", {
        "variables": {"F": "M*L*T^-2", "m": "M", "a": "L*T^-2"}, "equation": "F = m*a"}))
    text = out[0].text
    assert json.loads(text)["dimensionally_consistent"] is True


def test_dispatch_unknown_tool_is_error():
    assert dispatch_tool("no_such_tool", "{}")["status"] == "error"


def test_cli_call_runs_registry_tool():
    proc = subprocess.run(
        [sys.executable, "-m", "newton_engine.cli", "call", "check_dimensions", "--args",
         json.dumps({"variables": {"m": "M", "v": "L*T^-1"}, "equation": "m = m + v"})],
        capture_output=True, text=True, timeout=120,
    )
    # A falsified claim is a valid answer, so exit code stays 0. Only status "error" exits 1.
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["dimensionally_consistent"] is False
