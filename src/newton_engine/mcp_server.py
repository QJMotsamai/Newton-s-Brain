"""MCP server exposing Newton Engine tools, resources, and a discovery prompt.

Local:   newton-engine                                  (stdio: Claude Desktop, Cursor, Windsurf)
Remote:  newton-engine --transport streamable-http --host 0.0.0.0 --port 8000

Requires the `mcp` package, version 1.x (FastMCP API).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP

from . import __version__
from .hypothesis_tree import get_default_ledger
from .universal_adapter import RAW_TOOL_SPECS, dispatch_tool

mcp = FastMCP("newton-engine")


# Tools come from RAW_TOOL_SPECS, the one registry shared with the CLI, API, and adapters.
_JSON_TO_PY: dict[str, Any] = {"string": str, "number": float, "integer": int, "boolean": bool,
                               "array": list, "object": dict}


def _signature_for(spec: dict[str, Any]) -> inspect.Signature:
    schema = spec.get("parameters", {})
    required = set(schema.get("required", []))
    params = []
    for pname, pschema in schema.get("properties", {}).items():
        base = _JSON_TO_PY.get(pschema.get("type"), Any)
        if pname in required:
            params.append(inspect.Parameter(pname, inspect.Parameter.KEYWORD_ONLY, annotation=base))
        else:
            params.append(inspect.Parameter(pname, inspect.Parameter.KEYWORD_ONLY, default=None,
                                            annotation=Optional[base]))
    return inspect.Signature(params)


def _make_tool(spec: dict[str, Any]):
    name = spec["name"]

    def tool(**kwargs: Any) -> dict:
        args = {k: v for k, v in kwargs.items() if v is not None}
        return dispatch_tool(name, args)

    tool.__name__ = name
    tool.__doc__ = spec["description"]
    tool.__signature__ = _signature_for(spec)  # type: ignore[attr-defined]
    return tool


for _spec in RAW_TOOL_SPECS:
    mcp.add_tool(_make_tool(_spec), name=_spec["name"], description=_spec["description"])


def _protocol_text() -> str:
    candidates: list[Path] = []
    if os.environ.get("NEWTON_PROTOCOL_PATH"):
        candidates.append(Path(os.environ["NEWTON_PROTOCOL_PATH"]))
    here = Path(__file__).resolve()
    candidates += [parent / "PROTOCOL.md" for parent in here.parents]
    candidates.append(Path.cwd() / "PROTOCOL.md")
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return "PROTOCOL.md not found. Set NEWTON_PROTOCOL_PATH to its location."


@mcp.resource("newton://protocol")
def protocol_resource() -> str:
    """The discovery protocol that agents must follow."""
    return _protocol_text()


@mcp.resource("newton://ledger")
def ledger_resource() -> str:
    """Live discovery ledger as JSON."""
    return json.dumps(get_default_ledger().get_ledger(), indent=2)


@mcp.prompt()
def discovery_loop(claim: str) -> str:
    """Run the Newton discovery loop on a claim."""
    return (
        "Follow the Newton Engine protocol (resource newton://protocol).\n"
        f"Claim under test: {claim}\n"
        "1. Separate observations from inherited assumptions.\n"
        "2. Propose at least two hypotheses, one unconventional.\n"
        "3. State a risky prediction for each.\n"
        "4. Try to break the favourite with check_dimensions, verify_math, fuzz_logic, check_logic, "
        "and adversarial_audit_plan.\n"
        "5. Log every hypothesis and its outcome in the ledger.\n"
        "6. End with the epistemic audit table. Use only the tags in the protocol."
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="newton-engine", description=f"Newton Engine MCP server v{__version__}")
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="bind address for HTTP transports")
    parser.add_argument("--port", type=int, default=8000, help="port for HTTP transports")
    args = parser.parse_args(argv)
    if args.transport != "stdio":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
