# Attach Newton Engine to a chat

Pick the route that matches your chat. Everything below uses the repo's own files. The repo is https://github.com/QJMotsamai/Newton-s-Brain.

## Route A: the chat can run shell commands (Claude Code, Codex, Cursor agent, any agent with a terminal)

Paste this into the chat:

> Clone https://github.com/QJMotsamai/Newton-s-Brain, then `cd` into it. Run `pip install -e ".[api,dev]"`. Read `PROTOCOL.md` and `AGENTS.md` and follow them for all math, unit, logic, and data-fitting work. Run every such check with the `newton` CLI (for example `newton dims`, `newton candidates`, `newton search`) or `newton-agent`, and quote the output.

Everything the engine produces (results and the ledger) stays in that chat's session and in the cloned folder.

## Route B: the chat has MCP support (Claude Desktop, Cursor, Windsurf, and other MCP clients)

1. Install once: `pip install -e ".[api]"` inside the cloned folder.
2. Add the server to your client. The config is in `examples/mcp_client_config.json`. For Claude Desktop, put the `newton-engine` entry under `mcpServers` in `claude_desktop_config.json`. For Cursor, put it in `.cursor/mcp.json`.
3. Restart the client. The engine's 17 tools and its `newton://protocol` and `newton://ledger` resources appear in the client.

For a remote server, run `newton-engine --transport streamable-http --host 0.0.0.0 --port 8000` (or `--transport sse`), and point the client at `http://<host>:8000/mcp` (or `/sse`).

## Route C: the chat has no shell and no MCP (ChatGPT, Claude, Gemini, Grok, DeepSeek, Qwen, Llama web chats)

1. Attach `newton_bundle.py` and `PROTOCOL.md` to the chat. Attaching the whole zip works too.
2. Paste this into the chat:

> Use the attached `newton_bundle.py` for every math, unit, logic, and fitting check. Run it in your Python sandbox with `python newton_bundle.py --selftest` first. Then import its functions and run the checks. Quote the output. Follow the attached `PROTOCOL.md`.

Nothing is installed and nothing is stored outside the chat. The bundle uses only the standard library.

## Route D: a Custom GPT or any HTTP agent

1. Install with `pip install -e ".[api]"`, then run `uvicorn newton_engine.api_server:app --host 0.0.0.0 --port 8000` on a host you control. Set `NEWTON_API_KEY` first.
2. Import `http://<host>:8000/openapi.json` as the Action schema. Use API-key authentication with the header `X-API-Key`.
3. The simulation endpoint is off until `NEWTON_ENABLE_SIMULATION=1` is set.

## Short custom-instructions text

Chat custom instructions have a length limit, so use this short version. Attach `PROTOCOL.md` for the full protocol.

> Follow the Newton Engine protocol for math, units, logic, and data fitting. Do not compute non-trivial math, unit checks, proofs, or formula fits mentally. Run them with the newton tools (MCP, the bundle in your Python sandbox, or the CLI) and quote the output. Label claims as verified, consistent, survived_fuzzing, survived_testing, fitted, found, conserved, falsified, or unverified. A formula that survives holdout testing is a hypothesis until it predicts new data. Record every hypothesis, including failed ones. If you cannot execute code, mark results [UNVERIFIED - REQUIRES EXECUTION].

## What the engine does not do

- It checks math, units, logic, simulations, and formulas against data. It does not establish physical truth.
- Formula search covers only the features you supply and the grammar in the README.
