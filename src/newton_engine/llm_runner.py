"""Run a tool-calling loop against any LLM endpoint. Standard library only, no vendor SDK.

Two wire formats cover almost every provider:

- openai:    POST {base_url}/chat/completions with `tools` (OpenAI, xAI Grok, DeepSeek, Qwen/DashScope,
             Groq, Ollama, LM Studio, vLLM, and Google Gemini's OpenAI-compatible endpoint).
- anthropic: POST {base_url}/messages with `tools` (Anthropic Claude).

Every model call that asks for a tool is answered with `dispatch_tool`, so the engine's results are
the only source of tool output. The protocol (PROTOCOL.md) is sent as the system prompt.

Usage:
  NEWTON_LLM_API_KEY=... python -m newton_engine.llm_runner --provider openai \
      --base-url https://api.openai.com/v1 --model <model> --prompt "Is F = m*v + t dimensionally valid?"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .universal_adapter import dispatch_tool, get_anthropic_tools, get_openai_tools

ANTHROPIC_VERSION = "2023-06-01"

# Base URLs for common providers. Check each provider's docs; these were not called live here.
PRESETS: dict[str, dict[str, str]] = {
    "openai": {"provider": "openai", "base_url": "https://api.openai.com/v1"},
    "xai": {"provider": "openai", "base_url": "https://api.x.ai/v1"},
    "deepseek": {"provider": "openai", "base_url": "https://api.deepseek.com/v1"},
    "qwen": {"provider": "openai", "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"},
    "groq": {"provider": "openai", "base_url": "https://api.groq.com/openai/v1"},
    "gemini": {"provider": "openai", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"},
    "ollama": {"provider": "openai", "base_url": "http://localhost:11434/v1"},
    "anthropic": {"provider": "anthropic", "base_url": "https://api.anthropic.com/v1"},
}


def load_protocol() -> str:
    candidates: list[Path] = []
    if os.environ.get("NEWTON_PROTOCOL_PATH"):
        candidates.append(Path(os.environ["NEWTON_PROTOCOL_PATH"]))
    here = Path(__file__).resolve()
    candidates += [parent / "PROTOCOL.md" for parent in here.parents]
    candidates.append(Path.cwd() / "PROTOCOL.md")
    for path in candidates:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return "Use the Newton Engine tools for every math, unit, logic, and data-fitting claim. Report tool output exactly."


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"content-type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"LLM endpoint returned HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"cannot reach LLM endpoint {url}: {exc.reason}") from None


def _result_text(result: dict[str, Any]) -> str:
    return json.dumps(result, default=str)


def run_openai_compatible(prompt: str, *, base_url: str, model: str, api_key: Optional[str],
                          system: Optional[str] = None, max_rounds: int = 10, timeout: float = 120.0,
                          extra_headers: Optional[dict[str, str]] = None) -> dict[str, Any]:
    headers = dict(extra_headers or {})
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    messages: list[dict[str, Any]] = []
    messages.append({"role": "system", "content": system or load_protocol()})
    messages.append({"role": "user", "content": prompt})
    tools = get_openai_tools()
    calls_log: list[dict[str, Any]] = []
    url = base_url.rstrip("/") + "/chat/completions"
    for rounds in range(1, max_rounds + 1):
        resp = _post_json(url, {"model": model, "messages": messages, "tools": tools}, headers, timeout)
        message = resp["choices"][0]["message"]
        tool_calls = message.get("tool_calls") or []
        messages.append({k: v for k, v in message.items() if k in ("role", "content", "tool_calls")})
        if not tool_calls:
            return {"answer": message.get("content") or "", "tool_calls": calls_log, "rounds": rounds}
        for call in tool_calls:
            fn = call["function"]
            result = dispatch_tool(fn["name"], fn.get("arguments") or "{}")
            calls_log.append({"name": fn["name"], "arguments": fn.get("arguments"), "status": result.get("status")})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": _result_text(result)})
    return {"answer": None, "tool_calls": calls_log, "rounds": max_rounds,
            "error": f"stopped after {max_rounds} tool rounds without a final answer"}


def run_anthropic(prompt: str, *, base_url: str, model: str, api_key: str, system: Optional[str] = None,
                  max_rounds: int = 10, timeout: float = 120.0, max_tokens: int = 4096) -> dict[str, Any]:
    headers = {"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION}
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    tools = get_anthropic_tools()
    calls_log: list[dict[str, Any]] = []
    url = base_url.rstrip("/") + "/messages"
    for rounds in range(1, max_rounds + 1):
        resp = _post_json(url, {"model": model, "max_tokens": max_tokens, "system": system or load_protocol(),
                                "messages": messages, "tools": tools}, headers, timeout)
        blocks = resp.get("content") or []
        messages.append({"role": "assistant", "content": blocks})
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        if not uses:
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            return {"answer": text, "tool_calls": calls_log, "rounds": rounds}
        results = []
        for use in uses:
            result = dispatch_tool(use["name"], use.get("input") or {})
            calls_log.append({"name": use["name"], "arguments": use.get("input"), "status": result.get("status")})
            results.append({"type": "tool_result", "tool_use_id": use["id"], "content": _result_text(result)})
        messages.append({"role": "user", "content": results})
    return {"answer": None, "tool_calls": calls_log, "rounds": max_rounds,
            "error": f"stopped after {max_rounds} tool rounds without a final answer"}


def run(prompt: str, *, provider: str, base_url: str, model: str, api_key: Optional[str],
        max_rounds: int = 10) -> dict[str, Any]:
    if provider == "anthropic":
        if not api_key:
            raise ValueError("anthropic needs an API key (NEWTON_LLM_API_KEY)")
        return run_anthropic(prompt, base_url=base_url, model=model, api_key=api_key, max_rounds=max_rounds)
    if provider == "openai":
        return run_openai_compatible(prompt, base_url=base_url, model=model, api_key=api_key, max_rounds=max_rounds)
    raise ValueError(f"unknown provider '{provider}': use openai or anthropic")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="newton-agent",
                                     description="Run Newton Engine tools with any OpenAI-compatible or Anthropic model.")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="provider preset (sets provider and base URL)")
    parser.add_argument("--provider", choices=["openai", "anthropic"])
    parser.add_argument("--base-url")
    parser.add_argument("--model", default=os.environ.get("NEWTON_LLM_MODEL"))
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-rounds", type=int, default=10)
    a = parser.parse_args(argv)
    cfg = dict(PRESETS[a.preset]) if a.preset else {}
    provider = a.provider or cfg.get("provider")
    base_url = a.base_url or cfg.get("base_url")
    if not provider or not base_url or not a.model:
        parser.error("need --preset (or --provider and --base-url), and --model or NEWTON_LLM_MODEL")
    api_key = os.environ.get("NEWTON_LLM_API_KEY")
    local = any(h in base_url for h in ("localhost", "127.0.0.1"))
    if not api_key and not local:
        parser.error("set NEWTON_LLM_API_KEY (a local endpoint such as Ollama does not need one)")
    try:
        result = run(a.prompt, provider=provider, base_url=base_url, model=a.model,
                     api_key=api_key, max_rounds=a.max_rounds)
    except (RuntimeError, ValueError, KeyError, IndexError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, default=str))
    return 1 if result.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
