"""The tool-calling loop against local mock servers that speak the OpenAI and Anthropic wire formats.

These tests check the protocol mechanics (requests, tool calls, tool results, stop conditions).
They do not call any real provider.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from newton_engine import llm_runner
from newton_engine.universal_adapter import get_anthropic_tools

DIMS_ARGS = {"variables": {"F": "M*L*T^-2", "m": "M", "a": "L*T^-2"}, "equation": "F = m*a"}


def _serve(handler_fn):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output quiet
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])).decode())
            seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            status, payload = handler_fn(body, self.path)
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}", seen, server


def _openai_reply(body, _path):
    tool_results = [m for m in body["messages"] if m["role"] == "tool"]
    if not tool_results:
        return 200, {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "check_dimensions", "arguments": json.dumps(DIMS_ARGS)}}]}}]}
    return 200, {"choices": [{"message": {"role": "assistant",
                                          "content": "Not consistent; see the tool result."}}]}


def _anthropic_reply(body, _path):
    has_result = any(isinstance(m["content"], list) and any(b.get("type") == "tool_result" for b in m["content"])
                     for m in body["messages"] if m["role"] == "user")
    if not has_result:
        return 200, {"stop_reason": "tool_use", "content": [{
            "type": "tool_use", "id": "toolu_1", "name": "check_dimensions", "input": DIMS_ARGS}]}
    return 200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Checked with the engine."}]}


def test_openai_compatible_loop_dispatches_tool_and_returns_answer():
    base, seen, server = _serve(_openai_reply)
    try:
        out = llm_runner.run_openai_compatible("Is F = m*a valid?", base_url=base + "/v1", model="test-model",
                                               api_key="k", system="protocol")
    finally:
        server.shutdown()
    assert out["answer"] == "Not consistent; see the tool result."
    assert out["rounds"] == 2
    assert out["tool_calls"][0]["name"] == "check_dimensions"
    assert seen[0]["path"] == "/v1/chat/completions"
    assert seen[0]["headers"]["authorization"] == "Bearer k"
    assert any(t["function"]["name"] == "check_dimensions" for t in seen[0]["body"]["tools"])
    tool_msg = [m for m in seen[1]["body"]["messages"] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["dimensionally_consistent"] is True


def test_anthropic_loop_dispatches_tool_and_returns_answer():
    base, seen, server = _serve(_anthropic_reply)
    try:
        out = llm_runner.run_anthropic("Is F = m*a valid?", base_url=base + "/v1", model="claude-test",
                                       api_key="ak", system="protocol")
    finally:
        server.shutdown()
    assert out["answer"] == "Checked with the engine."
    assert out["tool_calls"][0]["name"] == "check_dimensions"
    assert seen[0]["path"] == "/v1/messages"
    assert seen[0]["headers"]["x-api-key"] == "ak"
    assert seen[0]["headers"]["anthropic-version"] == llm_runner.ANTHROPIC_VERSION
    result_block = seen[1]["body"]["messages"][-1]["content"][0]
    assert result_block["type"] == "tool_result" and result_block["tool_use_id"] == "toolu_1"
    assert json.loads(result_block["content"])["dimensionally_consistent"] is True


def test_http_error_is_reported_clearly():
    base, _seen, server = _serve(lambda b, p: (401, {"error": "bad key"}))
    try:
        with pytest.raises(RuntimeError, match="HTTP 401"):
            llm_runner.run_openai_compatible("x", base_url=base + "/v1", model="m", api_key="wrong")
    finally:
        server.shutdown()


def test_loop_stops_after_max_rounds():
    base, _seen, server = _serve(lambda b, p: (200, {"choices": [{"message": {"role": "assistant", "content": None,
        "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": "check_dimensions", "arguments": json.dumps(DIMS_ARGS)}}]}}]}))
    try:
        out = llm_runner.run_openai_compatible("x", base_url=base + "/v1", model="m", api_key=None, max_rounds=3)
    finally:
        server.shutdown()
    assert out["answer"] is None and out["rounds"] == 3 and "error" in out
    assert len(out["tool_calls"]) == 3


def test_anthropic_tool_schema_uses_input_schema():
    tools = get_anthropic_tools()
    assert len(tools) == 17
    for t in tools:
        assert set(t) == {"name", "description", "input_schema"}
        assert t["input_schema"]["type"] == "object"


def test_cli_requires_model_and_key(monkeypatch):
    monkeypatch.delenv("NEWTON_LLM_MODEL", raising=False)
    monkeypatch.delenv("NEWTON_LLM_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        llm_runner.main(["--preset", "openai", "--prompt", "hi"])
    assert exc.value.code == 2


def test_cli_main_end_to_end_against_mock_openai(monkeypatch, capsys):
    base, _seen, server = _serve(_openai_reply)
    monkeypatch.setenv("NEWTON_LLM_API_KEY", "k")
    try:
        code = llm_runner.main(["--provider", "openai", "--base-url", base + "/v1", "--model", "m",
                                "--prompt", "Is F = m*a valid?"])
    finally:
        server.shutdown()
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["answer"] == "Not consistent; see the tool result."


def test_local_endpoint_needs_no_key(monkeypatch, capsys):
    base, _seen, server = _serve(_openai_reply)
    monkeypatch.delenv("NEWTON_LLM_API_KEY", raising=False)
    try:
        code = llm_runner.main(["--provider", "openai", "--base-url", base + "/v1", "--model", "m", "--prompt", "x"])
    finally:
        server.shutdown()
    assert code == 0
