"""Gemini API agent wired to Newton Engine tools.

Setup:  pip install -e ".[api]" google-genai
        export GEMINI_API_KEY=...
Run:    python examples/gemini_agent.py
Model name may need updating to one your account has access to.

Status: the tool declarations are checked offline against google-genai's types. This script has NOT
been run against the live Gemini API in this repo's tests.
"""

from pathlib import Path

from google import genai
from google.genai import types

from newton_engine.universal_adapter import dispatch_tool, get_gemini_declarations

MODEL = "gemini-2.5-pro"
MAX_TOOL_ROUNDS = 10

protocol = Path(__file__).resolve().parents[1].joinpath("PROTOCOL.md").read_text(encoding="utf-8")

client = genai.Client()
config = types.GenerateContentConfig(
    system_instruction=protocol,
    tools=[types.Tool(function_declarations=get_gemini_declarations())],
)
chat = client.chats.create(model=MODEL, config=config)

question = (
    "Is F = m*v + t dimensionally valid? "
    "Then fit a law to x=[1,2,3,4], y=[100,25,11.1111111,6.25] and test it."
)
response = chat.send_message(question)

for _ in range(MAX_TOOL_ROUNDS):
    if not response.function_calls:
        break
    parts = []
    for call in response.function_calls:
        result = dispatch_tool(call.name, dict(call.args))
        parts.append(types.Part.from_function_response(name=call.name, response=result))
    response = chat.send_message(parts)

print(response.text)
