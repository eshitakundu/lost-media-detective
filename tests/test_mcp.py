import sys
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters, stdio_client

import mcp_server
from main import UserError
from src.schemas import Candidate, Clues, Investigation

RESULT = Investigation(
    memory="blue dog",
    status="not found yet",
    clues=Clues(keywords=["dog"]),
    clues_from="model",
    judged_by="rules",
    candidates=[Candidate(title="Blue Dog", url="https://example.org/1")],
    question="Which country?",
)


def call(target, memory):
    async def go():
        async with Client(target) as client:
            tools = await client.list_tools()
            return tools.tools, await client.call_tool("identify_media", {"memory": memory})

    return anyio.run(go)


def test_tool_returns_structured_investigation(monkeypatch):
    monkeypatch.setattr(mcp_server, "identify", lambda memory: RESULT)
    tools, result = call(mcp_server.server, "blue dog")
    assert [tool.name for tool in tools] == ["identify_media"]
    assert "not found yet" in tools[0].description and "candidates[].url" in tools[0].description
    assert not result.is_error
    assert Investigation.model_validate(result.structured_content) == RESULT


def test_user_error_reaches_the_caller(monkeypatch):
    def fail(memory):
        raise UserError("OPENROUTER_API_KEY is missing.")

    monkeypatch.setattr(mcp_server, "identify", fail)
    _, result = call(mcp_server.server, "blue dog")
    assert result.is_error
    assert "OPENROUTER_API_KEY is missing." in result.content[0].text


def test_real_stdio_server_speaks_the_protocol():
    # An empty memory is refused before any model or search is touched.
    script = Path(mcp_server.__file__)
    server = StdioServerParameters(command=sys.executable, args=[str(script)])
    tools, result = call(stdio_client(server), " ")
    assert [tool.name for tool in tools] == ["identify_media"]
    assert result.is_error and "memory is empty" in result.content[0].text
