"""The MCP server exposes the agent's tools; the agent gets identical results through it (in-process MCP client)."""
import asyncio

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from finrag.mcp_client import McpToolBox  # noqa: E402
from finrag.mcp_server import build_server  # noqa: E402
from finrag.native_agent import TOOL_SPECS, NativeAgent  # noqa: E402
from finrag.tools import ToolBox, ToolError  # noqa: E402

from test_bedrock import ScriptedConverse, use  # noqa: E402


@pytest.fixture
def local(retriever, docs):
    return ToolBox(retriever, docs)


@pytest.fixture
def remote(local, docs):
    box = McpToolBox(build_server(local), docs)
    yield box
    box.close()


def test_server_lists_the_agent_tools_with_the_same_arguments(local):
    async def tools():
        async with Client(build_server(local)) as client:
            return (await client.list_tools()).tools

    served = {t.name: t.input_schema for t in asyncio.run(tools())}
    agent = {s["name"]: s["inputSchema"]["json"] for s in TOOL_SPECS if s["name"] != "final_answer"}
    assert set(served) == set(agent)
    for name, schema in agent.items():
        assert set(served[name]["properties"]) == set(schema["properties"]), name
        assert set(served[name].get("required", [])) == set(schema.get("required", [])), name


def test_tool_results_through_mcp_equal_the_local_ones(local, remote):
    calls = [("search_corpus", {"query": "capital expenditure", "k": 2}),
             ("search_corpus", {"query": "revenue", "doc_id": "BETA_2023_10K"}),
             ("read_page", {"doc_id": "ACME_2022_10K", "page": 2}),
             ("get_document_info", {"doc_id": "GAMMA_2023Q2_10Q"}),
             ("list_documents", {"company": "acme"}),
             ("calculate", {"expression": "(1577 - 1373) / 1373 * 100"})]
    for name, args in calls:
        assert remote.run(name, args) == local.run(name, args), name
    assert remote.search("dividend", 10, ["GAMMA_2023Q2_10Q"]) == local.search("dividend", 10, ["GAMMA_2023Q2_10Q"])


def test_tool_errors_come_back_with_their_message(remote):
    with pytest.raises(ToolError, match="unknown doc_id"):
        remote.run("read_page", {"doc_id": "NOPE", "page": 1})
    with pytest.raises(ToolError, match="only arithmetic"):
        remote.run("calculate", {"expression": "__import__('os')"})
    with pytest.raises(ToolError, match="not in the index"):
        remote.run("read_page", {"doc_id": "ACME_2022_10K", "page": 99})


def script():
    return [[use(1, "search_corpus", query="capital expenditure")],
            [use(2, "read_page", doc_id="ACME_2022_10K", page=2)],
            [use(3, "calculate", expression="(1577 - 1373) / 1373 * 100")],
            [use(4, "final_answer", answer="Capex grew by about 14.9% in FY2022.", sources=["ACME_2022_10K"])]]


def test_the_agent_sends_the_model_the_same_messages_with_mcp_tools(local, remote):
    runs = []
    for box in (local, remote):
        client = ScriptedConverse(script())
        r = NativeAgent(client, box, seed_k=3).run("How much did ACME's capex grow in 2022?", doc_ids=["ACME_2022_10K"])
        runs.append((client.sent, r.answer, r.steps))
    assert runs[0] == runs[1]
    assert remote.calls == 4            # the seed search, search_corpus, read_page and calculate went over MCP


def test_a_server_that_does_not_start_gives_an_error_instead_of_hanging():
    import sys

    from mcp import StdioServerParameters

    with pytest.raises(RuntimeError, match="could not connect"):
        McpToolBox(StdioServerParameters(command=sys.executable, args=["-c", "import sys; sys.exit(1)"]), {})
