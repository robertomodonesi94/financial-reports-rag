"""MCP server: the agent's tools (search, read a page, calculate, report metadata) over the Model Context Protocol, so any
MCP client can use them: Claude Desktop, Claude Code, an IDE, or this project's own agent (agent_tools: mcp).

    python -m finrag mcp                      # stdio, for a local client
    python -m finrag mcp --http --port 8001   # Streamable HTTP at http://127.0.0.1:8001/mcp

The tools call the same ToolBox as the in-process agent, with the same checks, so a result is identical whichever way
it is reached. Tool errors (unknown report, bad expression) come back as MCP tool errors with the message for the model.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import Field

from .tools import ToolBox, ToolError

MAX_K = 10   # the agent's first search uses the RAG's k (10); the model's own searches stay capped at 8 by the client

INSTRUCTIONS = ("Tools over a corpus of company financial reports (10-K, 10-Q, 8-K, earnings releases) from FinanceBench. "
                "Find the report with list_documents, search it with search_corpus using the line-item names that financial "
                "statements print, read a whole table with read_page, and do arithmetic with calculate.")


def build_server(toolbox: ToolBox, name: str = "finrag"):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError as McpToolError

    server = MCPServer(name, instructions=INSTRUCTIONS)

    def run(tool: str, args: dict) -> object:
        """Expected failures go back to the model with their message; anything else stays a crash."""
        try:
            return toolbox.run(tool, args)
        except (ToolError, ValueError, TypeError) as e:
            raise McpToolError(str(e)) from e

    @server.tool(description="List the indexed reports (id, company, type, period). Optional filter by company.")
    def list_documents(company: Annotated[str, Field(description="part of the company name, e.g. 3M")] = "") -> dict:
        return {"results": run("list_documents", {"company": company})}

    @server.tool(description="Search the report chunks (tables come row by row). Returns document ids, pages and snippets. "
                 "Pass doc_id to search one report.")
    def search_corpus(query: Annotated[str, Field(description="words to search, ideally the line-item names of the statements")],
                      doc_id: Annotated[str, Field(description="optional report id, e.g. 3M_2018_10K")] = "",
                      k: Annotated[int, Field(description="number of results, default 4, max 10")] = 4) -> dict:
        if not query.strip():
            raise McpToolError("search_corpus needs a non-empty 'query'")
        if doc_id and doc_id not in toolbox.docs:
            raise McpToolError(f"unknown doc_id '{doc_id}'; call list_documents to see the valid ids")
        return {"results": toolbox.search(query.strip(), max(1, min(int(k), MAX_K)), [doc_id] if doc_id else None)}

    @server.tool(description="Metadata of one report: company, type, period, sector, pages.")
    def get_document_info(doc_id: Annotated[str, Field(description="report id, e.g. 3M_2018_10K")]) -> dict:
        return run("get_document_info", {"doc_id": doc_id})

    @server.tool(description="Evaluate an arithmetic expression with figures from the search results, e.g. a ratio or a "
                 "growth rate: (1577-1373)/1373*100. Numbers, + - * / // % ** and parentheses only.")
    def calculate(expression: Annotated[str, Field(description="the arithmetic expression")]) -> dict:
        return run("calculate", {"expression": expression})

    @server.tool(description="The whole text of one page of a report: a full table with its header and all rows. Use it "
                 "when a search result shows the right table but not the row or the year you need.")
    def read_page(doc_id: Annotated[str, Field(description="report id from a search result")],
                  page: Annotated[int, Field(description="page number from the same search result")]) -> dict:
        return run("read_page", {"doc_id": doc_id, "page": page})

    return server


def serve(cfg, http: bool = False, host: str = "127.0.0.1", port: int = 8001) -> None:
    """Load the index (no LLM: the client brings its own model) and serve the tools."""
    from dataclasses import replace

    from .pipeline import load_pipeline

    pipe = load_pipeline(replace(cfg, llm_backend="fake"))
    toolbox = ToolBox(pipe.retriever(), pipe.docs, glossary=cfg.query_rewrite == "glossary")
    server = build_server(toolbox)
    if http:
        server.run("streamable-http", host=host, port=port)
    else:
        server.run("stdio")
