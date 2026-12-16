"""The agent's tools reached through an MCP server instead of in-process (agent_tools: mcp).

McpToolBox has the interface of ToolBox (run, search, scope, docs), so NativeAgent does not change. Each call goes
through the MCP client: tools/call over stdio (the server as a subprocess) or, in tests, in-process. The MCP client is
async; a blocking portal runs it on a background thread so the agent's loop stays synchronous.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from .tools import ToolError

MODEL_MAX_K = 8   # the same cap ToolBox.run applies to the model's own searches


class McpToolBox:
    def __init__(self, server, docs: dict[str, dict]):
        """server: an MCPServer instance (in-process), mcp StdioServerParameters (subprocess) or a Streamable HTTP URL."""
        from anyio.from_thread import start_blocking_portal
        from mcp import Client

        self.docs = docs
        self.scope: list[str] | None = None
        self.calls = 0
        self._stack = ExitStack()
        self._portal = self._stack.enter_context(start_blocking_portal())
        try:
            self._client = self._stack.enter_context(self._portal.wrap_async_context_manager(Client(server)))
        except BaseException as e:            # e.g. the server process exited: stop the portal thread, or exit hangs
            self._stack.close()
            raise RuntimeError("could not connect to the MCP server (its error, if any, is printed above)") from e

    @classmethod
    def stdio(cls, cfg, docs: dict[str, dict]) -> "McpToolBox":
        """Start `python -m finrag mcp` with this configuration (written to a temporary file) and connect to it."""
        from mcp import StdioServerParameters

        import yaml

        path = Path(tempfile.mkdtemp(prefix="finrag-mcp-")) / "config.yaml"
        path.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")
        # The whole environment: the SDK passes only a few safe variables by default, and the server needs the proxy,
        # certificate and model-cache settings that the agent's process has.
        params = StdioServerParameters(command=sys.executable, args=["-m", "finrag", "--config", str(path), "mcp"],
                                       cwd=str(Path.cwd()), env=dict(os.environ))
        return cls(params, docs)

    def tool_names(self) -> list[str]:
        return [t.name for t in self._portal.call(self._client.list_tools).tools]

    def call(self, name: str, args: dict) -> object:
        """One tools/call; a tool error raises ToolError with the server's message."""
        self.calls += 1
        res = self._portal.call(self._client.call_tool, name, args)
        if res.is_error:
            text = " ".join(getattr(c, "text", "") for c in res.content).strip()
            raise ToolError(text.removeprefix(f"Error executing tool {name}: ").removeprefix(f"Error executing tool {name}") or f"{name} failed")
        data = res.structured_content
        if data is None:
            data = json.loads(res.content[0].text)
        return data["results"] if isinstance(data, dict) and set(data) == {"results"} else data

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[dict]:
        if not doc_ids:
            return self.call("search_corpus", {"query": query, "k": k})
        if len(doc_ids) == 1:
            return self.call("search_corpus", {"query": query, "doc_id": doc_ids[0], "k": k})
        raise ToolError("search over several reports at once is not exposed by the MCP server")

    def run(self, name: str, args: dict | None) -> object:
        """Same argument handling as ToolBox.run: k capped at 8, and the question's report used when none is given."""
        args = dict(args or {})
        if name == "search_corpus":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ToolError("search_corpus needs a non-empty 'query'")
            try:
                k = max(1, min(int(args.get("k", 4)), MODEL_MAX_K))
            except (TypeError, ValueError) as e:
                raise ToolError("k must be an integer") from e
            doc_id = str(args.get("doc_id") or "").strip()
            return self.search(query, k, [doc_id] if doc_id else self.scope)
        if name == "read_page":
            try:
                args["page"] = int(args.get("page"))
            except (TypeError, ValueError) as e:
                raise ToolError("read_page needs an integer 'page', as given by search_corpus") from e
        if name in ("get_document_info", "read_page"):
            args["doc_id"] = str(args.get("doc_id", ""))
        if name == "calculate":
            args = {"expression": str(args.get("expression", ""))}
        if name == "list_documents":
            args = {"company": str(args.get("company") or "")}
        return self.call(name, args)

    def close(self) -> None:
        if hasattr(self, "_stack"):
            self._stack.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
