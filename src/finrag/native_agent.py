"""The agent with native tool calling (Bedrock Converse toolConfig): the model asks for tools through the API instead of
writing JSON in its text. Same tools, same checks and same result as agent.Agent, so the evaluation code is shared."""
from __future__ import annotations

import json
from typing import Protocol

from .agent import _DOC_ID, AgentResult, _collect_ids, review_final, ungrounded_inputs
from .bedrock import text_of
from .eval.metrics import numbers
from .llm import ABSTAIN_TEXT
from .query import guess_docs
from .tools import ToolBox, ToolError

SYSTEM = """You are a financial analyst assistant answering questions about company reports (10-K, 10-Q, 8-K, earnings releases).
Use the tools to find the figures, then call final_answer once.
Rules:
1. When the relevant report is given, search_corpus already searches inside it: do not call list_documents.
2. Search with the line-item names that financial statements print (e.g. "purchases of property, plant and equipment" for capex,
   "cost of sales" for COGS, "net cash provided by operating activities" for operating cash flow).
3. Never repeat a call with the same arguments: change the query instead. When a result shows the right table but not
   the row or the year you need, call read_page with its doc_id and page instead of searching again.
4. For every ratio, growth rate, sum or average, call calculate with figures from the search results; do not compute in your head.
5. Answer exactly the metric the question asks for, with unit and period. Cite in sources only doc ids that appeared in tool results.
6. If the documents do not contain the answer, call final_answer with the answer "{abstain}".
You have at most {max_steps} turns."""

SEED_NOTE = ("This search was run on the question for you. If these results already hold every figure you need, with the "
             "row and the period the question asks for, answer from them (calculate first where needed). Read pages or search "
             "again only for what is missing.")

LAST_TURN = "This is your LAST turn: call final_answer now with what you found, or with the abstention sentence."

TOOL_SPECS = [
    {"name": "list_documents", "description": "List the indexed reports (id, company, type, period). Optional filter by company.",
     "inputSchema": {"json": {"type": "object", "properties": {"company": {"type": "string"}}}}},
    {"name": "search_corpus", "description": "Search the report chunks (tables come row by row). Returns document ids, pages and "
     "snippets. Searches the relevant report when one is given; pass doc_id to search another report.",
     "inputSchema": {"json": {"type": "object", "properties": {
         "query": {"type": "string", "description": "words to search, ideally the line-item names of the statements"},
         "doc_id": {"type": "string", "description": "optional report id, e.g. 3M_2018_10K"},
         "k": {"type": "integer", "description": "number of results, default 4, max 8"}}, "required": ["query"]}}},
    {"name": "get_document_info", "description": "Metadata of one report: company, type, period, sector, pages.",
     "inputSchema": {"json": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]}}},
    {"name": "calculate", "description": "Evaluate an arithmetic expression with figures from the search results, "
     "e.g. a ratio or a growth rate: (1577-1373)/1373*100.",
     "inputSchema": {"json": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"name": "read_page", "description": "The whole text of one page of a report: a full table with its header and all rows. "
     "Use it when a search result shows the right table but not the row or the year you need.",
     "inputSchema": {"json": {"type": "object", "properties": {
         "doc_id": {"type": "string", "description": "report id from a search result"},
         "page": {"type": "integer", "description": "page number from the same search result"}}, "required": ["doc_id", "page"]}}},
    {"name": "final_answer", "description": "Give the final answer to the user. Call it once, at the end.",
     "inputSchema": {"json": {"type": "object", "properties": {
         "answer": {"type": "string", "description": "the answer, with figures, unit and period"},
         "sources": {"type": "array", "items": {"type": "string"}, "description": "doc ids the answer comes from"}},
         "required": ["answer"]}}},
]


class ConverseClient(Protocol):
    def converse(self, messages: list[dict], system: list[dict] | None = None, tools: list[dict] | None = None,
                 max_tokens: int = 400, temperature: float = 0.0) -> dict: ...


def tool_result(tool_use_id: str, result: object, error: bool = False) -> dict:
    block: dict = {"toolUseId": tool_use_id, "content": [{"json": result if isinstance(result, dict) else {"results": result}}]}
    if error:
        block["status"] = "error"
    return {"toolResult": block}


class NativeAgent:
    def __init__(self, client: ConverseClient, toolbox: ToolBox, max_steps: int = 6, max_new_tokens: int = 400,
                 temperature: float = 0.0, auto_filter: bool = False, max_repeats: int = 2, max_result_chars: int = 6000,
                 seed_k: int = 0, seed_chars: int = 10000, seed_note: bool = False):
        """seed_k > 0: before the first turn, search the question itself with the RAG's k and hand the result over as a
        search_corpus call, so the agent starts from what the RAG pipeline would read (seed_chars bounds its size)."""
        self.client, self.toolbox = client, toolbox
        self.seed_k, self.seed_chars, self.seed_note = seed_k, seed_chars, seed_note
        self.max_steps, self.max_new_tokens, self.temperature = max_steps, max_new_tokens, temperature
        self.auto_filter, self.max_repeats, self.max_result_chars = auto_filter, max_repeats, max_result_chars

    def run(self, question: str, doc_ids: list[str] | None = None) -> AgentResult:
        if not doc_ids and self.auto_filter:
            doc_ids = guess_docs(question, self.toolbox.docs)
        self.toolbox.scope = list(doc_ids) if doc_ids else None
        user = question + (f"\n(The relevant report: {', '.join(doc_ids)}.)" if doc_ids else "")
        system = [{"text": SYSTEM.format(abstain=ABSTAIN_TEXT, max_steps=self.max_steps)}]
        messages: list[dict] = [{"role": "user", "content": [{"text": user}]}]
        steps: list[dict] = []
        seen: set[str] = set(doc_ids or [])
        called: set[str] = set()
        observed: list[float] = []
        calc_results: list[float] = []
        rejections = 0
        if self.seed_k:
            args = {"query": question, "k": self.seed_k}
            hits = self.toolbox.search(question, self.seed_k, self.toolbox.scope)
            _collect_ids(hits, seen)
            observed.extend(abs(x) for x in numbers(json.dumps(hits)))
            called.add("search_corpus" + json.dumps(args, sort_keys=True))
            steps.append({"type": "tool", "tool": "search_corpus", "args": args, "result_preview": json.dumps(hits)[:300],
                          "seed": True})
            preview = json.dumps(hits)
            result: object = hits if len(preview) <= self.seed_chars else {"truncated": preview[:self.seed_chars]}
            messages += [{"role": "assistant", "content": [{"toolUse": {"toolUseId": "seed", "name": "search_corpus",
                                                                        "input": args}}]},
                         {"role": "user", "content": [tool_result("seed", result)] + ([{"text": SEED_NOTE}] if self.seed_note else [])}]

        def finish(answer: str, sources: list) -> AgentResult:
            cited = {str(s) for s in sources if isinstance(s, (str, int))} | set(_DOC_ID.findall(answer))
            steps.append({"type": "final", "answer": answer})
            return AgentResult(question, answer, True, steps, sorted(cited), sorted(cited - seen))

        try:
            for turn in range(self.max_steps):
                repeats = sum(1 for s in steps if s["type"] == "repeat")
                last_next = turn + 1 == self.max_steps - 1 or repeats >= self.max_repeats
                data = self.client.converse(messages, system, TOOL_SPECS, self.max_new_tokens, self.temperature)
                msg = data["output"]["message"]
                messages.append({"role": "assistant", "content": msg.get("content", [])})
                uses = [b["toolUse"] for b in msg.get("content", []) if "toolUse" in b]
                notes: list[dict] = [{"text": LAST_TURN}] if last_next else []
                if not uses:                                   # plain text: take it as the final answer
                    answer = text_of(msg)
                    if not answer:
                        steps.append({"type": "invalid", "output": json.dumps(msg)[:300]})
                        messages.append({"role": "user", "content": [{"text": "Call a tool, or final_answer."}] + notes})
                        continue
                    problem = review_final(answer, observed, calc_results)
                    if problem and rejections < 2 and turn + 1 < self.max_steps:
                        rejections += 1
                        note = problem.pop("note")
                        steps.append(problem)
                        messages.append({"role": "user", "content": [{"text": note}] + notes})
                        continue
                    return finish(answer, [])
                results: list[dict] = []
                stop = False
                for u in uses:
                    name, tid = str(u.get("name", "")), u["toolUseId"]
                    args = u.get("input") if isinstance(u.get("input"), dict) else {}
                    if name == "final_answer":
                        answer = str(args.get("answer", "")).strip()
                        problem = review_final(answer, observed, calc_results)
                        if problem and rejections < 2 and turn + 1 < self.max_steps:
                            rejections += 1
                            note = problem.pop("note")
                            steps.append(problem)
                            results.append(tool_result(tid, {"error": note}, error=True))
                            continue
                        sources = args.get("sources") if isinstance(args.get("sources"), list) else []
                        return finish(answer or ABSTAIN_TEXT, sources)
                    key = name + json.dumps(args, sort_keys=True)
                    if key in called:                          # loops such as the same search three times
                        steps.append({"type": "repeat", "tool": name, "args": args})
                        if repeats + 1 > self.max_repeats:
                            stop = True
                            break
                        repeats += 1
                        results.append(tool_result(tid, {"error": f"you already called {name} with these arguments; the "
                                                     "result is above. Search with a different query, calculate, or answer."},
                                                   error=True))
                        continue
                    called.add(key)
                    bad = ungrounded_inputs(str(args.get("expression", "")), observed) if name == "calculate" else []
                    error = False
                    if bad:
                        result: object = {"error": f"these figures are not in any search result: {', '.join(bad)}. "
                                                   "Search for them first, or use the figures from the search results."}
                        error = True
                    else:
                        try:
                            result = self.toolbox.run(name, args)
                        except (ToolError, ValueError, TypeError) as e:
                            result, error = {"error": str(e)}, True
                    if name == "calculate" and isinstance(result, dict) and "result" in result:
                        calc_results.append(float(result["result"]))
                    _collect_ids(result, seen)
                    observed.extend(abs(x) for x in numbers(json.dumps(result)))
                    preview = json.dumps(result)
                    steps.append({"type": "tool", "tool": name, "args": args, "result_preview": preview[:300]})
                    if len(preview) > self.max_result_chars:   # keep the cost per turn bounded
                        result = {"truncated": preview[:self.max_result_chars]}
                    results.append(tool_result(tid, result, error))
                if stop:
                    break
                if repeats >= self.max_repeats and not last_next:
                    notes = [{"text": LAST_TURN}]
                messages.append({"role": "user", "content": results + notes})
        finally:
            self.toolbox.scope = None
        return AgentResult(question, ABSTAIN_TEXT, False, steps)
