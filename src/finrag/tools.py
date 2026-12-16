"""Tools the agent can call. Every tool validates its arguments and returns JSON-serialisable data."""
from __future__ import annotations

import ast
import operator

from .query import expand_glossary
from .retrieve import Retriever

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class ToolError(Exception):
    """Raised for bad tool names or arguments; the message is fed back to the model."""


def safe_eval(expression: str) -> float:
    """Arithmetic only: numbers, + - * / // % ** and parentheses. No names, no calls."""
    if len(expression) > 200:
        raise ToolError("expression too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ToolError(f"invalid expression: {e.msg}") from e

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 16:
                raise ToolError("exponent too large")
            try:
                return _BINOPS[type(node.op)](left, right)
            except ZeroDivisionError as e:
                raise ToolError("division by zero") from e
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        raise ToolError("only arithmetic is allowed")

    value = ev(tree)
    if isinstance(value, complex):   # e.g. a negative base to a fractional power
        raise ToolError("the result is not a real number; check the signs of the figures")
    return value


def dedupe_overlap(texts: list[str], max_words: int = 80) -> str:
    """Join consecutive chunks of a page, dropping the words each one repeats from the previous chunk's end."""
    out: list[str] = []
    for text in texts:
        words = text.split()
        for n in range(min(max_words, len(out), len(words)), 0, -1):
            if out[-n:] == words[:n]:
                words = words[n:]
                break
        out.extend(words)
    return " ".join(out)


class ToolBox:
    """scope: reports that search_corpus is restricted to when the call gives no doc_id (set per question by the agent).
    glossary: search with the question and with its filing-vocabulary expansion, as the RAG pipeline does."""

    def __init__(self, retriever: Retriever, docs: dict[str, dict], glossary: bool = False, snippet_chars: int = 900,
                 page_chars: int = 5000):
        self.retriever, self.docs = retriever, docs
        self.glossary, self.snippet_chars, self.page_chars = glossary, snippet_chars, page_chars
        self.scope: list[str] | None = None

    def specs(self) -> list[dict]:
        return [
            {"name": "list_documents", "description": "List the indexed reports (id, company, type, period). Optional filter by company.",
             "args": {"company": "string, optional"}},
            {"name": "search_corpus", "description": "Search the report chunks (tables come row by row). Returns document ids, pages "
             "and snippets. Searches the relevant report when one is given; pass doc_id to search another report.",
             "args": {"query": "string", "doc_id": "string, optional", "k": "integer, optional (default 4, max 8)"}},
            {"name": "get_document_info", "description": "Metadata of one report: company, type, period, sector, pages.",
             "args": {"doc_id": "string"}},
            {"name": "calculate", "description": "Evaluate an arithmetic expression, e.g. a ratio or a growth rate: (1577-1373)/1373*100.",
             "args": {"expression": "string"}},
            {"name": "read_page", "description": "The whole text of one page of a report (a full table, with its header and "
             "all rows), from a doc_id and page given by search_corpus.", "args": {"doc_id": "string", "page": "integer"}},
        ]

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[dict]:
        """The search behind search_corpus, with no cap on k (the agent's first search uses the RAG's top_k)."""
        queries = [query]
        if self.glossary:
            extra = expand_glossary(query)
            if extra:
                queries.append(query + " " + extra)
        return [{"doc_id": h.chunk.doc_id, "page": h.chunk.page + 1, "title": h.chunk.title, "chunk_id": h.chunk.id,
                 "snippet": h.chunk.text[:self.snippet_chars]} for h in self.retriever.search_multi(queries, k, doc_ids=doc_ids)]

    def _doc(self, args: dict) -> str:
        doc_id = str(args.get("doc_id", "")).strip()
        if doc_id not in self.docs:
            raise ToolError(f"unknown doc_id '{doc_id}'; call list_documents to see the valid ids")
        return doc_id

    def run(self, name: str, args: dict | None) -> object:
        args = args or {}
        if name == "search_corpus":
            query = str(args.get("query", "")).strip()
            if not query:
                raise ToolError("search_corpus needs a non-empty 'query'")
            k = max(1, min(int(args.get("k", 4)), 8))
            return self.search(query, k, [self._doc(args)] if args.get("doc_id") else self.scope)
        if name == "get_document_info":
            doc_id = self._doc(args)
            d = self.docs[doc_id]
            return {"doc_id": doc_id, **{k: d.get(k) for k in ("title", "company", "doc_type", "period", "sector", "pages")}}
        if name == "list_documents":
            company = str(args.get("company", "")).strip().lower()
            rows = [{"doc_id": i, "company": d.get("company"), "doc_type": d.get("doc_type"), "period": d.get("period")}
                    for i, d in self.docs.items() if not company or company in (d.get("company") or i).lower()]
            return rows[:80]
        if name == "calculate":
            return {"result": safe_eval(str(args.get("expression", "")))}
        if name == "read_page":
            doc_id = self._doc(args)
            try:
                page = int(args.get("page"))
            except (TypeError, ValueError) as e:
                raise ToolError("read_page needs an integer 'page', as given by search_corpus") from e
            parts = sorted((c for c in self.retriever.index.chunks if c.doc_id == doc_id and c.page == page - 1),
                           key=lambda c: c.position)
            if not parts:
                raise ToolError(f"page {page} of '{doc_id}' is not in the index")
            return {"doc_id": doc_id, "page": page, "text": dedupe_overlap([c.text for c in parts])[:self.page_chars]}
        raise ToolError(f"unknown tool '{name}'")
