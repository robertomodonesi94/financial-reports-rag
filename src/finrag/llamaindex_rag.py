"""The RAG pipeline rebuilt with LlamaIndex, to compare a framework with the hand-written pipeline on the same questions.

Both use the same chunks, the same MiniLM vectors and the same LLM client (Bedrock, with the cost cap), so the
difference comes from what LlamaIndex does with them: retrieval, prompt and answer synthesis.

variant "default": what the LlamaIndex documentation suggests for answers with citations: a VectorStoreIndex, dense
    retrieval of the top 10 chunks and CitationQueryEngine with its own prompt.
variant "hybrid": LlamaIndex components set up like this project's RAG: dense + BM25 fused by reciprocal rank
    (QueryFusionRetriever), top 10, and this project's prompt (citations, abstention sentence, "Calculation:" line
    computed by the code, "Final answer:" line). No glossary expansion of the query.

ask() returns the hand-written pipeline's Answer, so the evaluation code and metrics are shared.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .index import Embedder, VectorIndex
from .llm import ABSTAIN_TEXT, LLM
from .rag import SYSTEM_PROMPT, Answer, calculation, extract_citations, final_answer, is_abstention
from .retrieve import Hit

VARIANTS = ("default", "hybrid")


def private_nltk_dir() -> str:
    """LlamaIndex ships NLTK data (stopwords, sentence tokenizer) inside its package folder. On GitHub's runners that
    folder is writable by other accounts, and recent NLTK refuses to load data from such a place (the run on the test
    set stopped there). Copy the data, once, to a folder only this user can write and point NLTK_DATA at it, unless
    NLTK_DATA is already set. Must run before llama_index.core is imported."""
    import importlib.util
    import os
    import shutil

    if "NLTK_DATA" in os.environ:
        return os.environ["NLTK_DATA"]
    path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "finrag" / "nltk_data"
    path.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.find_spec("llama_index.core")
    bundled = Path(spec.origin).parent / "_static" / "nltk_cache" if spec and spec.origin else None
    if bundled and bundled.is_dir() and not (path / "corpora" / "stopwords").exists():
        shutil.copytree(bundled, path, dirs_exist_ok=True)
    for root, dirs, files in os.walk(path):           # private: only this user can change what NLTK loads
        os.chmod(root, 0o700)
        for f in files:
            os.chmod(os.path.join(root, f), 0o600)
    os.environ["NLTK_DATA"] = str(path)
    return str(path)

HYBRID_PROMPT = (SYSTEM_PROMPT.replace("numbered sources provided", "numbered sources below")
                 + "\n------\n{context_str}\n------\nQuestion: {query_str}\nAnswer: ")


def _llm_adapter(llm: LLM, max_new_tokens: int, temperature: float, context_window: int = 32000):
    """A LlamaIndex LLM over this project's chat interface, so calls go through the same client and cost meter."""
    from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata
    from llama_index.core.llms.callbacks import llm_completion_callback

    class FinragLLM(CustomLLM):
        @property
        def metadata(self) -> LLMMetadata:
            return LLMMetadata(context_window=context_window, num_output=max_new_tokens, model_name="finrag")

        @llm_completion_callback()
        def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
            text = llm.chat([{"role": "user", "content": prompt}], max_new_tokens=max_new_tokens, temperature=temperature)
            return CompletionResponse(text=text)

        @llm_completion_callback()
        def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
            yield self.complete(prompt, formatted, **kwargs)

    return FinragLLM()


def _embedding_adapter(embedder: Embedder):
    from llama_index.core.embeddings import BaseEmbedding

    class FinragEmbedding(BaseEmbedding):
        def _get_text_embedding(self, text: str) -> list[float]:
            return embedder.encode([text])[0].tolist()

        def _get_query_embedding(self, query: str) -> list[float]:
            return self._get_text_embedding(query)

        async def _aget_query_embedding(self, query: str) -> list[float]:
            return self._get_text_embedding(query)

    return FinragEmbedding(model_name=embedder.name)


class LlamaIndexRAG:
    def __init__(self, index: VectorIndex, embedder: Embedder, llm: LLM, variant: str = "default", top_k: int = 10,
                 max_new_tokens: int = 400, temperature: float = 0.0, vectors: np.ndarray | None = None):
        private_nltk_dir()
        from llama_index.core import PromptTemplate, VectorStoreIndex
        from llama_index.core.schema import TextNode

        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got '{variant}'")
        from llama_index.core.utils import globals_helper

        # NLTK stopwords and sentence tokenizer, downloaded on first use: load them now, so a failed download stops
        # the run here instead of failing one question in the middle (it happened once on the dev run)
        _ = globals_helper.stopwords, globals_helper.punkt_tokenizer
        self.variant, self.top_k = variant, top_k
        self.chunks = {c.id: c for c in index.chunks}
        matrix = vectors if vectors is not None else index.matrix
        self.nodes = [TextNode(id_=c.id, text=c.text, embedding=matrix[i].tolist(),
                               metadata={"report": c.doc_id, "page": c.page, "title": c.title},
                               excluded_embed_metadata_keys=["report", "page", "title"])
                      for i, c in enumerate(index.chunks)]
        self.llm = _llm_adapter(llm, max_new_tokens, temperature)
        self.index = VectorStoreIndex(self.nodes, embed_model=_embedding_adapter(embedder))
        self.prompt = PromptTemplate(HYBRID_PROMPT) if variant == "hybrid" else None
        self._bm25: dict[tuple, Any] = {}

    def _filters(self, doc_ids: list[str] | None):
        """On the metadata key "report": LlamaIndex keeps its own "doc_id" key in the vector store's metadata."""
        from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

        if not doc_ids:
            return None
        if len(doc_ids) == 1:
            return MetadataFilters(filters=[MetadataFilter(key="report", value=doc_ids[0])])
        return MetadataFilters(filters=[MetadataFilter(key="report", value=list(doc_ids), operator=FilterOperator.IN)])

    def _bm25_retriever(self, doc_ids: list[str] | None):
        """BM25 over the reports in scope (LlamaIndex's BM25Retriever fixes its filter when it is built: one per scope)."""
        from llama_index.retrievers.bm25 import BM25Retriever

        key = tuple(sorted(doc_ids or []))
        if key not in self._bm25:
            nodes = [n for n in self.nodes if not key or n.metadata["report"] in key]
            self._bm25[key] = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=min(self.top_k, len(nodes)))
        return self._bm25[key]

    def retriever(self, doc_ids: list[str] | None = None):
        dense = self.index.as_retriever(similarity_top_k=self.top_k, filters=self._filters(doc_ids))
        if self.variant == "default":
            return dense
        from llama_index.core.retrievers import QueryFusionRetriever

        return QueryFusionRetriever([dense, self._bm25_retriever(doc_ids)], llm=self.llm, mode="reciprocal_rerank",
                                    similarity_top_k=self.top_k, num_queries=1, use_async=False)

    def engine(self, doc_ids: list[str] | None = None):
        from llama_index.core.query_engine import CitationQueryEngine

        kwargs = {"citation_qa_template": self.prompt} if self.prompt is not None else {}
        return CitationQueryEngine.from_args(self.index, llm=self.llm, retriever=self.retriever(doc_ids), **kwargs)

    def retrieve(self, question: str, doc_ids: list[str] | None = None) -> tuple[list[Hit], dict]:
        found = self.retriever(doc_ids).retrieve(question)
        hits = [Hit(self.chunks[n.node.node_id], float(n.score or 0.0)) for n in found]
        return hits, {"search_queries": [question], "doc_filter": doc_ids, "filter_source": "given" if doc_ids else "none"}

    def ask(self, question: str, doc_ids: list[str] | None = None) -> Answer:
        response = self.engine(doc_ids).query(question)
        text = str(response).strip()
        if text in ("", "Empty Response"):
            text = ABSTAIN_TEXT
        sources = []
        for i, n in enumerate(response.source_nodes, 1):
            md = n.node.metadata
            sources.append({"n": i, "chunk_id": n.node.ref_doc_id or n.node.node_id, "doc_id": md["report"],
                            "page": md["page"], "title": md["title"], "score": round(float(n.score or 0.0), 4)})
        cites = extract_citations(text)
        valid = [c for c in cites if 1 <= c <= len(sources)]
        calc = calculation(text) if self.variant == "hybrid" else ("", None)
        return Answer(question=question, text=text, abstained=is_abstention(text), citations=valid,
                      invalid_citations=[c for c in cites if c not in valid], sources=sources,
                      final=final_answer(text) if self.variant == "hybrid" else "", calculation=calc[0], computed=calc[1],
                      search_queries=[question], doc_filter=doc_ids, filter_source="given" if doc_ids else "none")
