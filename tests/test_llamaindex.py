"""The LlamaIndex rebuild of the RAG: same chunks and LLM interface, answers in the same Answer shape."""
import pytest

pytest.importorskip("llama_index.core")
pytest.importorskip("llama_index.retrievers.bm25")

from finrag.eval.run import evaluate  # noqa: E402
from finrag.llamaindex_rag import LlamaIndexRAG  # noqa: E402
from finrag.llm import FakeLLM  # noqa: E402


def test_default_variant_retrieves_only_the_given_report_and_parses_citations(index, embedder):
    llm = FakeLLM(fn=lambda m: "Capex was $1,577 million in 2022 [1].")
    rag = LlamaIndexRAG(index, embedder, llm, "default", top_k=3)
    a = rag.ask("ACME capital expenditure 2022", doc_ids=["ACME_2022_10K"])
    assert a.sources and {s["doc_id"] for s in a.sources} == {"ACME_2022_10K"}
    assert a.citations == [1] and not a.abstained and a.final == ""
    prompt = llm.calls[0][0]["content"]
    assert "Source 1:" in prompt and "capital expenditure" in prompt.lower()     # LlamaIndex's own citation prompt


def test_hybrid_variant_uses_this_projects_prompt_and_the_code_computes_the_arithmetic(index, embedder):
    llm = FakeLLM(fn=lambda m: "Capex grew [1].\nCalculation: (1577 - 1373) / 1373 * 100\nFinal answer: 15%")
    rag = LlamaIndexRAG(index, embedder, llm, "hybrid", top_k=3)
    a = rag.ask("How much did ACME's capital expenditure grow in 2022?", doc_ids=["ACME_2022_10K"])
    assert abs(a.computed - 14.858) < 1e-3 and a.final == "15%"
    assert "Final answer:" in llm.calls[0][0]["content"]
    hits, info = rag.retrieve("revenue gross margin", doc_ids=["BETA_2023_10K"])
    assert hits and all(h.chunk.doc_id == "BETA_2023_10K" for h in hits)


def test_abstention_and_the_shared_evaluation(pipeline):
    pipeline.llm = FakeLLM(fn=lambda m: "I don't know based on the provided documents.")
    rows = [{"id": "q1", "type": "metric", "question": "ACME capex 2022?", "answer": "$1,577 million",
             "doc_ids": ["ACME_2022_10K"], "pages": [["ACME_2022_10K", 1]]}]
    res = evaluate(rows, pipeline, mode="llamaindex-default", scope="per_doc")
    assert res["summary"]["false_abstention"] == 1.0 and res["summary"]["errors"] == 0
