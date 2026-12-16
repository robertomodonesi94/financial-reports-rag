"""Qdrant as the vector store, in qdrant-client's local mode (no server): same results as the exact NumPy index."""
import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from finrag.retrieve import Retriever  # noqa: E402
from finrag.vector_store import QdrantIndex, fingerprint  # noqa: E402


@pytest.fixture
def qdrant(index):
    return QdrantIndex(index, url="memory")


def matched(hits):
    """The hits with a score above zero: chunks with no word in common tie at 0 and may come in any order."""
    return [i for i, s in hits if s > 1e-6]


def test_qdrant_finds_the_same_chunks_as_the_exact_index(index, embedder, qdrant):
    for q in ["capital expenditure 2022", "revenue and gross margin", "dividend per share"]:
        v = embedder.encode([q])[0]
        exact, got = index.search(v, 4), qdrant.search(v, 4)
        assert matched(got) == matched(exact) and matched(exact)
        assert np.allclose([s for _, s in got], [s for _, s in exact], atol=1e-4)


def test_qdrant_filters_on_the_report(index, embedder, qdrant):
    v = embedder.encode(["operating income"])[0]
    mask = np.array([c.doc_id == "BETA_2023_10K" for c in index.chunks])
    by_ids = qdrant.search(v, 10, doc_ids=["BETA_2023_10K"])
    assert by_ids and all(index.chunks[i].doc_id == "BETA_2023_10K" for i, _ in by_ids)
    assert [i for i, _ in qdrant.search(v, 10, mask=mask)] == [i for i, _ in by_ids]   # a mask alone becomes doc ids
    assert matched(by_ids) == matched(index.search(v, 10, mask=mask))


def test_the_retriever_gives_the_same_hits_on_either_store(index, embedder, qdrant):
    a, b = Retriever(index, embedder, hybrid=False), Retriever(qdrant, embedder, hybrid=False)
    for q, docs in [("capital expenditure", None), ("revenue", ["BETA_2023_10K"])]:
        ha, hb = a.search(q, 3, doc_ids=docs), b.search(q, 3, doc_ids=docs)
        assert [h.chunk.id for h in ha if h.score > 1e-6] == [h.chunk.id for h in hb if h.score > 1e-6]


def test_a_changed_index_gets_a_new_collection(index, chunks, embedder):
    from finrag.index import VectorIndex

    smaller = VectorIndex.build(chunks[:-1], embedder)
    assert fingerprint(smaller) != fingerprint(index)
