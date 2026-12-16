"""Qdrant as the vector store (vector_store: qdrant), in place of the exact NumPy index.

QdrantIndex has the interface the Retriever uses (chunks, embedder_name, search), so BM25, fusion, the tools and the
agent do not change. The chunk texts stay in the process (BM25 and read_page need them); Qdrant holds the vectors and
each chunk's doc_id, with a keyword index on doc_id for the per-report filter.

The collection name carries a fingerprint of the chunks and the embedder, so a changed index never reuses stale vectors.
Run a server with `docker run -p 6333:6333 qdrant/qdrant` or the static binary from Qdrant's GitHub releases;
"memory" uses qdrant-client's local mode (exact search, no server: tests).
"""
from __future__ import annotations

import hashlib

import numpy as np

from .index import VectorIndex


def fingerprint(index: VectorIndex) -> str:
    h = hashlib.sha1(index.embedder_name.encode("utf-8"))
    for c in index.chunks:
        h.update(c.id.encode("utf-8"))
    return h.hexdigest()[:12]


class QdrantIndex:
    def __init__(self, index: VectorIndex, url: str = "http://localhost:6333", collection: str = "finrag",
                 m: int = 16, ef_construct: int = 100, hnsw_ef: int = 128, exact: bool = False, batch: int = 256,
                 indexing_threshold_kb: int | None = None):
        """url: a Qdrant server, or "memory". exact=True makes Qdrant scan every vector (for checks, not for speed).
        indexing_threshold_kb: Qdrant builds the HNSW graph only for segments above this size (default 10 MB, i.e.
        about 6,500 vectors of 384 floats per segment), so a small collection is searched by scanning; lower it to
        get a graph on a small corpus."""
        from qdrant_client import QdrantClient, models

        self.models = models
        self.chunks, self.embedder_name = index.chunks, index.embedder_name
        self.local = url == "memory"         # local mode: exact search, no payload index, no HNSW
        self.client = QdrantClient(location=":memory:") if self.local else QdrantClient(url=url, timeout=60)
        self.collection = f"{collection}-{fingerprint(index)}" + (f"-t{indexing_threshold_kb}" if indexing_threshold_kb else "")
        self.indexing_threshold_kb = indexing_threshold_kb
        self.params = models.SearchParams(hnsw_ef=hnsw_ef, exact=exact)
        self.uploaded = False
        if not self.client.collection_exists(self.collection) or self.client.count(self.collection).count != len(self.chunks):
            self._upload(index.matrix, m, ef_construct, batch)

    def _upload(self, matrix: np.ndarray, m: int, ef_construct: int, batch: int) -> None:
        models = self.models
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=int(matrix.shape[1]), distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef_construct),
            optimizers_config=(models.OptimizersConfigDiff(indexing_threshold=self.indexing_threshold_kb)
                               if self.indexing_threshold_kb else None))
        if not self.local:
            self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)
        self.client.upload_collection(self.collection, vectors=matrix, payload=[{"doc_id": c.doc_id} for c in self.chunks],
                                      ids=list(range(len(self.chunks))), batch_size=batch, wait=True)
        self.uploaded = True

    def wait_indexed(self, timeout: float = 600.0) -> None:
        """Block until Qdrant has built the HNSW graph (status green); searches before that may scan."""
        import time

        end = time.time() + timeout
        while time.time() < end:
            info = self.client.get_collection(self.collection)
            if str(info.status).lower().endswith("green"):
                return
            time.sleep(0.5)

    def indexed_vectors(self) -> int:
        """Vectors that are in an HNSW graph (the rest are searched by scanning)."""
        return int(self.client.get_collection(self.collection).indexed_vectors_count or 0)

    def search(self, query_vec: np.ndarray, k: int = 5, mask: np.ndarray | None = None,
               doc_ids: list[str] | None = None) -> list[tuple[int, float]]:
        """Top-k (chunk position, cosine). doc_ids filters on the payload; a mask without doc_ids is turned into them."""
        if not self.chunks:
            return []
        if doc_ids is None and mask is not None:
            doc_ids = sorted({self.chunks[i].doc_id for i in np.flatnonzero(mask)})
            if not doc_ids:
                return []
        flt = None
        if doc_ids:
            flt = self.models.Filter(must=[self.models.FieldCondition(key="doc_id", match=self.models.MatchAny(any=list(doc_ids)))])
        res = self.client.query_points(self.collection, query=np.asarray(query_vec, dtype=np.float32).tolist(),
                                       query_filter=flt, search_params=None if self.local else self.params, limit=k, with_payload=False)
        return [(int(p.id), float(p.score)) for p in res.points]


def open_store(index: VectorIndex, cfg) -> VectorIndex | QdrantIndex:
    if cfg.vector_store == "numpy":
        return index
    if cfg.vector_store == "qdrant":
        return QdrantIndex(index, cfg.qdrant_url, cfg.qdrant_collection, hnsw_ef=cfg.qdrant_hnsw_ef)
    raise ValueError(f"vector_store must be 'numpy' or 'qdrant', got '{cfg.vector_store}'")
