"""Exact NumPy index against Qdrant (HNSW) on the same chunks and vectors, with the development questions only.

For each store: recall@k of the dense search against the exact one, the RAG retrieval's page hit (hybrid, glossary,
k=10, as in the evaluation), latency of the dense search alone (query vectors computed beforehand) and build time.
Two scopes: per_doc (the question's report, as in the evaluation: a filtered search over a few hundred chunks) and
shared (every report at once, where an approximate index can actually miss neighbours).
No LLM is called: the cost is zero.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import Config
from .dev_eval import SETTINGS, dev_questions
from .eval.metrics import page_hit
from .index import VectorIndex, get_embedder
from .llm import FakeLLM
from .pipeline import Pipeline
from .vector_store import QdrantIndex


def _pct(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 2) if values else float("nan")


def bench(cfg: Config, stores: dict[str, dict], k: int = 10, repeats: int = 3, out: str | None = None, log=print) -> dict:
    cfg = replace(cfg, **SETTINGS)
    index = VectorIndex.load(cfg.index_dir)
    embedder = get_embedder(index.embedder_name)
    docs = json.loads(cfg.meta_path.read_text(encoding="utf-8")) if cfg.meta_path.exists() else {}
    indexed = {c.doc_id for c in index.chunks}
    questions = [q for q in dev_questions(cfg, n=0, split="dev") if q["type"] != "unanswerable" and set(q["doc_ids"]) <= indexed]
    qvecs = embedder.encode([q["question"] for q in questions])
    masks = {d: np.array([c.doc_id == d for c in index.chunks]) for d in {q["doc_ids"][0] for q in questions}}
    log(f"{len(index.chunks)} chunks from {len(indexed)} reports, {len(questions)} dev questions")

    def dense(store, scope: str) -> tuple[list[list[int]], list[float]]:
        ids, ms = [], []
        for r in range(repeats):
            for q, v in zip(questions, qvecs):
                d = q["doc_ids"][0]
                kw = {"mask": masks[d], "doc_ids": [d]} if scope == "per_doc" else {}
                t = time.perf_counter()
                hits = store.search(v, k, **kw)
                ms.append((time.perf_counter() - t) * 1000)
                if r == 0:
                    ids.append([i for i, _ in hits])
        return ids, ms

    exact = {s: dense(index, s)[0] for s in ("per_doc", "shared")}
    report = {"date": time.strftime("%Y-%m-%d %H:%M"), "chunks": len(index.chunks), "reports": len(indexed),
              "questions": len(questions), "k": k, "dim": int(index.matrix.shape[1]),
              "vectors_mb": round(index.matrix.nbytes / 2**20, 1), "settings": SETTINGS, "stores": {}}
    for name, opts in stores.items():
        t0 = time.time()
        store = index if opts.get("kind") == "numpy" else QdrantIndex(index, **{k_: v for k_, v in opts.items() if k_ != "kind"})
        if isinstance(store, QdrantIndex):
            store.wait_indexed()
        build_s = round(time.time() - t0, 1)
        row: dict = {"options": opts, "build_seconds": build_s,
                     "indexed_vectors": store.indexed_vectors() if isinstance(store, QdrantIndex) else None}
        pipe = Pipeline(cfg, store, embedder, FakeLLM(responses=[]), docs)
        rag = pipe.rag()
        for scope in ("per_doc", "shared"):
            ids, ms = dense(store, scope)
            recall = np.mean([len(set(a) & set(b)) / max(len(b), 1) for a, b in zip(ids, exact[scope])])
            hits = []
            for q in questions:
                found, _ = rag.retrieve(q["question"], doc_ids=q["doc_ids"] if scope == "per_doc" else None)
                ph = page_hit([(h.chunk.doc_id, h.chunk.page) for h in found], q.get("pages", []))
                if ph is not None:
                    hits.append(float(ph))
            row[scope] = {"recall_vs_exact": round(float(recall), 4), "page_hit": round(float(np.mean(hits)), 3),
                          "dense_ms_p50": _pct(ms, 50), "dense_ms_p95": _pct(ms, 95)}
        report["stores"][name] = row
        log(f"{name}: " + json.dumps(row))
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


DEFAULT_STORES = {
    "numpy exact": {"kind": "numpy"},
    "qdrant, default settings": {"hnsw_ef": 128},
    "qdrant hnsw ef=128": {"hnsw_ef": 128, "indexing_threshold_kb": 500},
    "qdrant hnsw ef=16": {"hnsw_ef": 16, "indexing_threshold_kb": 500},
    "qdrant exact scan": {"exact": True, "indexing_threshold_kb": 500},
}
