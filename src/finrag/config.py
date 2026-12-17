"""Configuration: one dataclass, loadable from YAML, overridable from the command line."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    # data
    data_dir: str = "data"
    max_docs: int = 0            # 0 = every report referenced by the FinanceBench questions
    # chunking (inside each PDF page, so every chunk keeps its page number)
    pdf_layout: str = "rows"   # rows: table rows rebuilt from word positions | plain: PyMuPDF default (before 2026-11-29)
    chunk_words: int = 220
    overlap_words: int = 40
    # retrieval
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"  # "hashing" = no-download lexical baseline
    vector_store: str = "numpy"   # numpy: exact cosine in memory | qdrant: a Qdrant collection (HNSW)
    qdrant_url: str = "http://localhost:6333"   # or "memory" (qdrant-client local mode, no server)
    qdrant_collection: str = "finrag"
    qdrant_hnsw_ef: int = 128     # search-time breadth of the HNSW graph: higher = closer to exact, slower
    top_k: int = 5
    hybrid: bool = True
    query_rewrite: str = "none"   # none | glossary | llm: extra search phrasings in filing vocabulary
    auto_filter: bool = False     # search only the reports of the company/years named in the question
    # generation
    llm_backend: str = "hf"  # hf | openai_compat | bedrock | fake
    llm_model: str = "Qwen/Qwen3-8B"  # Apache 2.0; mistralai/Mistral-7B-Instruct-v0.3 was the default until 2026-12-03
    llm_base_url: str = "http://localhost:8000/v1"
    max_new_tokens: int = 400
    max_context_chars: int = 10000  # text of the sources given to the model (~3-4k tokens: fits a T4 with a 7B model in 4 bit)
    temperature: float = 0.0
    # agent
    agent_max_steps: int = 6
    agent_seed_k: int = 0         # native agent: >0 = start from a search of the question with this k (the RAG's top_k)
    agent_seed_note: bool = False # with agent_seed_k: tell the agent to answer from that search when it already suffices
    agent_impl: str = "json"      # json: the model writes one JSON object per turn | native: Bedrock tool calling
    agent_tools: str = "local"    # local: tools called in-process | mcp: through the MCP server (python -m finrag mcp)
    # Amazon Bedrock (llm_backend: bedrock); llm_model is then a model or inference profile id, e.g. eu.amazon.nova-2-lite-v1:0
    bedrock_region: str = "eu-north-1"
    bedrock_transport: str = "https"   # https: Bedrock API key (Bearer) | boto3: IAM credentials (Lambda)
    bedrock_top_k: int = 0             # >0: sample only from the top k tokens (1 = greedy; temperature 0 alone still varies)
    # Hosted APIs in the OpenAI format (llm_backend: openai_api): OpenAI, or Gemini through its OpenAI-compatible endpoint
    llm_api_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key_env: str = "GEMINI_API_KEY"   # environment variable with the key (none: a proxy may inject it)
    llm_price_per_1k: tuple = ()               # (input, output) USD per 1K tokens; (0, 0) on a free tier
    llm_min_interval_s: float = 0.0            # space calls to stay under the requests-per-minute limit
    llm_reasoning_effort: str = ""             # "none"/"low" for thinking models, so thinking does not use max_new_tokens
    cost_cap_usd: float = 2.0     # calls stop before the total spend could pass this
    cost_file: str = ""           # JSON file that keeps the total across runs ("" = this run only)

    @property
    def pdf_dir(self) -> Path:
        return Path(self.data_dir) / "pdf"

    @property
    def benchmark_dir(self) -> Path:
        return Path(self.data_dir) / "financebench"

    @property
    def meta_path(self) -> Path:
        return Path(self.data_dir) / "documents.json"

    @property
    def index_dir(self) -> Path:
        return Path(self.data_dir) / "index"

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides) -> "Config":
        values: dict = {}
        if path and Path(path).exists():
            values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        values.update({k: v for k, v in overrides.items() if v is not None and k in known})
        return cls(**values)
