"""Evaluate on the development questions without downloading all 84 reports, e.g. in a CPU-only cloud session with
Bedrock as the LLM. The gold set is built over every FinanceBench report, as in the full run, so split_dev_test gives
the same dev questions; then only the reports those questions need are downloaded and indexed. With the right report
given (per_doc), the search never looks outside it, so the scores are comparable with a run on the full corpus."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

from . import financebench as fb
from .config import Config
from .eval.dataset import load_dataset, save_jsonl, split_dev_test
from .eval.run import evaluate
from .index import VectorIndex
from .pipeline import fetch, ingest, load_pipeline

# The best variant of the README tables: "hybrid, per_doc, glossary, k=10"
SETTINGS = {"hybrid": True, "top_k": 10, "query_rewrite": "glossary", "auto_filter": False}


def dev_questions(cfg: Config, n: int = 20, unanswerable: str = "configs/unanswerable.jsonl", split: str = "dev") -> list[dict]:
    """The first n questions of the split (n=0: all). The test split also holds the unanswerable questions."""
    questions = fb.read_jsonl(fb.download_benchmark(cfg.benchmark_dir)["questions"])
    rows = fb.to_gold(questions, keep_docs=set(fb.select_docs(questions)))
    if Path(unanswerable).exists():
        rows += [json.loads(line) for line in Path(unanswerable).read_text(encoding="utf-8").splitlines() if line.strip()]
    path = Path(cfg.data_dir) / "eval" / "gold_all_reports.jsonl"
    save_jsonl(rows, path)
    dev, test = split_dev_test(load_dataset(path))
    rows = dev if split == "dev" else test
    return rows[:n] if n else rows


def prepare(cfg: Config, n: int = 20, log: Callable[[str], None] = print, split: str = "dev") -> list[dict]:
    """Questions with their reports downloaded and indexed (the index is rebuilt only if a report is missing).
    The test split indexes every report: its unanswerable questions name no report, so they search the whole corpus."""
    dev = dev_questions(cfg, n, split=split)
    needed = sorted({d for r in dev for d in r["doc_ids"]})
    if split == "test":
        needed = fb.select_docs(fb.read_jsonl(fb.download_benchmark(cfg.benchmark_dir)["questions"]))
    have = {p.stem for p in cfg.pdf_dir.glob("*.pdf")}
    if not set(needed) <= have or not cfg.meta_path.exists():
        fetch(cfg, log, names=sorted(set(needed) | have))
    try:
        indexed = {c.doc_id for c in VectorIndex.load(cfg.index_dir).chunks}
    except Exception:
        indexed = set()
    if not set(needed) <= indexed:
        ingest(cfg, log)
    return dev


def run(cfg: Config, n: int = 20, modes: tuple[str, ...] = ("agent",), log: Callable[[str], None] = print,
        out: str | Path | None = None, split: str = "dev", resume: bool = False) -> dict:
    """resume: keep each answered question in <out>.<mode>.partial.jsonl and skip those already there, so a run stopped
    by a provider quota continues where it stopped (the final report is written only when every mode is complete)."""
    cfg = replace(cfg, **SETTINGS)
    dev = prepare(cfg, n, log, split)
    pipe = load_pipeline(cfg)
    meter = getattr(getattr(pipe.llm, "client", None), "meter", None)
    start_usd = meter.spent_usd if meter else 0.0
    report: dict = {"date": time.strftime("%Y-%m-%d %H:%M"), "model": cfg.llm_model, "backend": cfg.llm_backend,
                    "agent_impl": cfg.agent_impl, "agent_tools": cfg.agent_tools, "split": split, "questions": len(dev), "settings": {**SETTINGS, "scope": "per_doc"},
                    "embedder": pipe.index.embedder_name, "results": {}}
    for mode in modes:
        t0 = time.time()
        before = meter.spent_usd if meter else 0.0
        ckpt = f"{out}.{mode}.partial.jsonl" if (resume and out) else None
        res = evaluate(dev, pipe, mode=mode, scope="per_doc", log=log, checkpoint=ckpt)
        res["summary"]["seconds"] = round(time.time() - t0)
        if meter:
            res["summary"]["cost_usd"] = round(meter.spent_usd - before, 4)
        report["results"][mode] = res
        log(f"{mode}: " + json.dumps(res["summary"]))
    if meter:
        report["cost_usd"] = round(meter.spent_usd - start_usd, 4)
        report["meter"] = meter.summary()
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report
