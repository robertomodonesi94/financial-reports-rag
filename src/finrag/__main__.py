"""Command line: python -m finrag <command> [options]"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import financebench as fb
from .config import Config
from .eval.dataset import load_dataset, sample, save_jsonl
from .eval.generate import propose_questions
from .eval.run import compare, to_markdown
from .pipeline import fetch, ingest, load_pipeline

# Every variant spells out all the retrieval settings, so the comparison does not depend on configs/default.yaml.
_BASE = {"hybrid": True, "top_k": 5, "query_rewrite": "none", "auto_filter": False}
_BEST = {"hybrid": True, "top_k": 10, "query_rewrite": "glossary", "auto_filter": True}
VARIANTS = {
    # baseline and single changes (compare each one with "hybrid, shared")
    "dense, shared": {**_BASE, "hybrid": False},
    "hybrid, shared": dict(_BASE),
    "hybrid, shared, k=10": {**_BASE, "top_k": 10},
    "hybrid, shared, glossary": {**_BASE, "query_rewrite": "glossary"},
    "hybrid, shared, llm rewrite": {**_BASE, "query_rewrite": "llm"},
    "hybrid, auto filter": {**_BASE, "auto_filter": True},
    # everything together (the configuration in configs/default.yaml)
    "hybrid, auto filter, glossary, k=10": dict(_BEST),
    # upper bound: the right report is given (not available in real use)
    "hybrid, per_doc": {**_BASE, "scope": "per_doc"},
    "hybrid, per_doc, glossary, k=10": {**_BEST, "auto_filter": False, "scope": "per_doc"},
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="finrag")
    ap.add_argument("--config", default="configs/default.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download the FinanceBench questions and the reports they need")
    f.add_argument("--max-docs", type=int, default=None, help="only the N most-asked reports (default: config max_docs, 0 = all)")

    sub.add_parser("ingest", help="read the PDFs in data/pdf, chunk them page by page, embed and build the index")

    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--mode", choices=["rag", "agent"], default="rag")
    a.add_argument("--doc", action="append", help="search only this report (repeatable), e.g. --doc 3M_2018_10K")

    m = sub.add_parser("make-gold", help="turn the FinanceBench questions on the indexed reports into data/eval/gold.jsonl")
    m.add_argument("--out", default="data/eval/gold.jsonl")
    m.add_argument("--unanswerable", default="configs/unanswerable.jsonl", help="your hand-written questions, appended to the gold set")

    g = sub.add_parser("eval-generate", help="draft extra questions from random chunks (you must review them)")
    g.add_argument("--n", type=int, default=20)
    g.add_argument("--out", default="data/eval/draft.jsonl")

    e = sub.add_parser("eval", help="evaluate variants on the gold dataset")
    e.add_argument("--dataset", default="data/eval/gold.jsonl")
    e.add_argument("--mode", choices=["retrieval", "rag", "agent"], default="rag",
                   help="retrieval = score only the search, no answers generated (fast)")
    e.add_argument("--limit", type=int, default=0, help="N answerable questions at random (fixed seed) + all unanswerable; 0 = all")
    e.add_argument("--variant", action="append", choices=list(VARIANTS), help="default: all variants")
    e.add_argument("--out", default="data/eval/results.json")

    d = sub.add_parser("dev-eval", help="dev questions only: download and index just their reports, then evaluate "
                                         "(best variant, per_doc); used with Bedrock in CPU-only sessions")
    d.add_argument("--n", type=int, default=20, help="first N dev questions (default 20, as in the README agent table)")
    d.add_argument("--mode", action="append", choices=["rag", "agent", "llamaindex-default", "llamaindex-hybrid", "retrieval",
                                                        "retrieval-llamaindex-default", "retrieval-llamaindex-hybrid"],
                   help="default: agent; llamaindex-*: the RAG rebuilt with LlamaIndex (llamaindex_rag.py); "
                        "retrieval*: score only the search (no LLM call)")
    d.add_argument("--out", default="data/eval/dev_eval.json")
    d.add_argument("--resume", action="store_true", help="keep answered questions in <out>.<mode>.partial.jsonl and continue "
                   "from there (for provider quotas that stop a run)")
    d.add_argument("--split", choices=["dev", "test"], default="dev", help="test: report once, at the end (indexes all reports)")
    d.add_argument("--model", help="override llm_model, e.g. eu.amazon.nova-pro-v1:0")
    d.add_argument("--impl", choices=["json", "native"], help="override agent_impl")
    d.add_argument("--tools", choices=["local", "mcp"], help="override agent_tools (mcp: the agent calls the MCP server)")
    d.add_argument("--prepare-only", action="store_true", help="download and index the reports the questions need, then stop "
                   "(no LLM call: run it before the cloud credentials, which last one hour)")
    d.add_argument("--cost-file", help="override cost_file (total spend kept across runs)")
    d.add_argument("--cost-cap", type=float, help="override cost_cap_usd")

    v = sub.add_parser("bench-store", help="exact NumPy index against Qdrant on the dev questions (no LLM, cost zero)")
    v.add_argument("--qdrant-url", default="http://localhost:6333")
    v.add_argument("--repeats", type=int, default=3, help="timing passes over the questions")
    v.add_argument("--out", default="data/eval/bench_store.json")

    s = sub.add_parser("mcp", help="serve the agent's tools over the Model Context Protocol (stdio by default)")
    s.add_argument("--http", action="store_true", help="Streamable HTTP at http://HOST:PORT/mcp instead of stdio")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8001)

    t = sub.add_parser("track", help="log the evaluation reports into MLflow (one run per report and mode)")
    src = t.add_mutually_exclusive_group()
    src.add_argument("--git-ref", default="origin/eval-results", help="read the reports from this git ref (default)")
    src.add_argument("--dir", help="read the reports from this folder instead")
    t.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    t.add_argument("--split", default="test", help="split of the leaderboard printed at the end")

    b = sub.add_parser("bedrock-ping", help="one tiny Bedrock call: checks the API key and the model access (cost ~0)")
    b.add_argument("--model", default=None)
    b.add_argument("--cost-file", default=None)

    args = ap.parse_args(argv)
    cfg = Config.load(args.config, max_docs=getattr(args, "max_docs", None))

    if args.cmd == "fetch":
        fetch(cfg)
    elif args.cmd == "ingest":
        ingest(cfg)
    elif args.cmd == "ask":
        pipe = load_pipeline(cfg)
        if args.mode == "rag":
            res = pipe.rag().ask(args.question, doc_ids=args.doc).to_dict()
        else:
            res = pipe.agent().run(args.question, doc_ids=args.doc).to_dict()
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "make-gold":
        questions = fb.read_jsonl(fb.download_benchmark(cfg.benchmark_dir)["questions"])
        indexed = {p.stem for p in cfg.pdf_dir.glob("*.pdf")}
        rows = fb.to_gold(questions, keep_docs=indexed)
        n_fb = len(rows)
        mine = Path(args.unanswerable)
        if mine.exists():
            own = [json.loads(line) for line in mine.read_text(encoding="utf-8").splitlines() if line.strip()]
            rows += own
            pending = sum(1 for r in own if not r.get("reviewed", True))
            print(f"+ {len(own)} questions from {mine}" + (f" ({pending} not reviewed yet: skipped by the evaluation)" if pending else ""))
        save_jsonl(rows, args.out)
        print(f"{n_fb}/{len(questions)} FinanceBench questions have their reports indexed -> {args.out}.")
    elif args.cmd == "dev-eval":
        from dataclasses import replace

        from .dev_eval import SETTINGS, prepare, run
        if args.prepare_only:
            rows = prepare(replace(cfg, **SETTINGS), args.n, split=args.split)
            print(f"{len(rows)} {args.split} questions ready")
            return
        over = {"llm_model": args.model, "agent_impl": args.impl, "agent_tools": args.tools, "cost_file": args.cost_file, "cost_cap_usd": args.cost_cap}
        cfg = replace(cfg, **{k: v for k, v in over.items() if v is not None})
        from .errors import StopEvaluation
        try:
            report = run(cfg, args.n, tuple(args.mode or ["agent"]), out=args.out, split=args.split, resume=args.resume)
        except StopEvaluation as e:
            raise SystemExit(f"stopped: {e}\n" + ("answered questions are kept: run the same command again to continue"
                                                   if args.resume else "use --resume to keep answered questions"))
        print(json.dumps({m: r["summary"] for m, r in report["results"].items()}, indent=1))
        if "cost_usd" in report:
            print(f"cost of this run: {report['cost_usd']} USD; total {report['meter']['spent_usd']} of {report['meter']['cap_usd']}")
    elif args.cmd == "bench-store":
        from .bench_store import DEFAULT_STORES, bench
        stores = {n: ({"url": args.qdrant_url, **o} if o.get("kind") != "numpy" else o) for n, o in DEFAULT_STORES.items()}
        bench(cfg, stores, repeats=args.repeats, out=args.out)
    elif args.cmd == "track":
        from .tracking import leaderboard, log_reports, reports_from_dir, reports_from_git
        reports = reports_from_dir(args.dir) if args.dir else reports_from_git(args.git_ref)
        print(f"{len(reports)} reports; {log_reports(reports, args.tracking_uri)}")
        print(leaderboard(args.tracking_uri, split=args.split).to_string(index=False))
    elif args.cmd == "mcp":
        from .mcp_server import serve
        serve(cfg, http=args.http, host=args.host, port=args.port)
    elif args.cmd == "bedrock-ping":
        from .bedrock import BedrockClient, CostMeter
        meter = CostMeter(cap_usd=max(cfg.cost_cap_usd, 0.01), path=args.cost_file)
        client = BedrockClient(args.model or cfg.llm_model, cfg.bedrock_region, meter, retries=1, transport=cfg.bedrock_transport, top_k=cfg.bedrock_top_k)
        try:
            data = client.converse([{"role": "user", "content": [{"text": "Reply with the word ok."}]}], max_tokens=5)
            print("OK", json.dumps(data["output"]["message"]["content"]), json.dumps(data.get("usage")))
        except Exception as e:
            msg = str(e)
            kind = ("BLOCKED_BY_POLICY" if "service control policy" in msg      # e.g. the AWS Free account plan
                    else "NO_KEY" if ("401" in msg or "403" in msg) and "AccessDenied" not in msg
                    else "NO_MODEL_ACCESS" if "AccessDenied" in msg or "not authorized" in msg.lower() else "ERROR")
            print(kind, re.sub(r"\b\d{12}\b", "<account>", msg)[:300])   # no account id in logs
            raise SystemExit(2)
    elif args.cmd == "eval-generate":
        pipe = load_pipeline(cfg)
        rows = propose_questions(pipe.index.chunks, pipe.llm, n=args.n)
        save_jsonl(rows, args.out)
        print(f"{len(rows)} draft questions in {args.out}. Review each one, fix it, set reviewed=true, then append to gold.jsonl.")
    elif args.cmd == "eval":
        pipe = load_pipeline(cfg)
        examples = sample(load_dataset(args.dataset), args.limit)
        variants = {k: v for k, v in VARIANTS.items() if not args.variant or k in args.variant}
        results = compare(examples, pipe, variants, args.mode)
        print(to_markdown(results))
        save_jsonl([{"variant": k, **v} for k, v in results.items()], args.out)


if __name__ == "__main__":
    main()
