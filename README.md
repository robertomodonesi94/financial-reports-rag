# finrag: a RAG assistant and agent over company financial reports, evaluated on FinanceBench

Question answering over **annual and quarterly reports of listed companies** (10-K, 10-Q, 8-K, earnings releases).
It retrieves passages, answers with numbered citations that point to a **document and a page**, **abstains when the
reports do not contain the answer**, and includes a tool-using agent (search, document lookup, calculator), a FastAPI
service and a reproducible evaluation harness.

Evaluation uses the open sample of **FinanceBench** (150 questions written and checked by financial analysts, with the
evidence page for each answer; [Islam et al., 2023](https://arxiv.org/abs/2311.11944)), plus unanswerable questions written by hand.
Questions need information extraction from long PDFs, tables and numerical reasoning: a hard, realistic test for a small model.

> **Status (December 2026):** finished as a portfolio project. Results below are measured. With **Amazon Bedrock** (Nova 2 Lite)
> the tool-using agent gives the right figure on 48% of the unseen test questions; it is served by **AWS Lambda**. The agent's
> tools are also served over **MCP**, and **Qdrant** and **LlamaIndex** were measured against the hand-written pipeline (see
> *MCP server, Qdrant and LlamaIndex*). That comparison found that the scoring rule under-counted the RAG: scored on the whole
> answer, RAG, LlamaIndex and agent are within 2 questions of 83. CI runs the 117 tests and builds and tests the Docker image on every push;
> it also deploys the API to a local **Kubernetes** cluster (kind) and checks a **Terraform** version of the AWS setup (validated and
> planned, not applied). Evaluation reports are logged in **MLflow** (see *Platform*). Through an **OpenAI-format** client the
> same agent also runs on **Gemini 3.5 Flash Lite** (free tier): 69% right figures on the same test questions (see *OpenAI-format API: Gemini*).

## What is in it

| Part | What it does |
|---|---|
| `financebench.py` | Downloads the FinanceBench questions, the document list and the PDFs; page-level text extraction (PyMuPDF) |
| `chunking.py`, `index.py` | Word windows **inside each page** (every chunk keeps its page number); sentence-transformers embeddings or a dependency-free hashing baseline; exact cosine index |
| `retrieve.py` | Dense search, BM25 and reciprocal rank fusion (hybrid); optional restriction to some documents; fusion of several query phrasings |
| `query.py` | Query-side fixes: filing-vocabulary glossary, LLM query rewrite, company/fiscal-year report filter |
| `rag.py` | Prompt with numbered sources (report + page), citation parsing and validation, abstention detection |
| `agent.py`, `tools.py` | Agent that emits one JSON action per turn: `list_documents`, `search_corpus`, `get_document_info`, `calculate` (safe arithmetic) |
| `llm.py` | One interface, three backends: local Hugging Face model in 4-bit, any OpenAI-compatible server, scripted fake for tests |
| `eval/` | Gold dataset format, metrics (document and page hit, number match, abstention...), draft-question generator, comparison of configurations |
| `api.py` | FastAPI service: `GET /health`, `POST /ask` |
| `mcp_server.py`, `mcp_client.py` | MCP server for the agent's tools (stdio, Streamable HTTP) and the client the agent uses with `agent_tools: mcp` |
| `vector_store.py`, `bench_store.py` | Qdrant as the vector store (HNSW, report filter) and its benchmark against the exact index |
| `llamaindex_rag.py` | The RAG rebuilt with LlamaIndex (documented setup and hybrid), on the same chunks, vectors and LLM client |
| `bedrock.py`, `native_agent.py` | Amazon Bedrock Converse client with a hard spending cap; agent on native tool calling, with `read_page` and a first search seeded from the RAG retrieval |
| `openai_api.py` | Client for the OpenAI Chat Completions format (tool calls included), translated to and from the Converse shape the agent uses; Gemini through its OpenAI-compatible endpoint |
| `tracking.py` | Evaluation reports into MLflow: one run per report and mode, with parameters, metrics and per-question rows |
| `deploy/` | CloudFormation bootstrap (OIDC role, ECR, S3, Lambda role), evaluation requests run by GitHub Actions, signed smoke test |
| `deploy/k8s/`, `deploy/terraform/` | Kubernetes manifests (kustomize: base + kind overlay) and the same AWS setup as the CloudFormation template in Terraform |

```
FinanceBench ──► fetch: questions + PDFs ──► pages ──► chunks (with page) ──► embeddings ──► VectorIndex ─┐
                                                                                                         ├─► Retriever (dense + BM25 + RRF,
question (+ optional report) ────────────────────────────────────────────────────────────────────────────┘    all reports or one)
                                   ┌──────────────────────────────────────────────────────────────────────────────┘
                                   ▼
                    RAG: prompt with [1]..[k] sources (report, page) ──► LLM ──► answer + validated citations / abstention
                    Agent: LLM ⇄ tools (list, search, document info, calculator) ──► final answer + supported sources
```

## Quick start on Google Colab (free GPU)

Open `notebooks/colab_run.ipynb`, or:

```bash
pip install -q -e ".[ml]"
python -m finrag fetch                 # FinanceBench questions + the ~84 reports they need (--max-docs 20 for a quick run)
python -m finrag ingest                # read pages, chunk, embed, index
python -m finrag make-gold             # FinanceBench questions on the indexed reports -> data/eval/gold.jsonl
python -m finrag ask "What is the FY2018 capital expenditure amount (in USD millions) for 3M?" --doc 3M_2018_10K
python -m finrag ask --mode agent "By how much did 3M's capital expenditure change between FY2017 and FY2018, in percent?"
```

Your own PDFs work too: copy them into `data/pdf/` and run `ingest` (the file name becomes the document id).

The default model is a 7B instruct model loaded in 4 bit (it fits a free Colab T4). It is a config value:
`llm_model: Qwen/Qwen3-8B` (Apache 2.0, the default since 3 December 2026; its "thinking" mode is switched off) or `mistralai/Mistral-7B-Instruct-v0.3`, used for the results below. **Check the model licence before you use or publish results.**

## Local run without GPU or downloads

```bash
pip install -e ".[api,dev]"
pytest                      # 117 tests (MCP, Qdrant, LlamaIndex and MLflow ones need the extras: .[mcp,qdrant,llamaindex,tracking]): retrieval, page-aware chunking, citations, agent loop, metrics, API (fake LLM, hashing embedder)
```

Set `embedder: hashing` and `llm_backend: fake` to exercise the whole pipeline offline.

## Evaluation

The gold set is a JSONL file (`eval/dataset.py` documents the format):

```json
{"id": "financebench_id_03029", "question": "What is the FY2018 capital expenditure amount (in USD millions) for 3M? ...",
 "answer": "$1577.00", "doc_ids": ["3M_2018_10K"], "pages": [["3M_2018_10K", 59]], "type": "factual", "source": "financebench"}
{"id": "u01", "question": "What was Boeing's employee turnover rate in Italy in FY2022?", "answer": "",
 "doc_ids": ["BOEING_2022_10K"], "type": "unanswerable", "source": "mine"}
```

`make-gold` converts the FinanceBench questions and appends the hand-written unanswerable questions of `configs/unanswerable.jsonl` (each one checked against the report text; `why` says why it cannot be answered, and some contain near-miss words on purpose, e.g. 'Brazil' appears in Amazon's report only as a website).
`eval-generate` drafts extra questions from random chunks: **every draft must be reviewed and corrected by hand** (`reviewed: true`).

```bash
python -m finrag eval --mode retrieval                 # search only, all questions, every variant: fast
python -m finrag eval --limit 40                       # 40 answerable questions at random (fixed seed) + all unanswerable
python -m finrag eval --mode agent --limit 20 --variant "hybrid, per_doc"
```

**Development and test questions.** The 40 questions read while building the system are the development set (`split_dev_test`); all choices, including the glossary, are made on them. The other questions are the test set, used once for the reported numbers: tuning and measuring on the same questions would inflate the results.

Variants change one thing at a time, so each change can be measured against `hybrid, shared`:
`k=10` (10 chunks instead of 5), `glossary` (adds filing line-item names), `llm rewrite` (the model rewrites the question),
`auto filter` (only the reports of the company and fiscal years named in the question), and all of them together.
*Shared* searches all reports at once (a company-wide assistant); *per_doc* is handed the right report (FinanceBench's single-document
setting) and is an upper bound, not something available in real use.

Metrics (cheap and transparent; read the answers too):

| Metric | Meaning |
|---|---|
| `doc_hit`, `page_hit` | a retrieved chunk comes from the gold report / lies on the gold evidence page |
| `number_match` | the answer contains the gold figure within 1% (lenient on million/billion and ratio/percent) |
| `wrong_answer_rate` | among the answers given (not abstentions), the share with a wrong figure: confidently wrong |
| `f1` | token overlap with the gold answer (screening only: it under-scores correct paraphrases) |
| `citation_precision`, `invalid_citation_rate` | cited reports that are gold reports; answers citing sources that do not exist |
| `false_abstention`, `abstention_accuracy` | abstains on an answerable question; abstains on an unanswerable one |

### Results

Setup: Mistral-7B-Instruct-v0.3 in 4 bit (nf4) on a free Colab T4 (the default model is now Qwen3-8B, see *Model comparison*), embeddings `all-MiniLM-L6-v2`, chunks of 220 words with 40 of overlap,
84 reports, 37,634 chunks. The 150 FinanceBench questions are split into a **development set** (40 questions read while building the
system, used for every choice) and a **test set** (the other 110 + 8 hand-written unanswerable questions, used once).
`page_hit` counts the gold evidence page among the chunks; the same figure can appear on other pages, so it is a strict measure.

**Retrieval, test set (110 questions never used for tuning, December 2026)**

| variant | doc_hit | page_hit |
|---|---|---|
| hybrid, all reports, k=5 (baseline) | 0.66 | 0.23 |
| **company/year filter + glossary + k=10** | **0.99** | **0.64** |
| right report given by hand, k=5 (oracle for the filter) | 1.00 | 0.47 |

The report filter fires on 98% of the questions and picks the right report 99% of the time. On the development set the same change
went from 0.25 to 0.68: the gain carries over to unseen questions.

**What each change is worth (retrieval, development set, 40 questions, plain PDF text)**

| variant | doc_hit | page_hit |
|---|---|---|
| dense, all reports | 0.70 | 0.28 |
| hybrid (dense + BM25), all reports | 0.70 | 0.25 |
| + k=10 | 0.82 | 0.35 |
| + glossary | 0.70 | 0.30 |
| + LLM query rewrite | 0.62 | 0.28 |
| + company/year filter | 0.93 | 0.40 |
| filter + glossary + k=10 | 0.97 | 0.68 |

The filter is the single most useful change; the changes are worth more together (+43 points) than one by one (+30), because filing
vocabulary helps once the wrong companies are out. The LLM rewrite is slower and worse at finding the report: dropped. Hybrid search does
not beat dense search with this embedder.

**Answers, development set (40 questions, 34 with a figure)**

| variant | right figure | wrong answers among those given | citation precision | false abstention |
|---|---|---|---|---|
| baseline | 3/34 (0.09) | 0.88 | 0.56 | 0.50 |
| filter + glossary + k=10, table rows, `Final answer`, calculator | **12/34 (0.35)** | 0.57 | 0.79 | 0.20 |

With 34 questions one answer is worth 3 points: differences below ~6-9 points are noise. The answer evaluation on the test set was
not completed (free Colab session limits), so answer quality is reported on the development set only.

**Error analysis (real cases)**

1. *Vocabulary mismatch.* "What is 3M's FY2018 capital expenditure?": the cash-flow statement prints "Purchases of property, plant and
   equipment (1,577)". BM25 ranked that page 251st with the short question. Fixed with the glossary and the report filter.
2. *Tables lost their structure.* Amcor's balance sheet was retrieved, yet the model answered that it had no receivables: plain extraction
   returns one cell per line ("Trade receivables, net" / "1,615.9" / "1,864.3") and chunking removed line breaks. Rows are now rebuilt from
   word positions and each chunk repeats the statement title and column years.
3. *Wrong arithmetic.* Amazon's FY2017 revenue growth was answered as 66.1%, then as 32.6% with the right figures (177,866 and 135,987)
   in the formula; the correct value is 30.8%. The model now writes the formula and the code computes it. The model writes an evaluable formula only in a few answers, so the measured gain is small (+1 question).
4. *Fewer abstentions are not progress by themselves.* The table fix and the `Final answer` format, introduced together, halved the
   abstentions (0.40 → 0.20) but the extra answers were mostly wrong: confidently wrong answers are now measured separately (`wrong_answer_rate`).
5. *The benchmark can be imprecise.* For "As of Q2 2023, is Pfizer spinning off any large business segment?" the gold answer is
   "Upjohn"; page 41 of the 10-Q only reports the remaining costs of a separation completed in 2020.

Bugs found by reading answers rather than metrics: outflows in parentheses were parsed as negative numbers, citation markers `[1]` were
read as figures, and computed values in scientific notation (`8.4e+09`) were not matched. Each one now has a test.

### Model comparison

Same 20 development questions, Colab L4, best variant (hybrid, per_doc, glossary, k=10):

| | RAG number_match (40 dev) | Agent number_match (20 dev) | Agent answered | Repeated tool calls |
|---|---|---|---|---|
| Mistral-7B-Instruct-v0.3 | 0.35 | 0.00 | 13/20 | 30 |
| Qwen3-8B (thinking off) | 0.32 | 0.12 | 17/20 | 14 |

For RAG the two models are equivalent (the gap is within noise on 40 questions). For the agent the model matters: Qwen3 follows
the JSON protocol and uses the calculator, Mistral loops. Qwen3-8B is therefore the default.

**Local models:** with 7-8B models the agent does not work well (0.12, wrong_answer_rate 0.86): right figures read, then a different
number reported, or calculator inputs that are not in the reports. Two checks were added for this: the calculator refuses figures
that no search returned, and a final answer that does not report the last calculation is sent back once. With a stronger model on
Amazon Bedrock the same tools work: see the next section.

## Amazon Bedrock and AWS

The same pipeline runs with **Amazon Nova 2 Lite** on Amazon Bedrock (EU inference profile, region eu-north-1), and the agent uses
Bedrock's **native tool calling** (Converse API) instead of the JSON protocol of the local models.

**Test set (118 questions never used for tuning: 110 answerable, 83 with a figure, 8 unanswerable), run once**

| | right figure | false abstention | wrong answers among those given | abstains on unanswerable | cost |
|---|---|---|---|---|---|
| RAG (filter + glossary + k=10) | 26/83 (0.31)* | 0.25 | 0.57 | 8/8 | $0.25 |
| **agent** | **40/83 (0.48)** | 0.19 | 0.43 | 4/8 | $2.01 |

\* Scored on the RAG's `Final answer:` line. Scored on the whole answer it is 38/83 (0.46): see the scoring audit in
*MCP server, Qdrant and LlamaIndex*. The agent's answer is its final text, so both rules give it 40/83.

The agent gets 17 figures the RAG misses, the RAG 3 that the agent misses (final-line scoring). Citation precision is 1.0 for both: every cited
report is the right one, and no answer cites a source that does not exist. The agent costs about 8 times more ($0.017 per question) and takes about 17 s per question against 2.5 s.
Its weak point is abstention: it answers 4 of the 8 unanswerable questions.

**How the agent got there (development set, 40 questions, 34 with a figure)**

| change | agent right figures |
|---|---|
| native tool calling, 6 steps (first runs on 20 questions) | 0.18 |
| 8 steps, `read_page` (the whole page of a table) | 10/34 (0.29) |
| **first search seeded with the RAG retrieval of the question (k=10)** | **15/34 (0.44)** |
| discarded: ratio definitions in the prompt, 10 steps, a note to answer from the first search | no gain |

The agent was losing at search: its own `search_corpus` calls return 4 short snippets, while the RAG reads 10 chunks. Handing it
the RAG retrieval as a first tool result, and letting it read pages and calculate from there, cut false abstentions from 0.38 to 0.23.

**Run-to-run noise.** The same configuration scored 0.35 and 0.18 on two runs of 20 questions at temperature 0; greedy decoding
(`topK=1`) left 3 of 20 questions changing outcome. Changes were therefore compared on all 40 development questions and kept only
above 3 questions of gain; on 20 questions, earlier "gains" of one question were noise.

**Model or method?** Nova Pro (a larger, pricier model) on the same 40 development questions: agent 16/34, RAG 13/34, against
15/34 and 16/34 with Nova 2 Lite. The larger model does not change the picture: the gain comes from the agent design.

**Infrastructure** (`deploy/bootstrap.yaml`, `.github/workflows/eval-aws.yml`, `deploy-aws.yml`)

- **No keys stored anywhere.** GitHub Actions gets short-lived credentials through **OIDC**; the IAM role trusts only the `main`
  branch of this repository and holds only the permissions that evaluation and deploy need.
- **Evaluations as code.** Pushing `eval/request.json` runs the requested evaluations on Bedrock; results and the total spend are
  committed to the `eval-results` branch. A **spending cap** in the client refuses any call that could pass the budget.
- **Serverless API.** `deploy-aws.yml` builds the index, uploads it to **S3**, pushes a container image to **ECR** and updates an
  **AWS Lambda** function (FastAPI behind the Lambda Web Adapter, ONNX embeddings, no torch). The function URL requires **IAM
  authentication** (SigV4), so nobody outside the account can call it; a signed smoke test checks `/health` and `/ask` after each deploy.

Problems met on the way, each fixed in the code or the template: Bedrock API keys denied by an organisation policy (moved to IAM
roles), OIDC subject claims that now carry numeric ids, Bedrock throttling on a new account (adaptive retries), Lambda rejecting
multi-platform image indexes (`--provenance=false`), ECR access for Lambda (repository policy), and one-hour role sessions that
expired in the middle of a long evaluation (the workflow now downloads and indexes the reports before taking the credentials).

## OpenAI-format API: Gemini

The Bedrock client speaks the Converse API. `openai_api.py` adds a client for the **OpenAI Chat Completions format** (messages,
`tools`, `tool_calls`) and translates it to and from the Converse shape that the RAG and the native agent already use, so both run
unchanged on any OpenAI-compatible provider (`llm_backend: openai_api`). Measured with **Gemini 3.5 Flash Lite** on Google's
OpenAI-compatible endpoint, free tier (`configs/gemini.yaml`). Retrieval and agent settings are copied from the Bedrock
configuration; the development set was used only to get the client working, not to tune anything.

**Test set (the same 118 questions as the Bedrock table), run once**

| | right figure | false abstention | wrong answers among those given | abstains on unanswerable | cost |
|---|---|---|---|---|---|
| RAG | 23/83 (0.28)* | 0.45 | 0.48 | 8/8 | $0 (free tier) |
| **agent** | **57/83 (0.69)** | 0.09 | 0.24 | 7/8 | $0 (free tier) |
| *Nova 2 Lite on Bedrock, for reference* | *RAG 26/83, agent 40/83* | | | *RAG 8/8, agent 4/8* | *$0.25 + $2.01* |

\* Final-line scoring, like the Bedrock RAG row. On the 40 development questions: RAG 14/34, agent 24/34 (Nova 2 Lite agent: 15/34).

Same tools, same retrieval, same seeded first search: with Gemini the agent gets 17 more figures than with Nova 2 Lite, abstains less
on answerable questions and more often on unanswerable ones. The RAG is level (3 questions apart is within run-to-run noise).
This compares two models, not two methods, and each number comes from a single run.

What it took, each fixed in the code with a test:

- **Thought signatures.** Gemini 3 attaches a signature to each tool call (`extra_content.google.thought_signature`) and rejects the
  next request if it is not sent back. The first search, injected by the code rather than chosen by the model, has none and gets the
  placeholder Google documents for that case. Before the fix every agent question failed.
- **Free-tier limits.** 500 requests per day per model. A 429 that names a daily limit stops the run (`QuotaExhausted`) instead of
  failing every remaining question, and waits on other 429s are capped at 2 minutes. `dev-eval --resume` keeps a per-question
  checkpoint: the agent's test run was done once over two days (100 + 18 questions, same code and configuration).
- **Spending cap.** The same meter as Bedrock: prices come from the configuration (0 on the free tier), and a model without a
  known price is refused rather than run uncapped.

The Gemini runs were made from a development session, not by `eval-aws.yml`; their reports are on the `eval-results` branch
(`2026-12-17-gemini-local/`) and in MLflow. Only public filings and FinanceBench questions were sent to the API.

## MCP server, Qdrant and LlamaIndex

Three additions, each measured against what was already there.

### MCP server for the agent's tools

`python -m finrag mcp` serves `list_documents`, `search_corpus`, `get_document_info`, `read_page` and `calculate` over the
**Model Context Protocol** (official Python SDK, stdio or Streamable HTTP), so any MCP client can use the report corpus:

```bash
pip install -e ".[onnx,mcp]"
python -m finrag mcp                                   # stdio: for Claude Desktop, Claude Code, an IDE
python -m finrag mcp --http --port 8001                # Streamable HTTP at http://127.0.0.1:8001/mcp
claude mcp add finrag -- python -m finrag mcp          # e.g. register it in Claude Code
```

The project's own agent can reach its tools the same way (`agent_tools: mcp` or `dev-eval --tools mcp`): it starts the server as a
subprocess and every tool call becomes an MCP `tools/call`. The server wraps the same `ToolBox`, so nothing else changes.

- **Tests** check that the served tools take the agent's arguments, that every result through MCP equals the local one, and that a
  whole agent run sends the model exactly the same messages with local and MCP tools (scripted model, `tests/test_mcp.py`).
- **On Bedrock**, the agent over MCP got 7/17 right figures on the first 20 development questions, against 8/17 for the same
  configuration with local tools earlier: one question changed, which is the run-to-run noise measured above. Cost $0.33.
- Tool errors (unknown report, an expression that is not arithmetic) go back to the model as MCP tool errors with their message;
  a server that fails to start raises an error instead of leaving the agent waiting.

### Qdrant instead of the exact NumPy index

`vector_store: qdrant` keeps the vectors in a **Qdrant** collection (HNSW graph, keyword index on the report id for the per-report
filter); BM25, fusion, tools and agent do not change. `python -m finrag bench-store` compares the stores on the same chunks and
vectors with the 40 development questions (no LLM call). All 84 reports, 37,640 chunks, 384-dimensional MiniLM vectors (55 MB):

| store | recall@10 vs exact, all reports | right page in top 10, all reports | right page, given report | search latency p50 / p95 |
|---|---|---|---|---|
| NumPy, exact (in process) | 1.00 | 0.40 | 0.78 | 0.9 / 1.3 ms |
| Qdrant HNSW, `hnsw_ef=128` | 0.99 | 0.40 | 0.78 | 2.9 / 3.7 ms |
| Qdrant HNSW, `hnsw_ef=16` | **0.82** | **0.33** | 0.78 | 2.3 / 3.2 ms |
| Qdrant, exact scan | 1.00 | 0.40 | 0.78 | 8.0 / 9.6 ms |

Qdrant 1.20 on the same machine over HTTP; latency is the dense search alone, the question already embedded; build (upload and
graph) took 7 s.

- **At this scale the exact index is the right choice**: it is three times faster, because Qdrant's HNSW search is a few
  milliseconds that a local process call does not pay, and it never misses a neighbour. A vector database pays off with millions
  of vectors, several processes sharing one index, or updates without rebuilding; none applies to 84 reports.
- **The approximation is a setting to measure, not ignore.** With a narrow search (`hnsw_ef=16`) Qdrant missed 18% of the true
  nearest chunks, and the right page dropped from 40% to 33% of questions when searching all reports. With `hnsw_ef=128` it
  matched the exact search.
- **Filtered search is exact anyway.** Within one report (a few hundred chunks) Qdrant scans the filtered points instead of walking
  the graph, so all settings tie.
- **A small collection gets no graph.** With default settings Qdrant built HNSW only for segments above 10 MB: 34,304 of 37,640
  vectors were in a graph and the rest were scanned. On the 20-report development index (8,912 chunks) no graph was built at all
  until `indexing_threshold_kb` was lowered: check `indexed_vectors_count` before you measure an ANN index.

### The same RAG with LlamaIndex

`llamaindex_rag.py` rebuilds the RAG with **LlamaIndex** on the same chunks, the same MiniLM vectors and the same Bedrock client
(adapters for the embedding and the LLM, so the spending cap still applies), to see what a framework changes:

- `llamaindex-default`: what the LlamaIndex documentation suggests for cited answers, a `VectorStoreIndex` with dense retrieval of
  10 chunks and `CitationQueryEngine` with its own prompt;
- `llamaindex-hybrid`: LlamaIndex components set up like this project, dense + BM25 fused by rank (`QueryFusionRetriever`) and this
  project's prompt (abstention sentence, `Calculation:` line computed by the code, `Final answer:` line).

**Development set (40 questions, 34 with a figure, the right report given)**

| | right page among the 10 chunks | right figure (harness) | right figure, whole answer scored | false abstention | cost |
|---|---|---|---|---|---|
| this project's RAG | 0.78 | 15/34 | 18/34 | 0.15 | $0.09 |
| LlamaIndex, documented setup | 0.62 | 17/34 | 17/34 | 0.03 | $0.09 |
| LlamaIndex, hybrid + this prompt | 0.65 | 15/34 | 18/34 | 0.13 | $0.10 |

The harness scores the `Final answer:` line when there is one; LlamaIndex's own prompt has none, so its whole answer is scored,
which is more lenient. Scored the same way (whole answer), the three tie within the noise of 3 questions. One LlamaIndex
question failed on an NLTK data download (counted as not answered; fixed before the test run).

**Test set (118 questions, run once; the RAG and agent rows are the test runs of 16 December)**

| | right figure, final line scored | right figure, whole answer scored | false abstention | abstains on unanswerable | cost |
|---|---|---|---|---|---|
| this project's RAG | 26/83 | 38/83 | 0.25 | 8/8 | $0.25 |
| LlamaIndex, documented setup | (no final line) | 39/83 | 0.05 | 1/8 | $0.26 |
| agent | 40/83 | 40/83 | 0.19 | 4/8 | $2.01 |

**Scoring audit.** Comparing with LlamaIndex, which writes no `Final answer:` line, showed that scoring only that line
under-scores the RAG. 12 of its test answers are right on the whole text and wrong on the final line; of the 8 checked by hand,
6 are right answers: a final line that says only "Yes" or "Operating activities" while the figure is in the answer, and
"USD 2018 million", which the number parser skips as a year. Scored on the whole answer, the RAG, LlamaIndex and the agent are
within 2 questions of each other (38, 39 and 40 of 83). That rule is lenient in its turn (any figure in a long answer can match),
so the truth lies between the two columns, but **the agent's lead over the RAG (0.48 against 0.31, above) is mostly scoring**.
What clearly differs is abstention: the RAG abstains on all 8 unanswerable questions and on a quarter of the answerable ones,
LlamaIndex's documented setup answers almost everything, including 7 of the 8 unanswerable questions.

- **The hand-written retrieval ranks better, but the RAG then gives the model less**: on the development questions the right page
  is among its 10 chunks for 78% of the questions against 62-65% (glossary search with the line-item names, 20 candidates per
  retriever before fusion instead of 10). The RAG then cuts its sources to 10,000 characters, LlamaIndex passes all 10 chunks:
  among the sources the model actually read on the test set, the right page is there for 63% (RAG) and 67% (LlamaIndex).
- **The documented setup almost never abstains** (1 question in 40), because its prompt has no abstention rule.
- LlamaIndex took about 150 lines of adapters and wiring, and hides decisions that matter here: what goes into the prompt, how
  many candidates are fused, what counts as "no answer". Writing the pipeline by hand made each of them visible and measurable.

## API and Docker

```bash
uvicorn finrag.api:app_factory --factory --port 8080       # FINRAG_CONFIG=configs/default.yaml
curl -s localhost:8080/ask -H 'content-type: application/json' \
  -d '{"question": "What was the FY2018 capital expenditure?", "doc_ids": ["3M_2018_10K"]}'
```

The image (about 190 MB, no GPU) is built and tested by CI on every push (`.github/workflows/docker.yml`): it builds an index inside
the container, starts the API, waits for `/health` and checks that `/ask` returns sources. With `llm_backend: openai_compat` the
image calls an external LLM server (vLLM, Ollama, llama.cpp...); `configs/docker.yaml` expects it on the host at port 8000, so set
`llm_base_url` and `llm_model` to match your server (for Ollama: `http://host.docker.internal:11434/v1` and `qwen3:8b`).

```bash
docker build -t finrag .
docker run -p 8080:8080 -v "$PWD/data:/app/data" -e FINRAG_CONFIG=configs/docker.yaml finrag
```

If the index was built with a sentence-transformers model, build the image with `--build-arg EXTRAS=api,ml` (large) or rebuild the index with `embedder: hashing`.

## Platform: Kubernetes, Terraform and MLflow

Three additions that run at zero cost: nothing here creates cloud resources.

### Kubernetes (`deploy/k8s/`, tested on kind in CI)

- **base/**: the API image from `Dockerfile.lambda` (ONNX embedder, boto3) as a Deployment of 2 replicas behind a Service. An init
  container copies the index from S3 (`FINRAG_INDEX_S3`, the same start-up step as the Lambda function) into a shared volume.
  Startup, readiness and liveness probes on `/health`; rolling updates with `maxUnavailable: 0` and a short `preStop` pause, so
  a pod leaves the Service before it stops. Pods run as a non-root user, read-only root filesystem, all capabilities dropped,
  seccomp on, no service-account token; the namespace enforces the **restricted** Pod Security Standard. A **NetworkPolicy** lets
  in only port 8080 from the same namespace and lets out only DNS and HTTPS.
- **kind/**: the same manifests with a fake LLM and a one-page demo report that the init container indexes, so the test needs no
  AWS account and no download.

`.github/workflows/k8s.yml` validates the rendered manifests against the Kubernetes schemas (kubeconform), builds the image,
creates a kind cluster, deploys, and checks:

| check | result in CI |
|---|---|
| rollout of 2 replicas, `/health` and `/ask` through the Service | passes |
| `kubectl rollout restart` while a Job calls the Service every 0.2 s | 444 calls, 0 failed |
| a pod in another namespace calls the API | refused by the NetworkPolicy |

```bash
kind create cluster --config deploy/k8s/kind/cluster.yaml
docker build -f Dockerfile.lambda -t finrag-api:ci . && kind load docker-image finrag-api:ci
kubectl apply -k deploy/k8s/kind && kubectl -n finrag rollout status deployment/finrag-api
kubectl -n finrag port-forward service/finrag-api 8080:80
```

For a real cluster, an overlay would set the ECR image by digest, `FINRAG_INDEX_S3`, and AWS credentials for the pods (EKS Pod
Identity or IRSA with the permissions of the Lambda role). That was not deployed: the API runs on Lambda.

### Terraform (`deploy/terraform/`, validated and planned in CI, not applied)

The resources of `deploy/bootstrap.yaml` written in Terraform: GitHub OIDC provider (optional), deploy role trusted only by the
`main` branch, ECR repository with the Lambda pull policy and a keep-3 lifecycle rule, encrypted private S3 bucket, log group
and function role, with the same IAM permissions. The account id is a variable, so `plan` needs no AWS call.

`.github/workflows/terraform.yml` runs `terraform fmt -check`, `validate`, and `plan` with placeholder credentials
(12 resources to add; the plan is kept as a build artifact). The live stack is still the CloudFormation one.

**Checkov** scans the Terraform code and the Kubernetes base in the same workflow: Terraform 81 checks passed, Kubernetes 88.
The checks skipped are written next to the resource with the reason: KMS keys (1 USD a month each), S3 versioning,
replication and access logs (the index is rebuilt at each deploy), one-year log retention (7 days on purpose), no CPU limit
(throttling) and the image tag, which each overlay sets.

### MLflow (`python -m finrag track`)

The evaluation reports on the `eval-results` branch (or any folder of `dev-eval` reports) are logged into MLflow, one run per
report and mode: parameters (model, mode, split, MCP or local tools, retrieval settings, run config), every summary metric
(number match, page hit, false abstention, cost...) and the per-question rows as an artifact. Runs already logged are skipped.

```bash
pip install -e ".[tracking]"
python -m finrag track                       # 18 reports -> 25 runs in sqlite:///mlflow.db, then the test leaderboard
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Test split, harness score (`Final answer:` line), as printed by the command:

| request | mode | number_match | page hit | false abstention | cost (USD) |
|---|---|---|---|---|---|
| test-final | agent | 0.482 | | 0.191 | 2.01 |
| agents2-test-2 | llamaindex-default | 0.470 | 0.673 | 0.045 | 0.26 |
| test-final-rag | rag | 0.313 | 0.627 | 0.255 | 0.25 |

With all runs in one place the run-to-run noise is easy to see: the same agent configuration run twice on 20 dev questions
(`iter6-greedy-twice`) scored 0.294 and 0.118.

## Design decisions

- **Tables are read row by row.** Plain PDF extraction returns one table cell per line, so a figure loses its row label and its year. `pdf_layout: rows` rebuilds the visual rows from word positions (`Trade receivables, net 1,615.9 1,864.3`), chunks keep their line breaks, and every chunk after the first repeats the page header (statement title and column years).
- **The code does the arithmetic.** A 7B model reads the right figures and then miscomputes (Amazon revenue growth 66% instead of 31%). The model writes `Calculation: <expression>`; the safe calculator evaluates it and that value is scored (program-aided reasoning). `model_arithmetic_right` records whether the model's own number would have been right.
- **Confidently wrong is worse than "I don't know".** `wrong_answer_rate` = answers given (not abstentions) with a wrong figure; fewer abstentions are only progress if this does not rise.
- **Score the conclusion, not the reasoning.** The model ends with `Final answer: ...`; abstention and `number_match` are judged on that line, so a figure met halfway through a calculation, or a "not provided" inside the reasoning, does not count.
- **Page-aware chunks.** Chunks never cross a page, so retrieval can be scored against the evidence page and every answer points to a page a human can open.
- **Hybrid retrieval.** Line items, tickers and figures ("capital expenditure", "PP&E", "1,577") are matched lexically; embeddings alone often miss them. Fusion is rank based, so scores of different scales need no calibration.
- **Shared vs per-document search.** Searching one report is easier; a company-wide assistant must first find the right report. Both are measured.
- **Vocabulary mismatch is the first failure found.** Questions say "capital expenditure", cash-flow statements print "purchases of property, plant and equipment" or "capital spending". A small glossary and an optional LLM rewrite add those phrasings; rankings are fused.
- **Find the report before the page.** In shared search, chunks from the wrong company or year crowd out the right ones. `auto filter` reads the company (with aliases such as AMEX, JPM) and fiscal years from the question and falls back to all reports when unsure.
- **Retrieval is evaluated on its own.** `--mode retrieval` needs no generation, so all variants run on all questions in minutes.
- **Citations are checked, not trusted.** The model cites `[n]`; the code maps each `n` back to a report and page and flags numbers that do not exist. The agent's cited ids are compared with the ids it actually saw in tool results.
- **Abstention is a measured behaviour.** A system that never says "I don't know" looks good on answerable questions and is dangerous in finance, so the harness scores it separately.
- **Safe calculator.** Ratios and growth rates go through an AST whitelist, never `eval`; the model is told not to do arithmetic in its head.
- **A deterministic hashing embedder and a fake LLM** make the whole code path testable in CI without downloads.

## Limitations

- A free T4 has ~15 GB: the sources given to the model are capped (`max_context_chars`, ~3-4k tokens); with k=10 the lowest-ranked chunks may be cut.
- Row rebuilding assumes one table per row band: multi-column pages or rotated tables can still be mixed up.
- Exact cosine search over 37,640 chunks: measured against Qdrant, a vector database does not pay off at this scale (see above).
- The number parser skips bare years (1990-2035), so "USD 2018 million" is not read as a figure; and scoring only the
  `Final answer:` line misses right answers stated briefly there. Compare systems with the same scoring rule.
- `number_match` checks only the first figure of the gold answer; `f1` under-scores paraphrases. Read the answers.
- A 7B model in 4 bit follows the agent's JSON protocol imperfectly: failures are logged as `invalid` steps.
- Bedrock results vary from run to run even at temperature 0: differences of a few questions on 40 are noise.
- Kubernetes runs only on a local kind cluster in CI, and the Terraform code is planned, not applied: the API in production is
  the Lambda function created from the CloudFormation stack.
- Gemini results come from one run each on the free tier, made from a development session rather than the CI workflow.
- The Bedrock agent answers half of the unanswerable questions: for unsupervised use, prefer the RAG or add an abstention check.

## Data and licences

Questions, answers and evidence pages: the open FinanceBench sample ([patronus-ai/financebench](https://github.com/patronus-ai/financebench),
paper [arXiv:2311.11944](https://arxiv.org/abs/2311.11944)); cite it if you use it, and check its licence on the
dataset card before any non-personal use. The reports are public company filings. This repository contains **no questions, report text or PDFs**: they are
downloaded at run time into `data/` (git-ignored). Code: MIT (see `LICENSE`). Models: check each model's licence.
