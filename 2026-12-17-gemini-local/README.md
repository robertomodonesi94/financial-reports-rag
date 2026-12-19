Gemini 3.5 Flash Lite (free tier, OpenAI-compatible endpoint), run locally in a Claude Code session, not by eval-aws.yml.
- dev40-gemini.json: RAG and native agent on the 40 dev questions.
- test-rag-gemini.log: RAG on the test split (118 questions); the summary only, the full report was lost when the run was
  stopped (the agent part of that run was blocked by the free tier's daily limit of 500 requests).
- test-agent-gemini.json: native agent on the test split (118 questions), run once over two days with --resume
  (100 questions on 2026-12-18, 18 on 2026-12-19, same code and config). Right figure 57/83, false abstention 0.091,
  abstains on 7/8 unanswerable.
