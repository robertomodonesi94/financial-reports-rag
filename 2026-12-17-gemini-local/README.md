Gemini 3.5 Flash Lite (free tier, OpenAI-compatible endpoint), run locally in a Claude Code session, not by eval-aws.yml.
- dev40-gemini.json: RAG and native agent on the 40 dev questions.
- test-rag-gemini.log: RAG on the test split (118 questions); the summary only, the full report was lost when the run was
  stopped (the agent part of that run was blocked by the free tier's daily limit of 500 requests).
- The agent on the test split runs over two days with --resume (daily quota).
