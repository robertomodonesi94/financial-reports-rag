import json

import pytest

from finrag.bedrock import BudgetExceeded, CostMeter
from finrag.native_agent import TOOL_SPECS, NativeAgent, tool_result
from finrag.openai_api import (ChatCompletionsClient, ChatCompletionsLLM, from_openai_response, to_openai_messages,
                               to_openai_tools)

MODEL = "test-model"


class FakeResponse:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeSession:
    """Returns the scripted responses in order and keeps the request bodies."""

    def __init__(self, responses):
        self.responses, self.bodies = list(responses), []

    def post(self, url, data, headers, timeout):
        self.bodies.append(json.loads(data))
        assert headers["Authorization"].startswith("Bearer ")
        return self.responses.pop(0)


def completion(content=None, tool_calls=None, finish="stop", usage=(100, 20)):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(tool_calls)]
    return FakeResponse(200, {"choices": [{"message": msg, "finish_reason": finish}],
                              "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})


def client(responses, cap=1.0, price=(0.001, 0.002)):
    meter = CostMeter(cap, prices={MODEL: price})
    return ChatCompletionsClient(MODEL, "https://example.test/v1", meter, session=FakeSession(responses), sleep=lambda s: None)


def test_tools_and_messages_are_translated():
    tools = to_openai_tools(TOOL_SPECS)
    assert tools[1]["function"]["name"] == "search_corpus"
    assert tools[1]["function"]["parameters"]["required"] == ["query"]
    conv = [{"role": "user", "content": [{"text": "Q"}]},
            {"role": "assistant", "content": [{"text": "looking"}, {"toolUse": {"toolUseId": "t1", "name": "calculate",
                                                                               "input": {"expression": "1+1"}}}]},
            {"role": "user", "content": [tool_result("t1", {"value": 2}), tool_result("t2", "bad", error=True),
                                         {"text": "note"}]}]
    out = to_openai_messages(conv, [{"text": "SYS"}])
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "tool", "user"]
    assert out[2]["tool_calls"][0]["function"] == {"name": "calculate", "arguments": '{"expression": "1+1"}'}
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": '{"value": 2}'}
    assert out[4]["content"].startswith("ERROR: ")
    assert out[5] == {"role": "user", "content": "note"}


def test_response_is_translated_back():
    data = from_openai_response(completion("<think>x</think>Total", [("calculate", {"expression": "2*3"})], "tool_calls")._body)
    blocks = data["output"]["message"]["content"]
    assert blocks[0] == {"text": "Total"}
    assert blocks[1]["toolUse"] == {"toolUseId": "c0", "name": "calculate", "input": {"expression": "2*3"}}
    assert data["stopReason"] == "tool_use" and data["usage"] == {"inputTokens": 100, "outputTokens": 20}


def test_rag_chat_meters_cost_and_retries_429():
    c = client([FakeResponse(429, {"error": {"details": [{"retryDelay": "3s"}]}}), completion("Final answer: 5")])
    waits = []
    c._sleep = waits.append
    llm = ChatCompletionsLLM(c)
    assert llm.chat([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]) == "Final answer: 5"
    assert waits == [4.0]                                      # the delay the provider asked for, plus 1 s
    assert c.meter.calls == 1 and c.meter.spent_usd == pytest.approx(0.1 * 0.001 * 1000 / 1000 + 0.02 * 0.002 * 1000 / 1000)
    assert c.http.bodies[1]["messages"][0] == {"role": "system", "content": "S"}


def test_cap_stops_before_sending():
    c = client([completion("never sent")], cap=0.0001)
    with pytest.raises(BudgetExceeded):
        c.converse([{"role": "user", "content": [{"text": "Q" * 3000}]}])
    assert c.http.bodies == []


def test_unknown_price_is_refused():
    with pytest.raises(BudgetExceeded):
        ChatCompletionsClient("no-price-model", meter=CostMeter(1.0))


class FakeToolBox:
    docs = {"ACME_2022_10K": {"company": "ACME"}}
    scope = None
    calls: list = []

    def search(self, query, k=4, doc_ids=None):
        return [{"doc_id": "ACME_2022_10K", "page": 3, "text": "Revenue 4,120 3,800"}]

    def run(self, name, args):
        self.calls.append(name)
        if name == "calculate":
            return {"value": 8.42}
        return self.search(args.get("query", ""))


def test_native_agent_runs_on_the_openai_format():
    responses = [completion(None, [("search_corpus", {"query": "revenue"})], "tool_calls"),
                 completion(None, [("calculate", {"expression": "(4120-3800)/3800*100"})], "tool_calls"),
                 completion(None, [("final_answer", {"answer": "Revenue grew 8.42%.", "sources": ["ACME_2022_10K"]})], "tool_calls")]
    c = client(responses)
    res = NativeAgent(c, FakeToolBox(), max_steps=6).run("ACME revenue growth 2022?", ["ACME_2022_10K"])
    assert "8.42" in res.answer
    third = c.http.bodies[2]["messages"]
    assert [m["role"] for m in third][-4:] == ["assistant", "tool", "assistant", "tool"]
    assert c.meter.calls == 3


def test_gemini_thought_signatures_go_back_with_the_calls():
    resp = completion(None, [("calculate", {"expression": "1+1"})], "tool_calls")
    resp._body["choices"][0]["message"]["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "SIG"}}
    use = from_openai_response(resp._body)["output"]["message"]["content"][0]["toolUse"]
    seeded = {"toolUse": {"toolUseId": "seed", "name": "search_corpus", "input": {"query": "q"}}}
    conv = [{"role": "user", "content": [{"text": "Q"}]}, {"role": "assistant", "content": [seeded]},
            {"role": "user", "content": [tool_result("seed", [])]}, {"role": "assistant", "content": [{"toolUse": use}]}]
    out = to_openai_messages(conv, None, dummy_signature="skip_thought_signature_validator")
    assert out[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    assert out[3]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "SIG"
    assert "extra_content" not in to_openai_messages(conv[:2])[1]["tool_calls"][0]     # other providers: nothing added


def test_long_quota_pause_is_capped():
    c = client([FakeResponse(429, {"error": {"details": [{"retryDelay": "36000s"}]}}), completion("ok")])
    waits = []
    c._sleep = waits.append
    c.converse([{"role": "user", "content": [{"text": "Q"}]}])
    assert waits == [120.0]


def test_daily_quota_stops_at_once():
    from finrag.openai_api import QuotaExhausted
    body = {"error": {"code": 429, "message": "Quota exceeded: requests per day limit exceeded on Free Tier"}}
    c = client([FakeResponse(429, body), completion("never")])
    with pytest.raises(QuotaExhausted):
        c.converse([{"role": "user", "content": [{"text": "Q"}]}])
    assert len(c.http.bodies) == 1


def test_evaluation_resumes_from_checkpoint(tmp_path):
    from finrag.errors import StopEvaluation
    from finrag.eval import run as runmod

    examples = [{"id": f"q{i}", "type": "metrics", "question": f"Q{i}", "answer": "5", "doc_ids": [], "pages": []}
                for i in range(3)]
    asked = []

    def runner(ex, system, scope):
        if ex["id"] == "q1" and not asked.count("stop"):
            asked.append("stop")
            raise StopEvaluation("quota")
        asked.append(ex["id"])
        return runmod._score_common(ex, "Final answer: 5", False)

    class Pipe:
        def agent(self, **kw):
            return None

    orig = runmod.run_agent
    runmod.run_agent = runner
    try:
        ck = tmp_path / "ck.jsonl"
        with pytest.raises(StopEvaluation):
            runmod.evaluate(examples, Pipe(), mode="agent", checkpoint=ck)
        res = runmod.evaluate(examples, Pipe(), mode="agent", checkpoint=ck)
    finally:
        runmod.run_agent = orig
    assert asked == ["q0", "stop", "q1", "q2"]                 # q0 was not asked again
    assert [r["id"] for r in res["rows"]] == ["q0", "q1", "q2"]
