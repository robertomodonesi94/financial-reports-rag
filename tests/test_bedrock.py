import json

import pytest

from finrag.bedrock import BedrockClient, BedrockLLM, BudgetExceeded, CostMeter, to_converse
from finrag.llm import ABSTAIN_TEXT
from finrag.native_agent import TOOL_SPECS, NativeAgent
from finrag.tools import ToolBox


class FakeResponse:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data


class FakeSession:
    """Records the requests; answers with the scripted responses."""

    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def post(self, url, data, headers, timeout):
        self.requests.append({"url": url, "body": json.loads(data), "headers": headers})
        return self.responses.pop(0)


def reply(content, inp=1000, out=100, stop="end_turn"):
    return FakeResponse(200, {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
                              "usage": {"inputTokens": inp, "outputTokens": out}})


def test_cost_meter_adds_saves_and_refuses_over_the_cap(tmp_path):
    path = tmp_path / "cost.json"
    m = CostMeter(cap_usd=0.01, path=str(path))
    cost = m.add("eu.amazon.nova-2-lite-v1:0", 10_000, 1_000)
    assert cost == pytest.approx(10 * 0.000429 + 1 * 0.003597)
    assert CostMeter(cap_usd=0.01, path=str(path)).spent_usd == pytest.approx(cost)   # kept across runs
    with pytest.raises(BudgetExceeded):
        m.check("eu.amazon.nova-2-lite-v1:0", 10_000, 1_000)
    with pytest.raises(BudgetExceeded):
        CostMeter().price("some.unknown-model")


def test_client_sends_bearer_key_and_tool_config_and_records_usage(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-key")
    s = FakeSession([reply([{"text": "hi"}])])
    c = BedrockClient(session=s)
    c.converse([{"role": "user", "content": [{"text": "hello"}]}], [{"text": "sys"}], tools=TOOL_SPECS[:1], max_tokens=50)
    req = s.requests[0]
    assert req["url"] == "https://bedrock-runtime.eu-north-1.amazonaws.com/model/eu.amazon.nova-2-lite-v1:0/converse"
    assert req["headers"]["Authorization"] == "Bearer test-key"
    assert req["body"]["toolConfig"]["tools"][0]["toolSpec"]["name"] == "list_documents"
    assert req["body"]["inferenceConfig"] == {"maxTokens": 50, "temperature": 0.0}
    assert c.meter.calls == 1 and c.meter.input_tokens == 1000
    assert "additionalModelRequestFields" not in req["body"]


def test_client_sends_top_k_for_greedy_decoding():
    s = FakeSession([reply([{"text": "hi"}])])
    BedrockClient(session=s, top_k=1).converse([{"role": "user", "content": [{"text": "hello"}]}])
    assert s.requests[0]["body"]["additionalModelRequestFields"] == {"inferenceConfig": {"topK": 1}}


def test_client_retries_when_throttled(monkeypatch):
    monkeypatch.setattr("finrag.bedrock.time.sleep", lambda s: None)
    s = FakeSession([FakeResponse(429, {"message": "slow down"}), reply([{"text": "ok"}])])
    assert BedrockLLM(BedrockClient(session=s)).chat([{"role": "user", "content": "q"}]) == "ok"
    s = FakeSession([FakeResponse(403, {"message": "denied"})])
    with pytest.raises(RuntimeError, match="403"):
        BedrockClient(session=s).converse([{"role": "user", "content": [{"text": "q"}]}])


def test_chat_messages_become_alternating_converse_turns():
    system, conv = to_converse([{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
                                {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}])
    assert system == [{"text": "S"}]
    assert conv == [{"role": "user", "content": [{"text": "a"}, {"text": "b"}]}, {"role": "assistant", "content": [{"text": "c"}]}]


class ScriptedConverse:
    """Stands in for BedrockClient: returns the scripted assistant contents, records what it was sent."""

    def __init__(self, contents):
        self.contents, self.sent = list(contents), []

    def converse(self, messages, system=None, tools=None, max_tokens=400, temperature=0.0):
        self.sent.append(json.loads(json.dumps(messages)))
        return {"output": {"message": {"role": "assistant", "content": self.contents.pop(0)}}}


def use(i, name, **args):
    return {"toolUse": {"toolUseId": f"t{i}", "name": name, "input": args}}


def test_native_agent_searches_calculates_and_answers(retriever, docs):
    client = ScriptedConverse([
        [{"text": "Let me search."}, use(1, "search_corpus", query="capital expenditure")],
        [use(2, "calculate", expression="(1577 - 1373) / 1373 * 100")],
        [use(3, "final_answer", answer="Capex grew by about 14.9% in FY2022.", sources=["ACME_2022_10K"])],
    ])
    r = NativeAgent(client, ToolBox(retriever, docs)).run("How much did ACME's capex grow in 2022?", doc_ids=["ACME_2022_10K"])
    assert r.finished and "14.9%" in r.answer and r.cited_ids == ["ACME_2022_10K"] and r.unsupported_ids == []
    assert [s["tool"] for s in r.steps if s["type"] == "tool"] == ["search_corpus", "calculate"]
    result = client.sent[1][-1]["content"][0]["toolResult"]         # the search result went back as a toolResult
    assert result["toolUseId"] == "t1" and "results" in result["content"][0]["json"]


def test_native_agent_can_start_from_a_search_of_the_question(retriever, docs):
    client = ScriptedConverse([[use(1, "final_answer", answer="Capex was $1,577 million in 2022.", sources=["ACME_2022_10K"])]])
    r = NativeAgent(client, ToolBox(retriever, docs), seed_k=3).run("ACME capital expenditure 2022?", doc_ids=["ACME_2022_10K"])
    first = client.sent[0]
    assert [m["role"] for m in first] == ["user", "assistant", "user"]
    assert first[1]["content"][0]["toolUse"]["input"] == {"query": "ACME capital expenditure 2022?", "k": 3}
    assert first[2]["content"][0]["toolResult"]["toolUseId"] == "seed"
    assert r.finished and "1,577" in r.answer and r.steps[0].get("seed") is True   # the seeded figures count as seen
    assert len(first[2]["content"]) == 1                                             # no note unless asked for
    client = ScriptedConverse([[use(1, "final_answer", answer="Capex was $1,577 million in 2022.")]])
    NativeAgent(client, ToolBox(retriever, docs), seed_k=3, seed_note=True).run("ACME capital expenditure 2022?", doc_ids=["ACME_2022_10K"])
    assert "run on the question for you" in client.sent[0][2]["content"][1]["text"]


def test_native_agent_sends_back_ungrounded_answers_and_repeats(retriever, docs):
    client = ScriptedConverse([
        [use(1, "search_corpus", query="capital expenditure")],
        [use(2, "search_corpus", query="capital expenditure")],                    # repeat
        [use(3, "final_answer", answer="Capex was $4,321 million.")],              # figure seen nowhere
        [use(4, "final_answer", answer="Capex was $1,577 million in 2022.")],
    ])
    r = NativeAgent(client, ToolBox(retriever, docs)).run("ACME capex 2022?", doc_ids=["ACME_2022_10K"])
    assert r.finished and "1,577" in r.answer
    assert [s["type"] for s in r.steps] == ["tool", "repeat", "ungrounded", "final"]
    rejected = client.sent[3][-1]["content"][0]["toolResult"]
    assert rejected["status"] == "error" and "4321" in rejected["content"][0]["json"]["error"]


def test_native_agent_refuses_invented_calculator_inputs_and_gives_up_after_the_steps(retriever, docs):
    client = ScriptedConverse([[use(i, "calculate", expression=f"{4321 + i} / 1234")] for i in range(3)])
    r = NativeAgent(client, ToolBox(retriever, docs), max_steps=3).run("ratio?", doc_ids=["ACME_2022_10K"])
    assert not r.finished and r.answer == ABSTAIN_TEXT
    first = client.sent[1][-1]["content"]
    assert "not in any search result" in first[0]["toolResult"]["content"][0]["json"]["error"]
    assert "LAST turn" in client.sent[2][-1]["content"][-1]["text"]


def test_boto3_transport_retries_throttling_only(monkeypatch):
    monkeypatch.setattr("finrag.bedrock.time.sleep", lambda s: None)

    class Err(Exception):
        def __init__(self, code):
            self.response = {"Error": {"Code": code}}

    class Fake:
        def __init__(self, errors):
            self.errors, self.calls = list(errors), 0

        def converse(self, **kw):
            self.calls += 1
            if self.errors:
                raise Err(self.errors.pop(0))
            return {"output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                    "usage": {"inputTokens": 5, "outputTokens": 1}}

    c = BedrockClient(retries=3)
    c._boto = Fake(["ThrottlingException", "ThrottlingException"])
    assert c.converse([{"role": "user", "content": [{"text": "hi"}]}])["usage"]["outputTokens"] == 1
    assert c._boto.calls == 3
    c._boto = Fake(["ValidationException"])
    with pytest.raises(Err):
        c.converse([{"role": "user", "content": [{"text": "hi"}]}])
    assert c._boto.calls == 1
