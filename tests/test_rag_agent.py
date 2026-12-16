import json

import pytest

from finrag.agent import Agent, extract_json
from finrag.llm import ABSTAIN_TEXT, FakeLLM
from finrag.rag import RAGPipeline, extract_citations, is_abstention
from finrag.tools import ToolBox, ToolError, safe_eval


def test_extract_citations_and_abstention():
    assert extract_citations("Capex was $1,577 million [1][3] and also [1] [12]") == [1, 3, 12]
    assert is_abstention(ABSTAIN_TEXT) and is_abstention("I cannot answer that.")
    assert not is_abstention("Revenue was $43,452 million [1].")


def test_rag_answer_with_valid_and_invalid_citations(retriever):
    llm = FakeLLM(responses=["Capex was $1,577 million in FY2022 [1], up from $1,373 million [2][9]."])
    ans = RAGPipeline(retriever, llm, top_k=3).ask("What was ACME's capital expenditure in 2022?")
    assert ans.citations == [1, 2] and ans.invalid_citations == [9]
    assert not ans.abstained and len(ans.sources) == 3
    assert ans.cited_doc_ids() and all("page" in s for s in ans.sources)
    prompt = llm.calls[0][1]["content"]
    assert "Sources:" in prompt and "page 2 (ACME_2022_10K)" in prompt and "Question: What was ACME" in prompt


def test_rag_restricted_to_one_report(retriever):
    ans = RAGPipeline(retriever, FakeLLM(responses=["x [1]"]), top_k=3).ask("operating income", doc_ids=["BETA_2023_10K"])
    assert {s["doc_id"] for s in ans.sources} == {"BETA_2023_10K"}


def test_rag_abstains(retriever):
    ans = RAGPipeline(retriever, FakeLLM(responses=[ABSTAIN_TEXT])).ask("Who won the 2018 World Cup?")
    assert ans.abstained and ans.citations == []


def test_extract_json_handles_noise_and_nesting():
    assert extract_json('Sure! {"tool": "calculate", "args": {"expression": "1+1"}} thanks') == {"tool": "calculate", "args": {"expression": "1+1"}}
    assert extract_json('{"final": "a {brace} inside"}') == {"final": "a {brace} inside"}
    assert extract_json("no json here") is None
    assert extract_json('{"broken": ') is None


def test_safe_eval_allows_arithmetic_only():
    assert safe_eval("2 * (3 + 4) / 7") == 2
    assert safe_eval("(1577 - 1373) / 1373 * 100") == pytest.approx(14.858, rel=1e-3)
    for bad in ("__import__('os').system('ls')", "abs(-1)", "x + 1", "2 ** 99", "1 / 0", "1 +", "True + 1"):
        with pytest.raises(ToolError):
            safe_eval(bad)


def make_agent(retriever, docs, responses, max_steps=5):
    return Agent(FakeLLM(responses=responses), ToolBox(retriever, docs), max_steps=max_steps)


def test_agent_searches_calculates_then_answers(retriever, docs):
    agent = make_agent(retriever, docs, [
        json.dumps({"tool": "search_corpus", "args": {"query": "capital expenditure", "doc_id": "ACME_2022_10K"}}),
        json.dumps({"tool": "calculate", "args": {"expression": "(1577 - 1373) / 1373 * 100"}}),
        json.dumps({"final": "Capex grew by about 14.9% in FY2022 (ACME_2022_10K).", "sources": ["ACME_2022_10K"]}),
    ])
    res = agent.run("By how much did ACME's capex grow in 2022?")
    assert res.finished and "14.9" in res.answer
    assert res.cited_ids == ["ACME_2022_10K"] and res.unsupported_ids == []
    assert [s["type"] for s in res.steps] == ["tool", "tool", "final"]
    assert "14.85" in res.steps[1]["result_preview"]


def test_agent_flags_citations_it_never_saw(retriever, docs):
    agent = make_agent(retriever, docs, [json.dumps({"final": "It is in another report (see BETA_2023_10K).", "sources": ["NOPE_2020_10K"]})])
    res = agent.run("anything")
    assert res.finished and set(res.unsupported_ids) == {"NOPE_2020_10K", "BETA_2023_10K"}


def test_agent_recovers_from_invalid_output_and_tool_errors(retriever, docs):
    agent = make_agent(retriever, docs, [
        "I think the answer is blue",
        json.dumps({"tool": "get_document_info", "args": {"doc_id": "NOPE_2020_10K"}}),
        json.dumps({"tool": "search_corpus", "args": {"query": "Beta operating income revenue", "doc_id": "BETA_2023_10K"}}),
        json.dumps({"tool": "calculate", "args": {"expression": "1795 / 43452 * 100"}}),
        json.dumps({"final": "Operating margin is about 4.1%", "sources": []}),
    ])
    res = agent.run("Beta operating margin?")
    assert res.finished
    assert [s["type"] for s in res.steps] == ["invalid", "tool", "tool", "tool", "final"]
    assert "unknown doc_id" in res.steps[1]["result_preview"]
    assert "4.13" in res.steps[3]["result_preview"]


def test_agent_gives_up_after_max_steps(retriever, docs):
    agent = make_agent(retriever, docs, ['{"tool": "list_documents", "args": {}}'] * 3, max_steps=3)
    res = agent.run("loop forever")
    assert not res.finished and res.answer == ABSTAIN_TEXT


def test_toolbox_validation(retriever, docs):
    tb = ToolBox(retriever, docs)
    with pytest.raises(ToolError):
        tb.run("search_corpus", {"query": "  "})
    with pytest.raises(ToolError):
        tb.run("search_corpus", {"query": "capex", "doc_id": "NOPE_2020_10K"})
    with pytest.raises(ToolError):
        tb.run("nope", {})
    assert len(tb.run("search_corpus", {"query": "revenue", "k": 100})) <= 8
    hits = tb.run("search_corpus", {"query": "revenue", "doc_id": "BETA_2023_10K"})
    assert {h["doc_id"] for h in hits} == {"BETA_2023_10K"} and all(h["page"] >= 1 for h in hits)
    assert tb.run("get_document_info", {"doc_id": "GAMMA_2023Q2_10Q"})["period"] == 2023
    assert len(tb.run("list_documents", {})) == 3
    assert [d["doc_id"] for d in tb.run("list_documents", {"company": "beta"})] == ["BETA_2023_10K"]


def test_abstention_is_judged_on_the_conclusion():
    from finrag.rag import final_answer
    reasoning = ("Operating income: $11,512 million [1]\nInterest expense after-tax: Not provided in the sources, but the cash flow "
                 "statement gives D&A of $2,763 million [2].\n\nEBITDA less capex = 11,512 + 2,763 - 5,207 = 9,068.\n"
                 "Final answer: USD 9,068 million")
    assert not is_abstention(reasoning) and final_answer(reasoning) == "USD 9,068 million"
    assert is_abstention("To compute it we need COGS.\n\nThe sources lack COGS.\n\nI don't know based on the provided documents.")
    assert is_abstention("Based on the provided documents, I don't know the answer. The table shows only 2019.")
    assert is_abstention("Reasoning...\nFinal answer: I don't know based on the provided documents.")
    assert not is_abstention("Revenue was $5 million in the year; the previous figure is not provided.\n\nRevenue grew 10% [1].")
    assert final_answer("no final line here") == ""


def test_rag_answer_exposes_the_final_line(retriever):
    llm = FakeLLM(responses=["Capex is shown in the cash flow statement [1].\nFinal answer: USD 1,577 million"])
    ans = RAGPipeline(retriever, llm, top_k=3).ask("What was ACME's capital expenditure in 2022?")
    assert ans.final == "USD 1,577 million" and not ans.abstained
    assert "Final answer" in llm.calls[0][0]["content"]   # the prompt asks for it


def test_calculation_line_is_computed_by_the_code():
    from finrag.rag import calculation
    assert calculation("Revenue grew.\nCalculation: (177,866 - 135,987) / 135,987 * 100\nFinal answer: 66.1%")[1] == pytest.approx(30.796, rel=1e-3)
    assert calculation("Calculation: ($8,400 - $8,000) = 400")[1] == 400
    assert calculation("Calculation: 15,357 / 38,655 * 100 %")[1] == pytest.approx(39.73, rel=1e-3)
    assert calculation("Calculation: ((65,984 / 65,398) ** (1/2) - 1) * 100")[1] == pytest.approx(0.447, rel=1e-2)
    assert calculation("no calculation here") == ("", None)
    assert calculation("Calculation: revenue / assets")[1] is None          # not arithmetic: ignored
    assert calculation("Calculation: __import__('os')")[1] is None


def test_rag_scores_the_computed_value_not_the_models_arithmetic(pipeline):
    from finrag.eval.run import evaluate
    gold = [{"id": "q1", "question": "What was ACME's capex growth in FY2022, in percent?", "answer": "14.9%",
             "doc_ids": ["ACME_2022_10K"], "pages": [["ACME_2022_10K", 1]], "type": "numeric"}]
    pipeline.llm = FakeLLM(fn=lambda m: "Capex [1].\nCalculation: (1,577 - 1,373) / 1,373 * 100\nFinal answer: 21.3%")
    res = evaluate(gold, pipeline, "rag")
    row = res["rows"][0]
    assert row["number_match"] is True and row["model_arithmetic_right"] is False   # the model's own 21.3% was wrong
    assert res["summary"]["wrong_answer_rate"] == 0.0
    pipeline.llm = FakeLLM(fn=lambda m: "Capex [1].\nFinal answer: 21.3%")
    assert evaluate(gold, pipeline, "rag")["summary"]["wrong_answer_rate"] == 1.0  # answered, and wrong


def test_computed_values_are_written_without_scientific_notation():
    from finrag.eval.metrics import number_match
    from finrag.eval.run import plain_number
    assert plain_number(8.4e9) == "8400000000" and plain_number(30.79634) == "30.79634" and plain_number(-0.5) == "-0.5"
    assert number_match(plain_number(4_200_000_000 + 4_200_000_000), "Total = $8,400,000,000.")   # real case: PepsiCo credit lines


def _roles_alternate(messages):
    roles = [m["role"] for m in messages if m["role"] != "system"]
    return all(a != b for a, b in zip(roles, roles[1:])) and roles[0] == "user"


def test_agent_blocks_repeated_calls_and_forces_the_last_turn(retriever, docs):
    calls = []

    def llm_fn(messages):
        calls.append([dict(m) for m in messages])
        if len(calls) <= 3:
            return '{"tool": "list_documents", "args": {"company": "ACME"}}'     # the loop seen on Colab
        return '{"final": "The capex is not in the list of documents.", "sources": ["ACME_2022_10K"]}'

    agent = Agent(FakeLLM(fn=llm_fn), ToolBox(retriever, docs), max_steps=5)
    res = agent.run("What was ACME's FY2022 capex?")
    kinds = [s["type"] for s in res.steps]
    assert kinds == ["tool", "repeat", "repeat", "final"] and res.finished
    assert "already called list_documents" in calls[2][-1]["content"]
    assert all(_roles_alternate(c) for c in calls)


def test_agent_tells_the_model_when_the_next_turn_is_the_last(retriever, docs):
    seen = []

    def llm_fn(messages):
        seen.append(messages[-1]["content"])
        return '{"tool": "calculate", "args": {"expression": "%d + 1"}}' % len(seen)

    res = Agent(FakeLLM(fn=llm_fn), ToolBox(retriever, docs), max_steps=3).run("anything")
    assert not res.finished and len(res.steps) == 3
    assert "LAST turn" in seen[2] and "LAST turn" not in seen[1]


def test_agent_searches_inside_the_given_report(retriever, docs):
    tb = ToolBox(retriever, docs, glossary=True)
    llm = FakeLLM(responses=['{"tool": "search_corpus", "args": {"query": "capital expenditure"}}',
                             '{"final": "See the ACME report.", "sources": ["ACME_2022_10K"]}'])
    agent = Agent(llm, tb, max_steps=4)
    res = agent.run("What was the FY2022 capex?", doc_ids=["BETA_2023_10K"])
    preview = res.steps[0]["result_preview"]
    assert "BETA_2023_10K" in preview and "ACME_2022_10K" not in preview      # restricted to the given report
    assert "(The relevant report: BETA_2023_10K.)" in llm.calls[0][1]["content"]
    assert tb.scope is None                                                   # reset after the run
    assert res.unsupported_ids == ["ACME_2022_10K"]                            # cited a report it never saw


def test_agent_auto_filter_and_prompt_examples(retriever, docs):
    tb = ToolBox(retriever, docs)
    llm = FakeLLM(responses=['{"tool": "search_corpus", "args": {"query": "revenue"}}', '{"final": "x", "sources": []}'])
    res = Agent(llm, tb, max_steps=3, auto_filter=True).run("What was Beta's revenue in fiscal 2023?")
    assert "BETA_2023_10K" in res.steps[0]["result_preview"] and "ACME" not in res.steps[0]["result_preview"]
    system = llm.calls[0][0]["content"]
    assert "Example 1" in system and "do NOT call list_documents" in system and "at most 3 turns" in system


def test_fit_messages_shortens_old_observations_first():
    from finrag.agent import fit_messages
    msgs = [{"role": "system", "content": "S" * 3000}, {"role": "user", "content": "question"}]
    for i in range(4):
        msgs += [{"role": "assistant", "content": '{"tool": "search_corpus"}'}, {"role": "user", "content": "Observation: " + str(i) * 2500}]
    fit_messages(msgs, 9000)
    assert sum(len(m["content"]) for m in msgs) <= 9000
    assert msgs[0]["content"] == "S" * 3000 and msgs[1]["content"] == "question"          # system prompt and question kept
    assert msgs[-1]["content"].startswith("Observation: 3") and len(msgs[-1]["content"]) > 2400  # latest observation kept
    assert "[shortened]" in msgs[3]["content"]


def test_agent_retries_with_a_shorter_history_on_gpu_out_of_memory(retriever, docs):
    from finrag.llm import GPUMemoryError
    sizes = []

    def llm_fn(messages):
        size = sum(len(m["content"]) for m in messages)
        sizes.append(size)
        if len(sizes) == 1:
            return '{"tool": "search_corpus", "args": {"query": "capital expenditure"}}'
        if size > 900:
            raise GPUMemoryError("out of GPU memory with a prompt of 9000 tokens")
        return '{"final": "USD 1,577 million.", "sources": ["ACME_2022_10K"]}'

    agent = Agent(FakeLLM(fn=llm_fn), ToolBox(retriever, docs), max_steps=4, max_context_chars=1500)
    agent._system = lambda: "rules"                      # keep the test small
    res = agent.run("What was ACME's FY2022 capex?")
    assert res.finished and res.answer.startswith("USD 1,577")
    assert sizes[-1] <= 900 < sizes[-2]                  # second call failed, the retry was shorter


def test_agent_stops_after_too_many_repeats(retriever, docs):
    agent = Agent(FakeLLM(fn=lambda m: '{"tool": "list_documents", "args": {}}'), ToolBox(retriever, docs), max_steps=8, max_repeats=2)
    res = agent.run("loop")
    assert not res.finished and [s["type"] for s in res.steps] == ["tool", "repeat", "repeat", "repeat"]


def test_agent_rejects_figures_that_are_in_no_tool_result(retriever, docs):
    from finrag.agent import ungrounded_figures
    assert ungrounded_figures("USD 1,577 million, up 14.86%", [1577.0, 14.858]) == []
    assert ungrounded_figures("about 1.58 billion in 2022, 3 segments", [1577.0]) == []      # rescaling, years and small integers
    assert ungrounded_figures("capex rose 14.86% (USD 1,577 vs 1,373)", [2460.0]) == ["14.86", "1577", "1373"]
    llm = FakeLLM(responses=[
        '{"tool": "search_corpus", "args": {"query": "gross margin revenue"}}',
        '{"final": "Capital expenditure increased by about 14.86% (USD 1,577 million vs 1,373 million).", "sources": ["BETA_2023_10K"]}',
        '{"final": "Gross margin was 22.4% in fiscal 2023.", "sources": ["BETA_2023_10K"]}',
    ])
    res = Agent(llm, ToolBox(retriever, docs), max_steps=5).run("What was Beta's gross margin in fiscal 2023?", doc_ids=["BETA_2023_10K"])
    assert [s["type"] for s in res.steps] == ["tool", "ungrounded", "final"] and res.answer.startswith("Gross margin was 22.4%")
    assert any("not in any tool result: 14.86, 1577, 1373" in m["content"] for m in llm.calls[-1])
    assert ungrounded_figures("See BETA_2023_10K, page 12.", []) == ["12"]           # doc ids ignored, other figures checked


def test_same_figure_accepts_rounding_and_rescaling():
    from finrag.agent import figures, same_figure
    assert same_figure(0.4, 1, 0.00447) and same_figure(0.4, 1, 0.447)        # Lockheed: 0.4% for 0.447
    assert same_figure(39.7, 1, 0.39728) and not same_figure(59.73, 2, 0.39728)
    assert not same_figure(1.5, 1, 0.447)
    assert figures("FY2022 ratio 1,577.5 for BETA_2023_10K") == [(1577.5, 1)]


def test_calculate_refuses_figures_never_seen(retriever, docs):
    agent = make_agent(retriever, docs, [
        json.dumps({"tool": "calculate", "args": {"expression": "1577 / 1373"}}),          # invented inputs
        json.dumps({"tool": "search_corpus", "args": {"query": "Beta operating income revenue", "doc_id": "BETA_2023_10K"}}),
        json.dumps({"tool": "calculate", "args": {"expression": "(1795 / 43452) * 100"}}),  # 100 is a constant, allowed
        json.dumps({"final": "Operating margin was 4.1% [BETA_2023_10K p.1]", "sources": []}),
    ])
    res = agent.run("Beta operating margin?")
    assert "not in any search result" in res.steps[0]["result_preview"] and "1577" in res.steps[0]["result_preview"]
    assert "4.13" in res.steps[2]["result_preview"] and res.finished and "4.1%" in res.answer


def test_final_answer_must_report_the_last_calculation(retriever, docs):
    agent = make_agent(retriever, docs, [
        json.dumps({"tool": "search_corpus", "args": {"query": "Beta operating income revenue", "doc_id": "BETA_2023_10K"}}),
        json.dumps({"tool": "calculate", "args": {"expression": "1795 / 43452"}}),
        json.dumps({"final": "Operating margin was 22.4%", "sources": []}),     # a figure seen, but not the computed one
        json.dumps({"final": "Operating margin was 4.1%", "sources": []}),      # 0.0413 shown as a rounded percentage
    ])
    res = agent.run("Beta operating margin?")
    kinds = [s["type"] for s in res.steps]
    assert "ignores_calculation" in kinds and res.finished and "4.1%" in res.answer
    assert any("0.0413" in m["content"] for m in agent.llm.calls[-1] if m["role"] == "user")


def test_read_page_returns_the_whole_page_once(retriever, docs, chunks):
    from finrag.tools import ToolBox, ToolError, dedupe_overlap
    assert dedupe_overlap(["a b c d e", "d e f g", "f g h"]) == "a b c d e f g h"
    box = ToolBox(retriever, docs)
    c = chunks[0]
    page = box.run("read_page", {"doc_id": c.doc_id, "page": c.page + 1})
    parts = [x for x in chunks if x.doc_id == c.doc_id and x.page == c.page]
    assert page["page"] == c.page + 1 and all(w in page["text"] for x in parts for w in x.text.split())
    assert len(page["text"].split()) <= sum(len(x.text.split()) for x in parts)
    for bad in ({"doc_id": c.doc_id, "page": 999}, {"doc_id": "nope", "page": 1}, {"doc_id": c.doc_id, "page": "x"}):
        with pytest.raises(ToolError):
            box.run("read_page", bad)


def test_calculate_refuses_complex_results():
    from finrag.tools import ToolError, safe_eval
    assert abs(safe_eval("(110/100)**(1/2)-1") - 0.0488) < 1e-3
    with pytest.raises(ToolError, match="not a real number"):
        safe_eval("(-110/100)**(1/2)")
