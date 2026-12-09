"""A small tool-using agent: the model emits one JSON object per turn, either a tool call or a final answer."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from .llm import ABSTAIN_TEXT, LLM, GPUMemoryError, Message
from .eval.metrics import numbers
from .rag import is_abstention
from .query import guess_docs
from .tools import ToolBox, ToolError

# FinanceBench document ids look like 3M_2018_10K, AMCOR_2023Q2_10Q, PEPSICO_2023_8K_dated-2023-05-30
_DOC_ID = re.compile(r"\b[A-Z0-9][A-Z0-9&.-]*_\d{4}(?:Q\d)?_[A-Z0-9]+(?:_dated-[\d-]+)?\b")

SYSTEM_PROMPT = """You are a financial analyst assistant answering questions about company reports (10-K, 10-Q, 8-K, earnings). You can use tools.
Reply with exactly ONE JSON object per turn, nothing else:
  {{"tool": "<tool name>", "args": {{...}}}}                   to call a tool
  {{"final": "<answer>", "sources": ["<doc id>", ...]}}        when you are done
Rules:
1. When the relevant report is given, search_corpus already searches inside it: do NOT call list_documents.
2. Search with the line-item names that financial statements print (e.g. "purchases of property, plant and equipment" for capex,
   "cost of sales" for COGS, "net cash provided by operating activities" for operating cash flow).
3. Never repeat a tool call with the same arguments: change the query instead.
4. For every ratio, growth rate, sum or average, call calculate with the figures you found; do not compute in your head.
5. You have at most {max_steps} turns. Give figures with unit and period, cite only doc ids that appeared in tool results.
6. If the documents do not contain the answer, use the final answer "{abstain}".
Tools:
{tools}"""

# Two worked examples (few-shot): small models follow the JSON protocol much better with them.
EXAMPLES = """
The two examples below show ONLY the reply format. Their company (EXAMPLECO), metrics and numbers are invented:
never reuse them. Answer exactly the metric the question asks for, with figures taken from your own observations.

Example 1
Question: What were EXAMPLECO's FY2030 research and development expenses in USD millions? (The relevant report: EXAMPLECO_2030_10K.)
{"tool": "search_corpus", "args": {"query": "consolidated statement of operations research and development 2030"}}
Observation: [{"doc_id": "EXAMPLECO_2030_10K", "page": 41, "snippet": "[Consolidated Statement of Operations | 2030 2029]\nResearch and development 812 790"}]
{"final": "Research and development expenses were USD 812 million in FY2030.", "sources": ["EXAMPLECO_2030_10K"]}

Example 2
Question: What was EXAMPLECO's FY2030 current ratio? (The relevant report: EXAMPLECO_2030_10K.)
{"tool": "search_corpus", "args": {"query": "consolidated balance sheet total current assets total current liabilities 2030"}}
Observation: [{"doc_id": "EXAMPLECO_2030_10K", "page": 52, "snippet": "[Consolidated Balance Sheet | 2030 2029]\nTotal current assets 2,460 2,310\nTotal current liabilities 1,640 1,580"}]
{"tool": "calculate", "args": {"expression": "2460 / 1640"}}
Observation: {"result": 1.5}
{"final": "The FY2030 current ratio was 1.5 (current assets USD 2,460 million / current liabilities USD 1,640 million).", "sources": ["EXAMPLECO_2030_10K"]}
"""

LAST_TURN = 'This is your LAST turn: reply now with {"final": ..., "sources": [...]} using what you found, or the abstention sentence.'


def extract_json(text: str) -> dict | None:
    """Return the first balanced {...} object found in text, or None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


@dataclass
class AgentResult:
    question: str
    answer: str
    finished: bool
    steps: list[dict] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    unsupported_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _collect_ids(obj: object, out: set[str]) -> None:
    if isinstance(obj, dict):
        if isinstance(obj.get("doc_id"), str):
            out.add(obj["doc_id"])
        for v in obj.values():
            _collect_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_ids(v, out)


def fit_messages(messages: list[Message], max_chars: int, keep_last: int = 2500) -> None:
    """Shorten old observations, in place, until the conversation fits max_chars (~3-4k tokens on a T4 with a 7B model in 4 bit).
    The system prompt, the question, the model's own replies and the latest observation are kept; older observations are cut first."""
    def total() -> int:
        return sum(len(m["content"]) for m in messages)
    obs = [i for i, m in enumerate(messages) if m["role"] == "user" and m["content"].startswith("Observation:")]
    for limit in (1200, 500, 200):
        for i in obs[:-1]:
            if total() <= max_chars:
                return
            if len(messages[i]["content"]) > limit:
                messages[i]["content"] = messages[i]["content"][:limit] + " ...[shortened]"
    if obs and total() > max_chars and len(messages[obs[-1]]["content"]) > keep_last:
        c = messages[obs[-1]]["content"]
        tail = "\n" + LAST_TURN if LAST_TURN in c else ""
        messages[obs[-1]]["content"] = c[:keep_last] + " ...[shortened]" + tail


_FIGURE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")
_SCALES = (1, 100, 0.01, 1000, 0.001)
_CONSTANTS = {12.0, 100.0, 365.0, 1000.0}          # months, percent, days, thousands: not figures to look up


def figures(text: str) -> list[tuple[float, int]]:
    """(value, decimals shown) of each figure; document ids and bare years are skipped."""
    out = []
    for m in _FIGURE.finditer(_DOC_ID.sub(" ", text)):
        s = m.group(0).replace(",", "")
        v = float(s)
        if "." not in s and "," not in m.group(0) and 1990 <= v <= 2035:
            continue
        out.append((v, len(s.split(".")[1]) if "." in s else 0))
    return out


def same_figure(value: float, decimals: int, ref: float, rel_tol: float = 0.01) -> bool:
    """value (shown with `decimals` digits) is ref, possibly rescaled (x100, x1000) and rounded: 0.4% matches 0.00447 and 0.447."""
    for s in _SCALES:
        r = abs(ref * s)
        if abs(value - r) <= max(rel_tol * max(r, 1e-9), 0.5 * 10 ** -decimals + 1e-12):
            return True
    return False


def ungrounded_figures(answer: str, observed: list[float], rel_tol: float = 0.01) -> list[str]:
    """Figures of the answer (integers below 10 ignored) that match no observed figure, allowing rescaling and rounding."""
    out = []
    for v, d in figures(answer):
        if v < 10 and d == 0:
            continue
        if not any(same_figure(v, d, o, rel_tol) for o in observed):
            out.append(f"{v:g}")
    return out


def ungrounded_inputs(expression: str, observed: list[float]) -> list[str]:
    """Figures in a calculate expression that are in no observation (small integers and constants such as 100 are allowed)."""
    out = []
    for v, d in figures(expression):
        if (v < 10 and d == 0) or v in _CONSTANTS:
            continue
        if not any(same_figure(v, d, o, 0.001) for o in observed):
            out.append(f"{v:g}")
    return out


def review_final(answer: str, observed: list[float], calc_results: list[float]) -> dict | None:
    """A step to send back instead of accepting the answer, with the note for the model; None if the answer passes."""
    missing = ungrounded_figures(answer, observed)
    if missing:                                    # figures that come from nowhere (e.g. copied from the examples)
        return {"type": "ungrounded", "answer": answer, "figures": missing,
                "note": f"Your final answer contains figures that are not in any tool result: {', '.join(missing)}. "
                        "Use only figures from the observations or from calculate, answer the metric the question "
                        "asks for, or give the abstention sentence."}
    last = calc_results[-1] if calc_results else None
    if last is not None and not is_abstention(answer) and not any(same_figure(v, d, last) for v, d in figures(answer)):
        # e.g. Lockheed: formula right, then 1.5% in the answer instead of 0.447
        return {"type": "ignores_calculation", "answer": answer, "calculation": last,
                "note": f"Your last calculate result was {last:.6g}. Your final answer must report this value "
                        "(as a percentage if the question asks for one), not a different number."}
    return None


class Agent:
    """doc_ids (per question) restricts search_corpus to the given reports; with auto_filter and no doc_ids the reports are guessed
    from the company and years named in the question, as in the RAG pipeline."""

    def __init__(self, llm: LLM, toolbox: ToolBox, max_steps: int = 6, max_new_tokens: int = 400, temperature: float = 0.0,
                 auto_filter: bool = False, max_context_chars: int = 12000, max_repeats: int = 2):
        self.llm, self.toolbox = llm, toolbox
        self.max_steps, self.max_new_tokens, self.temperature = max_steps, max_new_tokens, temperature
        self.auto_filter, self.max_context_chars, self.max_repeats = auto_filter, max_context_chars, max_repeats

    def _chat(self, messages: list[Message]) -> str:
        """Fit the conversation in the budget, call the model, and on a GPU out-of-memory retry once with a much shorter history."""
        fit_messages(messages, self.max_context_chars)
        try:
            return self.llm.chat(messages, max_new_tokens=self.max_new_tokens, temperature=self.temperature)
        except GPUMemoryError:
            fit_messages(messages, self.max_context_chars // 2, keep_last=300)
            return self.llm.chat(messages, max_new_tokens=self.max_new_tokens, temperature=self.temperature)

    def _system(self) -> str:
        tools = "\n".join(f"- {t['name']}({json.dumps(t['args'])}): {t['description']}" for t in self.toolbox.specs())
        return SYSTEM_PROMPT.format(abstain=ABSTAIN_TEXT, tools=tools, max_steps=self.max_steps) + "\n" + EXAMPLES

    def run(self, question: str, doc_ids: list[str] | None = None) -> AgentResult:
        if not doc_ids and self.auto_filter:
            doc_ids = guess_docs(question, self.toolbox.docs)
        self.toolbox.scope = list(doc_ids) if doc_ids else None
        user = question + (f"\n(The relevant report: {', '.join(doc_ids)}.)" if doc_ids else "")
        messages: list[Message] = [{"role": "system", "content": self._system()}, {"role": "user", "content": user}]
        steps: list[dict] = []
        seen: set[str] = set(doc_ids or [])
        called: set[str] = set()
        observed: list[float] = []      # every figure seen in tool results, for the grounding check
        calc_results: list[float] = []
        rejections = 0
        try:
            for turn in range(self.max_steps):
                out = self._chat(messages)
                data = extract_json(out)
                messages.append({"role": "assistant", "content": out})
                repeats = sum(1 for s in steps if s["type"] == "repeat")
                last_next = turn + 1 == self.max_steps - 1 or repeats >= self.max_repeats   # next turn must be the answer
                tail = ("\n" + LAST_TURN) if last_next else ""
                if data is None or not ("final" in data or "tool" in data):
                    steps.append({"type": "invalid", "output": out[:300]})
                    messages.append({"role": "user", "content": 'Invalid reply. Answer with ONE JSON object: a tool call or '
                                                                '{"final": ..., "sources": [...]}.' + tail})
                    continue
                if "final" in data:
                    answer = str(data["final"]).strip()
                    problem = review_final(answer, observed, calc_results)
                    if problem and rejections < 2 and turn + 1 < self.max_steps:
                        rejections += 1
                        note = problem.pop("note")
                        steps.append(problem)
                        messages.append({"role": "user", "content": note + tail})
                        continue
                    cited = {str(s) for s in data.get("sources", []) if isinstance(s, (str, int))} | set(_DOC_ID.findall(answer))
                    steps.append({"type": "final", "answer": answer})
                    return AgentResult(question, answer, True, steps, sorted(cited), sorted(cited - seen))
                name, args = str(data["tool"]), data.get("args") if isinstance(data.get("args"), dict) else {}
                key = name + json.dumps(args, sort_keys=True)
                if key in called:                                  # loops such as list_documents three times in a row
                    steps.append({"type": "repeat", "tool": name, "args": args})
                    if repeats + 1 > self.max_repeats:             # it keeps looping: stop here
                        break
                    tail = "\n" + LAST_TURN if repeats + 1 >= self.max_repeats else tail
                    messages.append({"role": "user", "content": f"Observation: you already called {name} with these arguments; "
                                                                "the result is above. Search with a different query, calculate, "
                                                                "or give the final answer." + tail})
                    continue
                called.add(key)
                bad = ungrounded_inputs(str(args.get("expression", "")), observed) if name == "calculate" else []
                if bad:                                            # e.g. Verizon: figures invented for the formula
                    result: object = {"error": f"these figures are not in any search result: {', '.join(bad)}. "
                                               "Search for them first, or use the figures from the observations."}
                else:
                    try:
                        result = self.toolbox.run(name, args)
                    except (ToolError, ValueError, TypeError) as e:
                        result = {"error": str(e)}
                if name == "calculate" and isinstance(result, dict) and "result" in result:
                    calc_results.append(float(result["result"]))
                _collect_ids(result, seen)
                observed.extend(abs(x) for x in numbers(json.dumps(result)))
                steps.append({"type": "tool", "tool": name, "args": args, "result_preview": json.dumps(result)[:300]})
                messages.append({"role": "user", "content": "Observation: " + json.dumps(result)[:2500] + tail})
        finally:
            self.toolbox.scope = None
        return AgentResult(question, ABSTAIN_TEXT, False, steps)
