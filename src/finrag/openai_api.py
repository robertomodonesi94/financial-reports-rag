"""Hosted model APIs in the OpenAI Chat Completions format: OpenAI itself, Google Gemini through its OpenAI-compatible
endpoint, or any server with /chat/completions and tool calling.

The client speaks the Bedrock Converse format on its side (`converse()`), so the native tool-calling agent and the RAG
pipeline run unchanged on top of it: messages, tool specs, tool calls and tool results are translated both ways.
Every call goes through the same CostMeter as Bedrock (hard spending cap), and calls are spaced to stay under the
provider's requests-per-minute limit; a 429 waits for the delay the provider asks for, then gives up.
"""
from __future__ import annotations

import json
import os
import re
import time

import requests

from .bedrock import CostMeter, to_converse, text_of
from .errors import StopEvaluation

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OPENAI_BASE_URL = "https://api.openai.com/v1"

_STOP = {"tool_calls": "tool_use", "function_call": "tool_use", "stop": "end_turn", "length": "max_tokens"}


def to_openai_tools(tools: list[dict]) -> list[dict]:
    """Converse toolSpec dicts ({name, description, inputSchema: {json}}) -> OpenAI function tools."""
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t.get("inputSchema", {}).get("json", {"type": "object"})}}
            for t in tools]


def _tool_content(block: dict) -> str:
    parts = []
    for c in block.get("content", []):
        parts.append(json.dumps(c["json"]) if "json" in c else c.get("text", ""))
    text = "\n".join(parts)
    return ("ERROR: " + text) if block.get("status") == "error" else text


# Gemini 3 wants back the thought signature of each function call it made. A call the model did not make (the agent's
# seeded first search) has none: Google documents this placeholder for such calls.
GEMINI_DUMMY_SIGNATURE = "skip_thought_signature_validator"


def to_openai_messages(messages: list[dict], system: list[dict] | None = None, dummy_signature: str = "") -> list[dict]:
    """Converse messages -> Chat Completions messages. A Converse user turn may carry tool results and text together:
    the tool results become `tool` messages right after the assistant's calls, the text a user message after them.
    Provider data returned with a tool call (Gemini's thought signature) is sent back with it."""
    out: list[dict] = []
    if system:
        out.append({"role": "system", "content": "\n\n".join(b["text"] for b in system if "text" in b)})
    for m in messages:
        blocks = m.get("content", [])
        texts = [b["text"] for b in blocks if "text" in b]
        if m["role"] == "assistant":
            msg: dict = {"role": "assistant", "content": "\n".join(texts) or None}
            calls = []
            for b in blocks:
                if "toolUse" not in b:
                    continue
                u = b["toolUse"]
                call = {"id": u["toolUseId"], "type": "function",
                        "function": {"name": u["name"], "arguments": json.dumps(u.get("input", {}))}}
                if u.get("extra_content"):
                    call["extra_content"] = u["extra_content"]
                elif dummy_signature:
                    call["extra_content"] = {"google": {"thought_signature": dummy_signature}}
                calls.append(call)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            for b in blocks:
                if "toolResult" in b:
                    out.append({"role": "tool", "tool_call_id": b["toolResult"]["toolUseId"], "content": _tool_content(b["toolResult"])})
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def from_openai_response(data: dict) -> dict:
    """Chat Completions response -> the Converse response shape the agent reads (output.message, stopReason, usage)."""
    choice = data["choices"][0]
    msg = choice.get("message", {})
    content: list[dict] = []
    text = re.sub(r"(?s)<think>.*?</think>", "", msg.get("content") or "").strip()
    if text:
        content.append({"text": text})
    for i, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed_arguments": fn.get("arguments")}
        use = {"toolUseId": call.get("id") or f"call_{i}", "name": fn.get("name", ""),
               "input": args if isinstance(args, dict) else {"value": args}}
        if call.get("extra_content"):          # e.g. Gemini's thought signature, to send back with the call
            use["extra_content"] = call["extra_content"]
        content.append({"toolUse": use})
    usage = data.get("usage") or {}
    return {"output": {"message": {"role": "assistant", "content": content}},
            "stopReason": _STOP.get(choice.get("finish_reason") or "", choice.get("finish_reason") or ""),
            "usage": {"inputTokens": int(usage.get("prompt_tokens", 0)), "outputTokens": int(usage.get("completion_tokens", 0))}}


class QuotaExhausted(StopEvaluation):
    """The provider's daily request quota is used up: waiting minutes will not help."""


def _daily_quota(r: requests.Response) -> bool:
    return r.status_code == 429 and bool(re.search(r"(?i)per ?day|PerDay", r.text or ""))


MAX_WAIT_S = 120.0   # a provider asking for a longer pause (e.g. a quota window) is retried at this pace instead


def _retry_after(r: requests.Response, attempt: int) -> float:
    """Seconds to wait after a 429/5xx: the Retry-After header, else the retryDelay Google puts in the body, else backoff.
    Capped at MAX_WAIT_S, so a long quota window ends in an error after the retries instead of a silent hang."""
    return min(_asked_wait(r, attempt), MAX_WAIT_S)


def _asked_wait(r: requests.Response, attempt: int) -> float:
    header = r.headers.get("Retry-After")
    if header and header.replace(".", "", 1).isdigit():
        return float(header)
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', r.text or "")
    if m:
        return float(m.group(1)) + 1
    return min(2 ** attempt * 5, 60)


class ChatCompletionsClient:
    """POST {base_url}/chat/completions with optional tools, behind a CostMeter.

    The key is read from the environment variable `api_key_env`; with none set, a placeholder is sent, so a proxy
    that holds the key (as in the cloud sessions where the evaluations run) can put the real one in."""

    def __init__(self, model: str, base_url: str = GEMINI_BASE_URL, meter: CostMeter | None = None,
                 api_key_env: str = "GEMINI_API_KEY", timeout: int = 120, retries: int = 5, min_interval_s: float = 0.0,
                 reasoning_effort: str = "", session: requests.Session | None = None, sleep=time.sleep):
        self.model, self.timeout, self.retries = model, timeout, retries
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.meter = meter or CostMeter()
        self.meter.price(model)                                      # unknown price: refuse at once
        self.key = os.environ.get(api_key_env) or "proxy-injected"
        self.min_interval_s, self.reasoning_effort = min_interval_s, reasoning_effort
        self.dummy_signature = GEMINI_DUMMY_SIGNATURE if "generativelanguage.googleapis.com" in base_url else ""
        self.http = session or requests.Session()
        self._sleep, self._last = sleep, 0.0

    def converse(self, messages: list[dict], system: list[dict] | None = None, tools: list[dict] | None = None,
                 max_tokens: int = 400, temperature: float = 0.0) -> dict:
        body: dict = {"model": self.model, "messages": to_openai_messages(messages, system, self.dummy_signature),
                      "max_tokens": max_tokens, "temperature": temperature}
        if tools:
            body["tools"] = to_openai_tools(tools)
        if self.reasoning_effort:            # Gemini 2.5/3: "none" or "low" keeps thinking from eating max_tokens
            body["reasoning_effort"] = self.reasoning_effort
        payload = json.dumps(body)
        self.meter.check(self.model, len(payload) // 3 + 50, max_tokens)
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        for attempt in range(self.retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = time.monotonic()
            r = self.http.post(self.url, data=payload, headers=headers, timeout=self.timeout)
            if _daily_quota(r):
                raise QuotaExhausted(f"{self.model}: daily request quota used up ({r.text[:200]})")
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                self._sleep(_retry_after(r, attempt))
                continue
            break
        if r.status_code >= 400:
            raise RuntimeError(f"{self.model} {r.status_code}: {r.text[:300]}")
        data = from_openai_response(r.json())
        self.meter.add(self.model, data["usage"]["inputTokens"], data["usage"]["outputTokens"])
        return data


class ChatCompletionsLLM:
    """The LLM interface of llm.py (RAG pipeline, JSON agent) on top of ChatCompletionsClient."""

    def __init__(self, client: ChatCompletionsClient):
        self.client = client

    def chat(self, messages: list[dict], max_new_tokens: int = 400, temperature: float = 0.0) -> str:
        system, conv = to_converse(messages)
        data = self.client.converse(conv, system, max_tokens=max_new_tokens, temperature=temperature)
        return text_of(data["output"]["message"])
