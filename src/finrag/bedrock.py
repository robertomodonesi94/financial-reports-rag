"""Amazon Bedrock through the Converse API over plain HTTPS (no boto3), with a cost meter that refuses to go over a cap.

Authentication: a Bedrock API key sent as "Authorization: Bearer <key>", read from AWS_BEARER_TOKEN_BEDROCK
(https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys-use.html). A long-term key only allows Bedrock calls.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from .llm import Message

# USD per 1,000 tokens (input, output), on-demand, from the AWS price list (EU), checked on 2026-12-09.
# The eu.* inference profiles route the request to EU regions only.
PRICES_PER_1K = {
    "eu.amazon.nova-2-lite-v1:0": (0.000429, 0.003597),
    "eu.amazon.nova-pro-v1:0": (0.00105, 0.0042),
    "eu.amazon.nova-lite-v1:0": (0.000078, 0.000312),
}
DEFAULT_MODEL = "eu.amazon.nova-2-lite-v1:0"


class BudgetExceeded(RuntimeError):
    """The next call could take the total spend over the cap: nothing was sent."""


@dataclass
class CostMeter:
    """Adds up the cost of every call (from the token counts Bedrock returns) and refuses a call once the total
    could pass cap_usd. With a path, the total is kept in a JSON file, so the cap holds across runs and sessions."""

    cap_usd: float = 2.0
    path: str | None = None
    spent_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    by_model: dict = field(default_factory=dict)
    prices: dict = field(default_factory=dict)   # extra {model: (USD per 1K input, per 1K output)}, e.g. from the config

    def __post_init__(self):
        if self.path and Path(self.path).exists():
            saved = json.loads(Path(self.path).read_text(encoding="utf-8"))
            for k in ("spent_usd", "input_tokens", "output_tokens", "calls", "by_model"):
                if k in saved:
                    setattr(self, k, saved[k])

    def price(self, model_id: str) -> tuple[float, float]:
        if model_id in self.prices:
            return tuple(self.prices[model_id])
        if model_id not in PRICES_PER_1K:
            raise BudgetExceeded(f"no price known for {model_id}: add it to PRICES_PER_1K or set llm_price_per_1k")
        return PRICES_PER_1K[model_id]

    def check(self, model_id: str, max_input_tokens: int, max_output_tokens: int) -> None:
        pin, pout = self.price(model_id)
        worst = self.spent_usd + max_input_tokens / 1000 * pin + max_output_tokens / 1000 * pout
        if worst > self.cap_usd:
            raise BudgetExceeded(f"spent {self.spent_usd:.4f} USD of {self.cap_usd:.2f}: the next call could go over the cap")

    def add(self, model_id: str, input_tokens: int, output_tokens: int) -> float:
        pin, pout = self.price(model_id)
        cost = input_tokens / 1000 * pin + output_tokens / 1000 * pout
        self.spent_usd += cost
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.calls += 1
        m = self.by_model.setdefault(model_id, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
        m["calls"] += 1
        m["input_tokens"] += input_tokens
        m["output_tokens"] += output_tokens
        m["usd"] += cost
        self.save()
        return cost

    def summary(self) -> dict:
        return {"spent_usd": round(self.spent_usd, 4), "cap_usd": self.cap_usd, "calls": self.calls,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "by_model": self.by_model}

    def save(self) -> None:
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.path).write_text(json.dumps({**self.summary(), "spent_usd": self.spent_usd}, indent=2), encoding="utf-8")


def to_converse(messages: list[Message]) -> tuple[list[dict], list[dict]]:
    """Chat messages ({role, content: str}) -> Converse (system blocks, messages). Consecutive turns of the same role are
    merged, because Converse wants user and assistant to alternate."""
    system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
    out: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1]["content"].append({"text": m["content"]})
        else:
            out.append({"role": m["role"], "content": [{"text": m["content"]}]})
    return system, out


def text_of(message: dict) -> str:
    return "\n".join(b["text"] for b in message.get("content", []) if "text" in b).strip()


class BedrockClient:
    """POST /model/{modelId}/converse. Estimates the worst-case cost before each call (prompt size in characters / 3
    as tokens, plus max_tokens) and stops before the cap; records the real cost from the usage Bedrock returns."""

    def __init__(self, model_id: str = DEFAULT_MODEL, region: str = "eu-north-1", meter: CostMeter | None = None,
                 token: str | None = None, timeout: int = 120, retries: int = 4, session: requests.Session | None = None,
                 transport: str = "https", top_k: int = 0):
        self.model_id, self.region, self.timeout, self.retries = model_id, region, timeout, retries
        self.top_k = top_k
        self.meter = meter or CostMeter()
        self.meter.price(model_id)                                   # unknown price: refuse at once
        # transport "boto3": IAM role credentials signed with SigV4, e.g. inside Lambda, where there is no API key
        self._boto = None
        if transport == "boto3":
            import boto3
            from botocore.config import Config
            # new accounts get low Bedrock quotas: adaptive client-side rate limiting, then our own backoff below
            self._boto = boto3.client("bedrock-runtime", region_name=region,
                                      config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
        # With no key in the environment, a placeholder is sent: in a proxy that holds the key, the proxy replaces it.
        self.token = token or os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or "proxy-injected"
        self.http = session or requests.Session()
        self.url = f"https://bedrock-runtime.{region}.amazonaws.com/model/{model_id}/converse"

    def converse(self, messages: list[dict], system: list[dict] | None = None, tools: list[dict] | None = None,
                 max_tokens: int = 400, temperature: float = 0.0) -> dict:
        body: dict = {"messages": messages, "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature}}
        if system:
            body["system"] = system
        if tools:
            body["toolConfig"] = {"tools": [{"toolSpec": t} for t in tools]}
        if self.top_k:   # Nova reads topK from the model-specific fields of Converse
            body["additionalModelRequestFields"] = {"inferenceConfig": {"topK": self.top_k}}
        payload = json.dumps(body)
        self.meter.check(self.model_id, len(payload) // 3 + 50, max_tokens)
        if self._boto is not None:
            for attempt in range(self.retries + 1):
                try:
                    data = self._boto.converse(modelId=self.model_id, **body)
                    break
                except Exception as e:   # botocore ClientError; only throttling and busy service are retried
                    code = getattr(e, "response", {}).get("Error", {}).get("Code", "")
                    if code not in RETRYABLE or attempt == self.retries:
                        raise
                    time.sleep(min(2 ** attempt * 5, 60))
            usage = data.get("usage", {})
            self.meter.add(self.model_id, int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0)))
            return data
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json", "Accept": "application/json"}
        for attempt in range(self.retries + 1):
            r = self.http.post(self.url, data=payload, headers=headers, timeout=self.timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:   # throttled or busy: back off
                time.sleep(min(2 ** attempt * 2, 30))
                continue
            break
        if r.status_code >= 400:
            raise RuntimeError(f"Bedrock {r.status_code}: {r.text[:300]}")
        data = r.json()
        usage = data.get("usage", {})
        self.meter.add(self.model_id, int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0)))
        return data


RETRYABLE = {"ThrottlingException", "ServiceUnavailableException", "ModelNotReadyException", "InternalServerException"}


class BedrockLLM:
    """The LLM interface of llm.py (used by the RAG pipeline and the JSON agent) on top of BedrockClient."""

    def __init__(self, client: BedrockClient):
        self.client = client

    def chat(self, messages: list[Message], max_new_tokens: int = 400, temperature: float = 0.0) -> str:
        system, conv = to_converse(messages)
        data = self.client.converse(conv, system, max_tokens=max_new_tokens, temperature=temperature)
        return text_of(data["output"]["message"])
