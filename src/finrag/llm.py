"""LLM backends behind one tiny interface: local Hugging Face model, any OpenAI-compatible server, or a fake for tests."""
from __future__ import annotations

import re
from typing import Callable, Protocol

import requests

from .config import Config

Message = dict[str, str]
ABSTAIN_TEXT = "I don't know based on the provided documents."


class LLM(Protocol):
    def chat(self, messages: list[Message], max_new_tokens: int = 400, temperature: float = 0.0) -> str: ...


class FakeLLM:
    """Scripted LLM for unit tests and dry runs (no GPU, no download)."""

    def __init__(self, responses: list[str] | None = None, fn: Callable[[list[Message]], str] | None = None):
        self.responses = list(responses or [])
        self.fn = fn
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], max_new_tokens: int = 400, temperature: float = 0.0) -> str:
        self.calls.append(messages)
        if self.fn is not None:
            return self.fn(messages)
        if not self.responses:
            raise RuntimeError("FakeLLM has no scripted response left")
        return self.responses.pop(0)


class OpenAICompatLLM:
    """Talks to any server exposing /chat/completions (vLLM, Ollama, llama.cpp, ...). Lets the API image stay CPU-only."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: int = 120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout = model, timeout
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def chat(self, messages: list[Message], max_new_tokens: int = 400, temperature: float = 0.0) -> str:
        payload = {"model": self.model, "messages": messages, "max_tokens": max_new_tokens, "temperature": temperature}
        r = requests.post(self.url, json=payload, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"].get("content") or ""
        return re.sub(r"(?s)<think>.*?</think>", "", text).strip()     # Qwen3 served with thinking on


def fold_system(messages: list[Message]) -> list[Message]:
    """Some chat templates reject the 'system' role: merge it into the first user message."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    rest = [dict(m) for m in messages if m["role"] != "system"]
    if system and rest and rest[0]["role"] == "user":
        rest[0]["content"] = "\n\n".join(system) + "\n\n" + rest[0]["content"]
    return rest


def split_inputs(encoded):
    """apply_chat_template returns a dict (input_ids, attention_mask) in recent transformers and a bare tensor in old ones."""
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        return encoded["input_ids"], encoded.get("attention_mask")
    return encoded, None


class GPUMemoryError(RuntimeError):
    """The prompt did not fit in GPU memory."""


def _free_gpu(torch) -> None:
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and cuda.is_available():
        cuda.empty_cache()


class HFChatLLM:
    """Local Hugging Face causal LM, 4-bit quantised when a GPU is available (fits a free Colab T4)."""

    def __init__(self, model_name: str, load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        kwargs: dict = {"device_map": "auto"}
        if torch.cuda.is_available() and load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    def chat(self, messages: list[Message], max_new_tokens: int = 400, temperature: float = 0.0) -> str:
        # enable_thinking=False: Qwen3-style templates otherwise write a long <think> block first; other templates ignore it
        kwargs = {"add_generation_prompt": True, "return_tensors": "pt", "return_dict": True, "enable_thinking": False}
        try:
            encoded = self.tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:  # chat templates that reject the system role
            encoded = self.tokenizer.apply_chat_template(fold_system(messages), **kwargs)
        ids, mask = split_inputs(encoded)
        ids = ids.to(self.model.device)
        mask = self._torch.ones_like(ids) if mask is None else mask.to(self.model.device)
        gen: dict = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0, "pad_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            gen["temperature"] = temperature
        try:
            with self._torch.no_grad():
                out = self.model.generate(input_ids=ids, attention_mask=mask, **gen)
            text = self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            return re.sub(r"(?s)<think>.*?</think>", "", text).strip()
        except Exception as e:
            if "OutOfMemory" in type(e).__name__:
                raise GPUMemoryError(f"out of GPU memory with a prompt of {ids.shape[1]} tokens; lower top_k or max_context_chars") from e
            raise
        finally:
            out = None
            _free_gpu(self._torch)


def get_llm(cfg: Config) -> LLM:
    if cfg.llm_backend == "hf":
        return HFChatLLM(cfg.llm_model)
    if cfg.llm_backend == "openai_compat":
        return OpenAICompatLLM(cfg.llm_base_url, cfg.llm_model)
    if cfg.llm_backend == "bedrock":
        from .bedrock import BedrockClient, BedrockLLM, CostMeter
        meter = CostMeter(cfg.cost_cap_usd, cfg.cost_file or None)
        return BedrockLLM(BedrockClient(cfg.llm_model, cfg.bedrock_region, meter, transport=cfg.bedrock_transport, top_k=cfg.bedrock_top_k))
    if cfg.llm_backend == "openai_api":
        from .bedrock import CostMeter
        from .openai_api import ChatCompletionsClient, ChatCompletionsLLM
        prices = {cfg.llm_model: tuple(cfg.llm_price_per_1k)} if cfg.llm_price_per_1k else {}
        meter = CostMeter(cfg.cost_cap_usd, cfg.cost_file or None, prices=prices)
        return ChatCompletionsLLM(ChatCompletionsClient(
            cfg.llm_model, cfg.llm_api_base_url, meter, api_key_env=cfg.llm_api_key_env,
            min_interval_s=cfg.llm_min_interval_s, reasoning_effort=cfg.llm_reasoning_effort))
    if cfg.llm_backend == "fake":
        return FakeLLM(fn=lambda _m: ABSTAIN_TEXT)
    raise ValueError(f"Unknown llm_backend: {cfg.llm_backend}")
