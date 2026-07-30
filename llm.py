"""LLM engines."""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator

import config
from interfaces import LLMEngine
from streaming import ThinkFilter

log = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class GroqLLM(LLMEngine):
    name = "groq"

    def __init__(self, api_key: str, model: str, temperature: float,
                 max_completion_tokens: int,
                 reasoning_effort: str | None = None) -> None:
        from groq import Groq
        self._client = Groq(api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort

    def _create(self, messages: list[dict[str, str]], stream: bool):
        kwargs: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_completion_tokens": self._max_completion_tokens,
            "stream": stream,
        }
        # Only gpt-oss accepts this; sending it to other models would 400.
        if self._reasoning_effort and "gpt-oss" in self._model:
            kwargs["reasoning_effort"] = self._reasoning_effort
        return self._client.chat.completions.create(**kwargs)

    def _warn_if_truncated(self, finish_reason: str | None) -> None:
        if finish_reason == "length":
            log.warning("Hit MAX_COMPLETION_TOKENS=%d. On a reasoning model the "
                        "chain-of-thought spends this budget too - raise it in "
                        "config.py.", self._max_completion_tokens)

    def complete(self, messages: list[dict[str, str]]) -> str:
        choice = self._create(messages, stream=False).choices[0]
        self._warn_if_truncated(choice.finish_reason)
        return _THINK_RE.sub("", choice.message.content or "").strip()

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        think = ThinkFilter()
        finish_reason: str | None = None
        produced = False
        for chunk in self._create(messages, stream=True):
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            visible = think.feed(choice.delta.content or "")
            if visible:
                produced = True
                yield visible
        tail = think.flush()
        if tail:
            produced = True
            yield tail
        self._warn_if_truncated(finish_reason)
        if not produced:
            # A reasoning model can spend the whole budget thinking and emit no
            # content at all. Silence is the worst possible answer for a voice
            # assistant, so say something the user can act on.
            log.warning("Model produced no text (finish_reason=%s)", finish_reason)
            yield ("Sorry, I ran out of room working that one out. "
                   "Could you break it into smaller parts and ask again?")


def create_llm() -> LLMEngine:
    provider = config.LLM_PROVIDER.lower()
    if provider == "groq":
        return GroqLLM(config.GROQ_API_KEY, config.LLM_MODEL,
                       config.LLM_TEMPERATURE, config.MAX_COMPLETION_TOKENS,
                       config.LLM_REASONING_EFFORT)
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}. Supported: groq")