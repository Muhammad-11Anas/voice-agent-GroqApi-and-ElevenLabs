"""Conversation state. Knows nothing about any specific provider."""
from __future__ import annotations

import logging
from collections.abc import Iterator

from interfaces import LLMEngine

log = logging.getLogger(__name__)


class Conversation:
    """Rolling chat history, trimmed in whole user+assistant pairs.

    Trimming happens only after an assistant reply is appended, so the history
    always alternates cleanly and can never begin with an orphaned assistant
    message - which some providers reject outright.
    """

    def __init__(self, system_prompt: str, max_turns: int) -> None:
        self._system_prompt = system_prompt
        self._max_turns = max_turns
        self._history: list[dict[str, str]] = []

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self._system_prompt}] + self._history

    def add_user(self, text: str) -> None:
        self._history.append({"role": "user", "content": text})

    def amend_last_assistant(self, text: str) -> None:
        """Rewrite the most recent assistant message.

        Used after a barge-in: the model may have generated far more than the
        user actually heard, and the history must reflect what was spoken.
        """
        for message in reversed(self._history):
            if message["role"] == "assistant":
                message["content"] = text or "..."
                return

    def add_assistant(self, text: str) -> None:
        self._history.append({"role": "assistant", "content": text})
        limit = self._max_turns * 2
        if len(self._history) > limit:
            log.debug("Trimmed %d old message(s)", len(self._history) - limit)
            self._history = self._history[-limit:]


class VoiceAgent:
    """Pairs an LLM engine with a conversation."""

    def __init__(self, llm: LLMEngine, conversation: Conversation) -> None:
        self._llm = llm
        self._conversation = conversation

    def reply(self, user_text: str) -> str:
        """Non-streaming. Used by the smoke test."""
        self._conversation.add_user(user_text)
        text = self._llm.complete(self._conversation.messages())
        self._conversation.add_assistant(text)
        return text

    def amend_last_reply(self, text: str) -> None:
        """Correct the stored reply to the text that was actually spoken."""
        self._conversation.amend_last_assistant(text)

    def reply_stream(self, user_text: str) -> Iterator[str]:
        """Yield reply text as generated. History records whatever was produced."""
        self._conversation.add_user(user_text)
        parts: list[str] = []
        try:
            for delta in self._llm.stream(self._conversation.messages()):
                parts.append(delta)
                yield delta
        finally:
            # Runs even if the caller abandons the generator (barge-in), so the
            # history keeps whatever was actually spoken and stays alternating.
            self._conversation.add_assistant("".join(parts).strip() or "...")