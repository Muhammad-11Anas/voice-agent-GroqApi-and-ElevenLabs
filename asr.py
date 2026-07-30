"""Speech-to-text engines."""
from __future__ import annotations

import logging

import config
from interfaces import ASREngine

log = logging.getLogger(__name__)


class GroqWhisperASR(ASREngine):
    name = "groq/whisper"

    def __init__(self, api_key: str, model: str, language: str | None,
                 prompt: str | None = None) -> None:
        from groq import Groq
        self._client = Groq(api_key=api_key)
        self._model = model
        self._language = language
        self._prompt = prompt

    def transcribe(self, wav_bytes: bytes) -> str:
        kwargs: dict[str, object] = {
            "file": ("speech.wav", wav_bytes),
            "model": self._model,
            "language": self._language,
            "temperature": 0.0,
        }
        # Biases decoding toward this vocabulary - the fix for jargon and names
        # coming back mangled ("notebook" heard as "no-cook", and so on).
        if self._prompt:
            kwargs["prompt"] = self._prompt
        return self._client.audio.transcriptions.create(**kwargs).text.strip()


def create_asr() -> ASREngine:
    provider = config.ASR_PROVIDER.lower()
    if provider == "groq":
        return GroqWhisperASR(config.GROQ_API_KEY, config.ASR_MODEL,
                              config.ASR_LANGUAGE, config.ASR_PROMPT)
    raise ValueError(f"Unknown ASR_PROVIDER {provider!r}. Supported: groq")