"""Provider-neutral contracts. Nothing here imports Groq or ElevenLabs."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeechAudio:
    """A complete audio clip plus the rate it must be played at."""
    pcm: bytes
    sample_rate: int

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / self.sample_rate


class ASREngine(ABC):
    name: str = "asr"

    @abstractmethod
    def transcribe(self, wav_bytes: bytes) -> str:
        """Turn WAV audio into text. Returns '' when nothing was recognized."""


class LLMEngine(ABC):
    name: str = "llm"

    @abstractmethod
    def complete(self, messages: list[dict[str, str]]) -> str:
        """Return the whole reply at once. Used by the smoke test."""

    @abstractmethod
    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Yield reply text incrementally as the model generates it."""


class TTSEngine(ABC):
    name: str = "tts"

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Playback rate of the PCM this engine produces."""

    @abstractmethod
    def synthesize(self, text: str) -> SpeechAudio:
        """Render the whole clip before returning. Used by non-streaming callers."""

    @abstractmethod
    def stream(self, text: str) -> Iterator[bytes]:
        """Yield PCM chunks as they render, before the whole clip is ready."""

    def list_voices(self) -> list[tuple[str, str]]:
        """(name, id) pairs available on this account. Optional; empty by default."""
        return []


class AudioSink(ABC):
    """Somewhere PCM can be written to. A local speaker, or a browser buffer."""

    @abstractmethod
    def __enter__(self) -> "AudioSink": ...

    @abstractmethod
    def abort(self) -> None:
        """Stop immediately, discarding audio already buffered for playback."""

    @abstractmethod
    def __exit__(self, *exc_info: object) -> None: ...

    @abstractmethod
    def write(self, pcm: bytes) -> None: ...