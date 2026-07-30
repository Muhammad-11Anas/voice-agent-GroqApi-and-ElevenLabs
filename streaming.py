"""Turning a token stream into chunks that are ready to speak."""
from __future__ import annotations

import re

_OPEN, _CLOSE = "<think>", "</think>"
_SENTENCE_END = re.compile(r"[.!?]['\")\]]*\s")


class ThinkFilter:
    """Drops <think>...</think> spans from a token stream.

    Reasoning models emit a scratchpad that must never reach the speaker. Tags
    can be split across chunks, so we hold back a few characters rather than
    testing each delta in isolation.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False

    def feed(self, delta: str) -> str:
        self._buf += delta
        out: list[str] = []
        while True:
            if self._inside:
                index = self._buf.find(_CLOSE)
                if index == -1:
                    self._buf = self._buf[-(len(_CLOSE) - 1):]
                    break
                self._buf = self._buf[index + len(_CLOSE):]
                self._inside = False
            else:
                index = self._buf.find(_OPEN)
                if index == -1:
                    keep = len(_OPEN) - 1
                    if len(self._buf) > keep:
                        out.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    break
                out.append(self._buf[:index])
                self._buf = self._buf[index + len(_OPEN):]
                self._inside = True
        return "".join(out)

    def flush(self) -> str:
        text, self._buf = ("" if self._inside else self._buf), ""
        return text


class SentenceBuffer:
    """Accumulates streamed text and emits chunks ready to speak.

    The first chunk is released as early as possible to minimise
    time-to-first-audio. Later chunks are allowed to grow, which gives the TTS
    model more context and produces smoother prosody.
    """

    def __init__(self, first_min_chars: int, later_min_chars: int) -> None:
        self._first_min_chars = first_min_chars
        self._later_min_chars = later_min_chars
        self._buf = ""
        self._emitted = 0

    def push(self, delta: str) -> list[str]:
        """Add streamed text; return any chunks that are now ready to speak."""
        self._buf += delta
        min_chars = self._first_min_chars if self._emitted == 0 else self._later_min_chars
        chunks: list[str] = []
        while True:
            match = next(
                (m for m in _SENTENCE_END.finditer(self._buf)
                 if len(self._buf[:m.end()].strip()) >= min_chars),
                None,
            )
            if match is None:
                break
            chunks.append(self._buf[:match.end()].strip())
            self._buf = self._buf[match.end():]
            self._emitted += 1
            min_chars = self._later_min_chars
        return chunks

    def flush(self) -> str:
        """Return whatever is left, e.g. a final sentence with no trailing space."""
        text, self._buf = self._buf.strip(), ""
        if text:
            self._emitted += 1
        return text