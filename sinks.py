"""Audio sinks that touch no hardware.

Deliberately free of sounddevice: a browser front end runs on servers with no
PortAudio and no sound card, so importing audio_io there would fail outright.
"""
from __future__ import annotations

import numpy as np

from interfaces import AudioSink

_SAMPLE_WIDTH = 2   # bytes per 16-bit sample


class BufferSink(AudioSink):
    """Collects PCM in memory instead of playing it.

    Browsers cannot consume a chunk stream, so a web front end buffers the
    whole reply and hands it to the audio player in one piece.
    """

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.aborted = False
        self._chunks: list[bytes] = []

    def __enter__(self) -> "BufferSink":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def write(self, pcm: bytes) -> None:
        self._chunks.append(pcm)

    def abort(self) -> None:
        self.aborted = True

    @property
    def pcm(self) -> bytes:
        return b"".join(self._chunks)

    @property
    def seconds(self) -> float:
        return len(self.pcm) / _SAMPLE_WIDTH / self.sample_rate

    def samples(self) -> np.ndarray:
        """int16 samples, ready for st.audio(..., sample_rate=...)."""
        data = self.pcm
        usable = len(data) - (len(data) % _SAMPLE_WIDTH)
        return np.frombuffer(data[:usable], dtype=np.int16)


class CollectingSinkFactory:
    """Builds a BufferSink per turn and remembers the most recent one."""

    def __init__(self) -> None:
        self.last: BufferSink | None = None

    def __call__(self, sample_rate: int) -> BufferSink:
        self.last = BufferSink(sample_rate)
        return self.last