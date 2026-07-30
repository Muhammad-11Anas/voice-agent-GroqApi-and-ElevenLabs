"""Microphone capture and speaker playback."""
from __future__ import annotations

import io
import logging
import wave

import numpy as np
import sounddevice as sd

from interfaces import AudioSink

log = logging.getLogger(__name__)

_SAMPLE_WIDTH = 2   # bytes per 16-bit sample


def _can_open(device: int | None, channels: int) -> bool:
    try:
        rate = int(sd.query_devices(device, kind="input")["default_samplerate"])
        with sd.InputStream(device=device, samplerate=rate,
                            channels=channels, dtype="int16"):
            pass
        return True
    except Exception as exc:
        log.debug("Input device %s unusable: %s", device, exc)
        return False


def _wasapi_default_input() -> int | None:
    for api in sd.query_hostapis():
        if "WASAPI" in api["name"].upper():
            index = api.get("default_input_device", -1)
            return index if index is not None and index >= 0 else None
    return None


def describe_device(device: int) -> str:
    info = sd.query_devices(device, kind="input")
    api = sd.query_hostapis()[sd.query_devices(device)["hostapi"]]["name"]
    return f"[{device}] {info['name']} via {api}"


def autoselect_input_device(preferred: int | None, channels: int) -> int:
    """Find an input device that can genuinely be opened.

    Windows default devices sometimes refuse to open (MME error 1 / -9999):
    an unplugged jack, a privacy block, or MME being unreliable. Plugging in
    headphones can also silently change which device is default. Probing beats
    trusting the default.
    """
    candidates: list[int | None] = [preferred, _wasapi_default_input()]
    default_in = sd.default.device[0]
    if default_in is not None and default_in >= 0:
        candidates.append(default_in)
    candidates += [i for i, d in enumerate(sd.query_devices())
                   if d["max_input_channels"] > 0]

    seen: set[int] = set()
    for device in candidates:
        if device is None or device in seen:
            continue
        seen.add(device)
        if _can_open(device, channels):
            log.info("Using input device %s", describe_device(device))
            return device

    raise RuntimeError(
        "No usable microphone found. Run 'python list_audio.py' to see why, and "
        "check Settings > Privacy & security > Microphone > 'Let desktop apps "
        "access your microphone'."
    )


class MicRecorder:
    """Records at the selected device's native rate.

    We never force a sample rate: Whisper reads the rate from the WAV header
    and resamples server-side, so matching the hardware avoids driver
    rejections for no accuracy cost.
    """

    def __init__(self, device: int | None = None, channels: int = 1) -> None:
        self.channels = channels
        self.device = autoselect_input_device(device, channels)
        self.sample_rate = int(
            sd.query_devices(self.device, kind="input")["default_samplerate"])
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None

    @property
    def frames_captured(self) -> int:
        """Samples buffered so far. Lets callers wait on slow (Bluetooth) devices."""
        return sum(len(frame) for frame in self._frames)

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            log.warning("Audio input status: %s", status)
        self._frames.append(indata.copy())   # the driver reuses its buffer

    def start(self) -> None:
        self._frames.clear()
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if not self._frames:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(self._frames, axis=0).reshape(-1)


class AudioPlayer(AudioSink):
    """Blocking PCM sink. Chunks play as soon as they are written."""

    def __init__(self, sample_rate: int, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._stream: sd.OutputStream | None = None
        self._tail = b""

    def __enter__(self) -> "AudioPlayer":
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=self.channels, dtype="int16")
        self._stream.start()
        return self

    def abort(self) -> None:
        """Cut playback now.

        stop() lets the buffered audio finish, which is wrong for barge-in -
        the user would keep hearing a second of speech after interrupting.
        abort() discards it.
        """
        if self._stream is not None:
            self._stream.abort()
        self._tail = b""

    def __exit__(self, *exc_info: object) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._tail = b""

    def write(self, pcm: bytes) -> None:
        """Play raw bytes.

        HTTP chunks land on arbitrary byte boundaries but samples are 2 bytes
        wide, so a trailing odd byte is carried into the next call. Without
        this every later sample shifts by one byte and becomes static.
        """
        if self._stream is None:
            raise RuntimeError("AudioPlayer.write() called outside a 'with' block")
        data = self._tail + pcm
        usable = len(data) - (len(data) % _SAMPLE_WIDTH)
        self._tail, data = data[usable:], data[:usable]
        if data:
            self._stream.write(np.frombuffer(data, dtype=np.int16))


def to_wav_bytes(audio: np.ndarray, sample_rate: int, channels: int = 1) -> bytes:
    """Wrap raw samples in a WAV container, in memory."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(_SAMPLE_WIDTH)
        wav.setframerate(sample_rate)
        wav.writeframes(audio.tobytes())
    return buffer.getvalue()


def play_pcm(pcm: bytes, sample_rate: int) -> None:
    """Play a complete clip and block until it finishes."""
    sd.play(np.frombuffer(pcm, dtype=np.int16), samplerate=sample_rate)
    sd.wait()