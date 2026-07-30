"""Text-to-speech engines."""
from __future__ import annotations

import logging
from collections.abc import Iterator

import config
from interfaces import SpeechAudio, TTSEngine

log = logging.getLogger(__name__)


class ElevenLabsTTS(TTSEngine):
    name = "elevenlabs"

    def __init__(self, api_key: str, voice_id: str,
                 model: str, output_format: str) -> None:
        from elevenlabs.client import ElevenLabs
        self._client = ElevenLabs(api_key=api_key)
        self._voice_id = voice_id
        self._model = model
        self._output_format = output_format
        self._sample_rate = self._rate_from_format(output_format)

    @staticmethod
    def _rate_from_format(output_format: str) -> int:
        """Derive playback rate from the format string, so the two can't drift apart."""
        if not output_format.startswith("pcm_"):
            raise ValueError(
                f"{output_format!r} is not raw PCM. Audio is played without a "
                "decoder, so TTS_OUTPUT_FORMAT must be pcm_16000/22050/24000."
            )
        return int(output_format.split("_")[1])

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _request(self, text: str, streaming: bool) -> Iterator[bytes]:
        # /stream returns bytes via chunked encoding before rendering finishes;
        # convert() waits for the whole clip.
        method = (self._client.text_to_speech.stream if streaming
                  else self._client.text_to_speech.convert)
        return method(
            voice_id=self._voice_id,
            model_id=self._model,
            text=text,
            output_format=self._output_format,
        )

    def synthesize(self, text: str) -> SpeechAudio:
        pcm = b"".join(self._request(text, streaming=False))
        return SpeechAudio(pcm=pcm, sample_rate=self._sample_rate)

    def stream(self, text: str) -> Iterator[bytes]:
        yield from self._request(text, streaming=True)

    def list_voices(self) -> list[tuple[str, str]]:
        try:
            result = self._client.voices.get_all()
        except AttributeError:               # renamed in newer SDK versions
            result = self._client.voices.search()
        return [(voice.name, voice.voice_id) for voice in result.voices]


def create_tts() -> TTSEngine:
    provider = config.TTS_PROVIDER.lower()
    if provider == "elevenlabs":
        return ElevenLabsTTS(config.ELEVENLABS_API_KEY, config.ELEVENLABS_VOICE_ID,
                             config.TTS_MODEL, config.TTS_OUTPUT_FORMAT)
    raise ValueError(f"Unknown TTS_PROVIDER {provider!r}. Supported: elevenlabs")