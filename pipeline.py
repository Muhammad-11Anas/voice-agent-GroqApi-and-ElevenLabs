"""The voice pipeline: audio in, spoken reply out.

Deliberately free of any UI concern - no hotkeys, no terminal. A Streamlit
front end can reuse this untouched by passing a different sink factory.
"""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

from agent import VoiceAgent
from interfaces import ASREngine, AudioSink, TTSEngine
from metrics import TurnMetrics
from streaming import SentenceBuffer

log = logging.getLogger(__name__)

_STOP = object()   # sentinel: no more sentences are coming

SinkFactory = Callable[[int], AudioSink]


@dataclass(frozen=True)
class TurnResult:
    transcript: str
    reply: str
    metrics: TurnMetrics
    interrupted: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.transcript


class VoicePipeline:
    """Transcribe, generate, and speak - with the three stages overlapped."""

    def __init__(self, asr: ASREngine, agent: VoiceAgent, tts: TTSEngine,
                 sink_factory: SinkFactory,
                 first_chunk_chars: int, later_chunk_chars: int) -> None:
        self._asr = asr
        self._agent = agent
        self._tts = tts
        self._sink_factory = sink_factory
        self._first_chunk_chars = first_chunk_chars
        self._later_chunk_chars = later_chunk_chars

    def _speak(self, sentences: "queue.Queue", turn: TurnMetrics,
               cancelled: threading.Event, stop_requested: Callable[[], bool],
               spoken: list[str], errors: list[BaseException],
               on_speaking: Callable[[str], None] | None) -> None:
        """Consumer thread: stream each sentence's audio straight to the sink."""
        try:
            with self._sink_factory(self._tts.sample_rate) as sink:
                while True:
                    sentence = sentences.get()
                    if sentence is _STOP:
                        return
                    if cancelled.is_set():
                        continue          # keep draining so the queue empties
                    finished = True
                    heard_any = False
                    for chunk in self._tts.stream(sentence):
                        if stop_requested():
                            sink.abort()
                            finished = False
                            break
                        sink.write(chunk)
                        if not heard_any and on_speaking is not None:
                            # Fires on the first chunk, not before the request,
                            # so the caption lands with the sound not ahead of it.
                            on_speaking(sentence)
                        heard_any = True
                        turn.mark("speaking")
                    # A sentence the user only partly heard still belongs in the
                    # history. Dropping it erases the topic entirely, and the
                    # model then has no idea what it was talking about.
                    if finished or heard_any:
                        spoken.append(sentence)
        except BaseException as exc:   # noqa: BLE001 - re-raised on the main thread
            errors.append(exc)

    def respond(self, wav_bytes: bytes,
                on_transcript: Callable[[str], None] | None = None,
                on_delta: Callable[[str], None] | None = None,
                on_speaking: Callable[[str], None] | None = None,
                on_reply: Callable[[str], None] | None = None,
                should_stop: Callable[[], bool] | None = None) -> TurnResult:
        """Run one full turn.

        Callbacks fire at different moments: `on_transcript` once the speech is
        recognized, `on_delta` for each piece of text as it is generated,
        `on_speaking` as each sentence starts playing, and `on_reply` with the
        final text.

        `on_delta` and `on_reply` run on the calling thread; `on_speaking` runs
        on the playback thread. Anything that must stay on the main thread -
        Streamlit rendering, for instance - belongs in `on_delta`.

        Blocks until the reply has finished playing, or until `should_stop()`
        returns True - which cuts playback and stops generating.
        """
        turn = TurnMetrics()
        cancelled = threading.Event()

        def stop_requested() -> bool:
            if cancelled.is_set():
                return True
            if should_stop is not None and should_stop():
                cancelled.set()
                return True
            return False

        transcript = self._asr.transcribe(wav_bytes)
        turn.mark("transcript")
        if not transcript:
            return TurnResult("", "", turn)
        if on_transcript is not None:
            on_transcript(transcript)

        sentences: queue.Queue = queue.Queue()
        errors: list[BaseException] = []
        spoken: list[str] = []
        speaker = threading.Thread(
            target=self._speak,
            args=(sentences, turn, cancelled, stop_requested, spoken, errors,
                  on_speaking),
            daemon=True)
        speaker.start()

        buffer = SentenceBuffer(self._first_chunk_chars, self._later_chunk_chars)
        parts: list[str] = []
        replies = self._agent.reply_stream(transcript)
        try:
            for delta in replies:
                if stop_requested():
                    break
                turn.mark("first_token")
                parts.append(delta)
                if on_delta is not None:
                    on_delta(delta)
                for sentence in buffer.push(delta):
                    turn.mark("first_sentence")
                    sentences.put(sentence)
            else:
                tail = buffer.flush()
                if tail:
                    turn.mark("first_sentence")
                    sentences.put(tail)
            turn.mark("generated")
        finally:
            # Closing the generator lets the agent record the partial reply.
            replies.close()
            # Always queued, even on error, or the consumer blocks forever.
            sentences.put(_STOP)
            speaker.join()

        if errors:
            raise errors[0]

        interrupted = cancelled.is_set()
        if interrupted:
            # Keep what the user actually heard, and flag that it was cut short
            # so the model can resume properly if asked to continue.
            reply = " ".join(spoken).strip()
            self._agent.amend_last_reply(
                f"{reply} [cut off here by the user]" if reply
                else "[interrupted before I said anything]")
        else:
            reply = "".join(parts).strip()

        if on_reply is not None:
            on_reply(reply)

        turn.mark("spoken")
        return TurnResult(transcript, reply, turn, interrupted)