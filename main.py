"""Push-to-talk voice agent. Hold the hotkey, speak, release.

Press the hotkey again while it is speaking to cut it off and ask something new.
"""
from __future__ import annotations

import logging
import time

import keyboard

import config
from agent import Conversation, VoiceAgent
from asr import create_asr
from audio_io import AudioPlayer, MicRecorder, to_wav_bytes
from llm import create_llm
from metrics import SessionMetrics
from pipeline import VoicePipeline
from tts import create_tts

log = logging.getLogger("voice-agent")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def build_pipeline() -> VoicePipeline:
    asr, llm, tts = create_asr(), create_llm(), create_tts()
    log.info("Engines: asr=%s llm=%s tts=%s", asr.name, llm.name, tts.name)
    agent = VoiceAgent(llm, Conversation(config.SYSTEM_PROMPT,
                                         config.MAX_HISTORY_TURNS))
    return VoicePipeline(
        asr=asr, agent=agent, tts=tts,
        sink_factory=AudioPlayer,
        first_chunk_chars=config.TTS_FIRST_CHUNK_CHARS,
        later_chunk_chars=config.TTS_LATER_CHUNK_CHARS,
    )


def record_while_held(recorder: MicRecorder) -> tuple[bytes, float, float]:
    """Capture audio for as long as the hotkey is down.

    Returns (wav_bytes, recorded_seconds, key_held_seconds).
    """
    log.info("Listening - keep holding, release when done...")
    recorder.start()
    started = time.perf_counter()
    while keyboard.is_pressed(config.HOTKEY):
        time.sleep(0.01)
    held = time.perf_counter() - started
    audio = recorder.stop()
    seconds = len(audio) / recorder.sample_rate
    return to_wav_bytes(audio, recorder.sample_rate), seconds, held


def handle_turn(recorder: MicRecorder, pipeline: VoicePipeline,
                session: SessionMetrics) -> bool:
    """Run one turn. Returns True if the user interrupted it."""
    wav, seconds, held = record_while_held(recorder)

    if seconds < config.MIN_RECORDING_SECONDS:
        log.info("Key held %.2fs, captured %.2fs - too short to send. Hold the "
                 "key DOWN the whole time you speak, then release.", held, seconds)
        return False
    log.info("Captured %.2fs", seconds)

    barge_in = None
    if config.ENABLE_BARGE_IN:
        def barge_in() -> bool:
            return keyboard.is_pressed(config.HOTKEY)

    def show_sentence(sentence: str) -> None:
        log.info("Bot: %s", sentence)

    def show_reply(text: str) -> None:
        if text:
            log.info("Bot: %s", text)

    captions = config.SHOW_LIVE_CAPTIONS
    result = pipeline.respond(
        wav,
        on_transcript=lambda text: log.info("You: %s", text),
        on_speaking=show_sentence if captions else None,
        on_reply=None if captions else show_reply,
        should_stop=barge_in,
    )
    if result.is_empty:
        log.info("Nothing recognised - ignoring.")
        return False

    if result.interrupted:
        log.info("Bot: [interrupted]")
    log.info("%s", result.metrics.line())
    session.add(result.metrics)
    return result.interrupted


def main() -> None:
    configure_logging()
    config.validate()

    pipeline = build_pipeline()
    recorder = MicRecorder(config.INPUT_DEVICE, config.INPUT_CHANNELS)
    session = SessionMetrics()

    log.info("Ready. HOLD DOWN [%s] while you speak, then RELEASE to send.",
             config.HOTKEY.upper())
    if config.ENABLE_BARGE_IN:
        log.info("Press [%s] again while it is speaking to interrupt.",
                 config.HOTKEY.upper())
    log.info("Press [%s] to quit.", config.QUIT_KEY.upper())

    try:
        while not keyboard.is_pressed(config.QUIT_KEY):
            if keyboard.is_pressed(config.HOTKEY):
                interrupted = False
                try:
                    interrupted = handle_turn(recorder, pipeline, session)
                except Exception:
                    log.exception("Turn failed - continuing.")
                # After a barge-in the key is still down and the user is already
                # talking, so loop straight into recording instead of waiting.
                if not interrupted:
                    while keyboard.is_pressed(config.HOTKEY):
                        time.sleep(0.01)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        if config.SHOW_SESSION_REPORT:
            print(session.report())
        log.info("Bye.")


if __name__ == "__main__":
    main()