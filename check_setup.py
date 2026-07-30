"""Smoke test. Run this before main.py: python check_setup.py"""
from __future__ import annotations

import sys
import time

import config

_MIC_WARMUP_TIMEOUT = 3.0   # Bluetooth mics can take a second to deliver frames


def check_env() -> bool:
    try:
        config.validate()
    except RuntimeError as exc:
        print(f"  [FAIL] {exc}")
        return False
    print("  [ OK ] GROQ_API_KEY and ELEVENLABS_API_KEY loaded")
    return True


def check_audio() -> bool:
    try:
        import sounddevice as sd
        from audio_io import MicRecorder, describe_device

        print(f"  [ OK ] output: {sd.query_devices(sd.default.device[1])['name']}")

        recorder = MicRecorder(config.INPUT_DEVICE, config.INPUT_CHANNELS)
        print(f"  [ OK ] input : {describe_device(recorder.device)}")
        print(f"  [ OK ] mic rate: {recorder.sample_rate} Hz")

        recorder.start()
        started = time.perf_counter()
        while (recorder.frames_captured == 0
               and time.perf_counter() - started < _MIC_WARMUP_TIMEOUT):
            sd.sleep(50)
        warmup = (time.perf_counter() - started) * 1000
        sd.sleep(200)
        audio = recorder.stop()

        if len(audio) == 0:
            print(f"  [FAIL] mic opened but sent no frames in {_MIC_WARMUP_TIMEOUT}s")
            return False
        print(f"  [ OK ] first frame after {warmup:.0f} ms, {len(audio)} samples captured")
        return True
    except Exception as exc:
        print(f"  [FAIL] audio: {exc}")
        return False


def check_llm() -> bool:
    try:
        from agent import Conversation, VoiceAgent
        from llm import create_llm
        engine = create_llm()
        agent = VoiceAgent(engine, Conversation("Reply with one word.", 4))
        print(f"  [ OK ] {engine.name} ({config.LLM_MODEL}) -> {agent.reply('Say ready.')!r}")
        return True
    except Exception as exc:
        print(f"  [FAIL] LLM: {exc}")
        return False


def check_asr() -> bool:
    try:
        import numpy as np
        from asr import create_asr
        from audio_io import to_wav_bytes
        engine = create_asr()
        silence = np.zeros(16_000, dtype=np.int16)
        engine.transcribe(to_wav_bytes(silence, 16_000))
        print(f"  [ OK ] {engine.name} ({config.ASR_MODEL}) accepted audio")
        return True
    except Exception as exc:
        print(f"  [FAIL] ASR: {exc}")
        return False


def check_tts() -> bool:
    try:
        from audio_io import play_pcm
        from tts import create_tts
        engine = create_tts()
    except Exception as exc:
        print(f"  [FAIL] TTS engine: {exc}")
        return False

    try:
        for name, voice_id in engine.list_voices()[:10]:
            marker = " <-- current" if voice_id == config.ELEVENLABS_VOICE_ID else ""
            print(f"         {name:<40} {voice_id}{marker}")
    except Exception as exc:
        print(f"  [warn] could not list voices: {exc}")

    try:
        speech = engine.synthesize("Setup complete.")
        print(f"  [ OK ] {engine.name} -> {speech.seconds:.1f}s @ {speech.sample_rate} Hz")
        play_pcm(speech.pcm, speech.sample_rate)
        return True
    except Exception as exc:
        print(f"  [FAIL] TTS synth: {exc}")
        return False


CHECKS = (
    ("Environment", check_env),
    ("Audio devices", check_audio),
    ("LLM", check_llm),
    ("ASR", check_asr),
    ("TTS", check_tts),
)


def main() -> int:
    results = []
    for label, check in CHECKS:
        print(f"\n{label}")
        results.append(check())
    print("\n" + ("All checks passed." if all(results) else "Some checks FAILED."))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())