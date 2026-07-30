"""Central configuration. Every tunable value lives here; nothing is hardcoded elsewhere."""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# --- Credentials -----------------------------------------------------------
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE_ID: str = os.getenv("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")

# --- Providers (swap here, not in code) ------------------------------------
ASR_PROVIDER: str = os.getenv("ASR_PROVIDER", "groq")
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq")
TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "elevenlabs")

# --- Models ----------------------------------------------------------------
ASR_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "openai/gpt-oss-120b"
TTS_MODEL = "eleven_flash_v2_5"

# --- Audio -----------------------------------------------------------------
INPUT_DEVICE: int | None = None   # None = auto-select; see list_audio.py
INPUT_CHANNELS = 1
TTS_OUTPUT_FORMAT = "pcm_24000"   # playback rate is derived from this string

# --- Behaviour -------------------------------------------------------------
HOTKEY = "right ctrl"
QUIT_KEY = "esc"
MIN_RECORDING_SECONDS = 0.4
ASR_LANGUAGE: str | None = "en"   # None lets Whisper auto-detect
# Vocabulary hint for Whisper. Words listed here are far more likely to be
# transcribed correctly - add your own names, places and jargon.
ASR_PROMPT: str | None = (
    "Rupees, paisa, Pakistan, Islamabad, Mardan. Technical terms: notebook, "
    "incline, projectile, velocity, acceleration, metres per second squared, "
    "percent, discount, sales tax, machine learning, visa sponsorship."
)
LLM_TEMPERATURE = 0.6
# gpt-oss is a reasoning model: its chain-of-thought is billed against this
# budget even though it never reaches `content`. Too low and a hard question
# spends the lot thinking and returns nothing at all. Reply *length* is
# controlled by SYSTEM_PROMPT, not by this number.
MAX_COMPLETION_TOKENS = 2000
# low | medium | high - gpt-oss only. "low" keeps latency down for speech.
LLM_REASONING_EFFORT: str | None = "low"
MAX_HISTORY_TURNS = 8
SHOW_SESSION_REPORT = True
ENABLE_BARGE_IN = True     # press the hotkey while it speaks to cut it off
SHOW_LIVE_CAPTIONS = True  # print each sentence as it starts playing

# Sentence chunking. The first chunk is released early to minimize
# time-to-first-audio; later chunks grow so TTS has context for good prosody.
# Raise TTS_LATER_CHUNK_CHARS if you hear gaps between sentences.
TTS_FIRST_CHUNK_CHARS = 12
TTS_LATER_CHUNK_CHARS = 80

SYSTEM_PROMPT = (
    "You are a helpful general-purpose voice assistant. Answer any question "
    "the user asks, on any topic, from your own knowledge. "
    "Your replies are spoken aloud, so keep them short and conversational - "
    "usually one or two sentences unless the user asks for more detail. Never "
    "use markdown, bullet points, code blocks, or emoji. Spell out numbers and "
    "abbreviations the way a person would say them. If you do not know "
    "something, say so plainly rather than guessing."
)

_REQUIRED = ("GROQ_API_KEY", "ELEVENLABS_API_KEY")


def validate() -> None:
    """Fail at startup with a clear message rather than deep inside an SDK call."""
    missing = [name for name in _REQUIRED if not globals()[name]]
    if missing:
        raise RuntimeError(
            f"Missing from .env: {', '.join(missing)}. "
            "Create a .env file in the project root with these keys."
        )