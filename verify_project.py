"""Structural check: are all files present and consistent with each other?

Run this after pasting in new versions, and before every commit. It catches
missing files, missing symbols, stale imports, leaked API keys, and stale
signatures before you waste an API call - or push a secret.
"""
from __future__ import annotations

import importlib
import inspect
import re
import sys
from pathlib import Path

# module -> symbols that must exist in it
REQUIRED: dict[str, tuple[str, ...]] = {
    "config": ("validate", "SYSTEM_PROMPT", "MAX_HISTORY_TURNS", "ENABLE_BARGE_IN",
               "ASR_PROMPT", "MAX_COMPLETION_TOKENS", "LLM_REASONING_EFFORT",
               "SHOW_LIVE_CAPTIONS", "TTS_FIRST_CHUNK_CHARS", "INPUT_DEVICE"),
    "interfaces": ("SpeechAudio", "ASREngine", "LLMEngine", "TTSEngine",
                   "AudioSink"),
    "streaming": ("ThinkFilter", "SentenceBuffer"),
    "metrics": ("TurnMetrics", "SessionMetrics"),
    "audio_io": ("MicRecorder", "AudioPlayer", "to_wav_bytes", "play_pcm",
                 "describe_device"),
    "asr": ("create_asr", "GroqWhisperASR"),
    "llm": ("create_llm", "GroqLLM"),
    "tts": ("create_tts", "ElevenLabsTTS"),
    "agent": ("Conversation", "VoiceAgent"),
    "pipeline": ("VoicePipeline", "TurnResult"),
    "sinks": ("BufferSink", "CollectingSinkFactory"),
}

FILES = ("config.py", "interfaces.py", "streaming.py", "metrics.py", "audio_io.py",
         "asr.py", "llm.py", "tts.py", "agent.py", "pipeline.py", "main.py",
         "sinks.py", "app.py",
         "check_setup.py", "list_audio.py", "verify_project.py")

# Modules deleted from the project. Any file still importing these is stale.
REMOVED_MODULES = ("tools",)

# Anything matching these must never reach a commit. Checked against every
# tracked source file - .env itself is gitignored and not scanned.
SECRET_PATTERNS = (
    ("Groq key", re.compile(r"gsk_[A-Za-z0-9]{20,}")),
    ("ElevenLabs key", re.compile(r"\bsk_[A-Za-z0-9]{32,}")),
    ("Azure key", re.compile(r"\b[0-9a-f]{32}\b")),
    ("OpenAI key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
)

# (module, class, method, parameter that must be present)
SIGNATURES = (
    ("pipeline", "VoicePipeline", "respond", "on_delta"),
    ("agent", "VoiceAgent", "amend_last_reply", "text"),
    ("llm", "GroqLLM", "stream", "messages"),
    ("tts", "ElevenLabsTTS", "stream", "text"),
)


def check_files() -> bool:
    ok = True
    for name in FILES:
        if not Path(name).is_file():
            print(f"  [MISSING] {name}")
            ok = False
    if ok:
        print(f"  [ OK ] all {len(FILES)} files present")
    return ok


def check_symbols() -> bool:
    ok = True
    for module_name, symbols in REQUIRED.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            print(f"  [FAIL] import {module_name}: {exc}")
            ok = False
            continue
        missing = [s for s in symbols if not hasattr(module, s)]
        if missing:
            print(f"  [FAIL] {module_name} is missing: {', '.join(missing)}")
            ok = False
        else:
            print(f"  [ OK ] {module_name}")
    return ok


def check_no_stale_imports() -> bool:
    """Catch files that still reference a package we deleted."""
    ok = True
    for name in FILES:
        text = Path(name).read_text(encoding="utf-8", errors="ignore")
        for module in REMOVED_MODULES:
            for pattern in (f"from {module} import", f"from {module}.",
                            f"import {module}\n"):
                if pattern in text:
                    print(f"  [FAIL] {name} still imports the removed "
                          f"{module!r} package")
                    ok = False
    if ok:
        print(f"  [ OK ] no references to removed packages: "
              f"{', '.join(REMOVED_MODULES)}")
    return ok


def check_secrets() -> bool:
    """Refuse to let a real API key be committed."""
    ok = True
    for name in FILES:
        text = Path(name).read_text(encoding="utf-8", errors="ignore")
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                print(f"  [FAIL] {name} looks like it contains a real {label}. "
                      "Move it to .env before committing.")
                ok = False
    if not Path(".gitignore").is_file():
        print("  [FAIL] no .gitignore - .env could be committed by accident")
        ok = False
    elif ".env" not in Path(".gitignore").read_text(encoding="utf-8"):
        print("  [FAIL] .gitignore does not exclude .env")
        ok = False
    if ok:
        print("  [ OK ] no keys in source, and .env is gitignored")
    return ok


def check_signatures() -> bool:
    ok = True
    for module_name, class_name, method, parameter in SIGNATURES:
        try:
            owner = getattr(importlib.import_module(module_name), class_name)
            params = inspect.signature(getattr(owner, method)).parameters
        except Exception as exc:
            print(f"  [FAIL] {module_name}.{class_name}.{method}: {exc}")
            ok = False
            continue
        if parameter not in params:
            print(f"  [FAIL] {class_name}.{method}() has no {parameter!r} "
                  f"parameter - that file is an older version")
            ok = False
        else:
            print(f"  [ OK ] {class_name}.{method}({parameter}=...)")
    return ok


def main() -> int:
    results = []
    for label, check in (("Files", check_files),
                         ("Modules and symbols", check_symbols),
                         ("Stale imports", check_no_stale_imports),
                         ("Secrets", check_secrets),
                         ("Signatures", check_signatures)):
        print(f"\n{label}")
        results.append(check())
    if all(results):
        print("\nProject structure is consistent. Now run: python check_setup.py")
        return 0
    print("\nStructure problems found - fix these before running check_setup.py")
    return 1


if __name__ == "__main__":
    sys.exit(main())