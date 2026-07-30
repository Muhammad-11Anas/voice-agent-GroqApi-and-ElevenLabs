"""Streamlit front end for the voice agent.

Run with:  streamlit run app.py

Browsers cannot play a chunk stream, so unlike main.py this buffers the whole
reply before playing it. Text still streams live as the model writes it.
"""
from __future__ import annotations

import hashlib
import logging

import streamlit as st

import config
from agent import Conversation, VoiceAgent
from asr import create_asr
from llm import create_llm
from pipeline import VoicePipeline
from sinks import CollectingSinkFactory
from tts import create_tts

logging.getLogger("httpx").setLevel(logging.WARNING)

USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/smart_toy:"

st.set_page_config(page_title="Voice Agent", layout="centered")


@st.cache_resource(show_spinner=False)
def load_engines():
    """Built once per server process, not once per rerun."""
    config.validate()
    return create_asr(), create_llm(), create_tts()


def get_session() -> tuple[VoicePipeline, CollectingSinkFactory]:
    if "pipeline" not in st.session_state:
        asr, llm, tts = load_engines()
        factory = CollectingSinkFactory()
        agent = VoiceAgent(llm, Conversation(config.SYSTEM_PROMPT,
                                             config.MAX_HISTORY_TURNS))
        st.session_state.sink_factory = factory
        st.session_state.pipeline = VoicePipeline(
            asr=asr, agent=agent, tts=tts,
            sink_factory=factory,
            first_chunk_chars=config.TTS_FIRST_CHUNK_CHARS,
            later_chunk_chars=config.TTS_LATER_CHUNK_CHARS,
        )
        st.session_state.messages = []
        st.session_state.last_recording = None
    return st.session_state.pipeline, st.session_state.sink_factory


def render_history() -> None:
    for message in st.session_state.messages:
        avatar = USER_AVATAR if message["role"] == "user" else BOT_AVATAR
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message.get("voice") is not None:
                st.audio(message["voice"], format="audio/wav")
            elif message.get("speech") is not None:
                st.audio(message["speech"], sample_rate=message["rate"])


def run_turn(wav_bytes: bytes) -> None:
    """Render one exchange live, then store it in the history."""
    pipeline, factory = get_session()

    with st.chat_message("user", avatar=USER_AVATAR):
        transcript_slot = st.empty()
        transcript_slot.markdown("_transcribing..._")
        st.audio(wav_bytes, format="audio/wav")

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        reply_slot = st.empty()
        reply_slot.markdown("_thinking..._")
        audio_slot = st.empty()

    streamed: list[str] = []

    def on_delta(delta: str) -> None:
        streamed.append(delta)
        reply_slot.markdown("".join(streamed))

    result = pipeline.respond(
        wav_bytes,
        on_transcript=transcript_slot.markdown,
        on_delta=on_delta,
        on_reply=lambda text: reply_slot.markdown(text or "_no reply_"),
    )

    if result.is_empty:
        transcript_slot.markdown("_nothing was recognised - please try again_")
        reply_slot.empty()
        return

    sink = factory.last
    speech = sink.samples() if sink is not None and sink.pcm else None
    rate = sink.sample_rate if sink is not None else 0
    if speech is not None:
        audio_slot.audio(speech, sample_rate=rate, autoplay=True)

    st.session_state.messages.append(
        {"role": "user", "content": result.transcript, "voice": wav_bytes})
    st.session_state.messages.append(
        {"role": "assistant", "content": result.reply or "_no reply_",
         "speech": speech, "rate": rate})


def render_sidebar() -> None:
    with st.sidebar:
        st.subheader("Configuration")
        st.write(f"**ASR** {config.ASR_MODEL}")
        st.write(f"**LLM** {config.LLM_MODEL}")
        st.write(f"**TTS** {config.TTS_MODEL}")
        st.divider()
        if st.button("Clear conversation"):
            for key in ("pipeline", "sink_factory", "messages", "last_recording"):
                st.session_state.pop(key, None)
            st.rerun()


def main() -> None:
    st.title("Voice Agent")
    st.caption("Ask anything out loud and hear the answer read back to you.")

    try:
        get_session()
    except Exception as exc:
        st.error(f"Startup failed: {exc}")
        st.stop()

    render_sidebar()

    # Declared before the microphone, so replies always appear above it.
    conversation = st.container()
    with conversation:
        if not st.session_state.messages:
            st.caption("Your conversation will appear here.")
        render_history()

    st.divider()
    with st.container(border=True):
        st.markdown("**Click the microphone to start the conversation.**")
        st.caption("Record your question, then stop. "
                   "You will hear your own recording and the spoken reply.")
        recording = st.audio_input("Record your question", key="mic",
                                   label_visibility="collapsed")

    if recording is None:
        return

    wav_bytes = recording.getvalue()
    # The widget hands back the same bytes on every rerun; fingerprint them so
    # one recording is not answered over and over.
    fingerprint = hashlib.sha1(wav_bytes).hexdigest()
    if fingerprint == st.session_state.get("last_recording"):
        return
    st.session_state.last_recording = fingerprint

    # NOTE: no st.rerun() anywhere in this path. st.rerun() raises a control
    # exception, and wrapping it in a broad `except` turns a normal rerun into
    # a spurious error - which is exactly what broke the recorder widget.
    with conversation:
        try:
            run_turn(wav_bytes)
        except Exception as exc:
            st.error(f"That turn failed: {exc}")


if __name__ == "__main__":
    main()