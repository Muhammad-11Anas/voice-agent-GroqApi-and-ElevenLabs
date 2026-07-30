# Real-Time Voice AI Agent

A local voice assistant: hold a key, speak, and hear a spoken answer back.
Speech is transcribed, an LLM reasons over it, and the reply is streamed to
your speakers sentence by sentence so audio starts before the model has
finished writing.

Ships with two front ends over one shared pipeline:

- **`main.py`** — push-to-talk desktop app. Streaming playback, barge-in.
- **`app.py`** — Streamlit web app with a microphone button.

## Live demo

**[voice-agent-groq-and-elevenlabs.streamlit.app](https://voice-agent-groq-and-elevenlabs.streamlit.app/)**

This is the web version (`app.py`). Browsers can't stream audio chunk by
chunk, so it buffers the full reply before playing it — noticeably slower
than the desktop app, which starts speaking in under 2 seconds. See
[Known limitations](#known-limitations).

## What it does

- **Speech to text** — Groq Whisper (`whisper-large-v3-turbo`)
- **Reasoning** — Groq `openai/gpt-oss-120b`, a general-purpose assistant with
  rolling conversation memory
- **Text to speech** — ElevenLabs (Azure Speech also supported, see
  `TTS_PROVIDER` in Configuration)
- **Streaming end to end** — LLM tokens stream into a sentence buffer, each
  finished sentence goes straight to TTS, and PCM chunks play as they arrive
- **Barge-in** *(desktop only)* — press the hotkey while it is speaking to cut
  it off and ask something new
- **Live captions** — each sentence prints as it starts playing
- **Latency instrumentation** — every turn is timed from the moment you release
  the key

## Measured latency

Time to first audible sound on the desktop app, averaged over a session:

| Version | Time to first audio |
|---|---|
| Blocking pipeline (before streaming) | 2943 ms |
| Streaming pipeline | **~1600 ms** |

A typical turn breaks down roughly as: transcription 320 ms, first LLM token
+680 ms, first sentence ready +60 ms, first audio +650 ms.

## Architecture
             +-----------------------------------+

microphone --> | MicRecorder / st.audio_input |
+-----------------------------------+
| WAV bytes
v
+-----------------------------------+
| VoicePipeline.respond() |
| |
| ASREngine.transcribe() |
| | |
| v |
| VoiceAgent.reply_stream() -----+--> live text
| | text deltas |
| v |
| SentenceBuffer |
| | sentences |
| v (queue) |
| [speaker thread] |
| TTSEngine.stream() |
| | PCM chunks |
| v |
| AudioSink.write() -------------+--> speaker / browser
+-----------------------------------+


Every provider sits behind an interface in `interfaces.py`, so swapping
ElevenLabs for Azure — or adding a new ASR — touches one file and a config
line. `pipeline.py` contains no UI code at all, which is why the desktop and
web front ends share it unchanged.

## Setup

Requires Python 3.11+.

```bash
git clone <https://github.com/Muhammad-11Anas/voice-agent-GroqApi-and-ElevenLabs>
cd voice-agent

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

You need a **Groq** key (free, from console.groq.com) plus one TTS provider — **ElevenLabs**.

### Verify before running

```bash
python verify_project.py   # files, imports, signatures, no leaked keys
python check_setup.py      # credentials, audio devices, live API calls
```

`check_setup.py` opens your microphone, calls each API once, and plays a test
phrase. If something is misconfigured it fails here rather than mid-conversation.

## Usage

### Desktop (streaming, with barge-in)

```bash
python main.py
```

- **Hold Right Ctrl** while speaking, release to send
- **Press Right Ctrl again** while it is talking to interrupt
- **Esc** to quit and print the latency summary

### Web

```bash
streamlit run app.py
```

Click the microphone, record, stop. Your recording and the spoken reply are
both playable in the chat.

## Deploying to Streamlit Community Cloud

Streamlit Cloud doesn't read `.env` — secrets are set through the app
dashboard (**Settings → Secrets**) in TOML format:

```toml
GROQ_API_KEY = "gsk_your_key_here"
TTS_PROVIDER = "elevenlabs"
ELEVENLABS_API_KEY = "sk_your_key_here"
ELEVENLABS_VOICE_ID = "TX3LPaxmHKxFdv7VOQHJ"
```

`app.py` bridges `st.secrets` into `os.environ` on startup, so `config.py`
works unchanged whether it's reading from a local `.env` or Streamlit Cloud's
secrets store.

## Configuration

Everything tunable lives in `config.py`:

| Setting | Purpose |
|---|---|
| `TTS_PROVIDER` | `elevenlabs` or `azure` |
| `INPUT_DEVICE` | `None` auto-selects a working mic; run `list_audio.py` to pin one |
| `MAX_COMPLETION_TOKENS` | Includes the reasoning model's chain-of-thought, not just the reply |
| `LLM_REASONING_EFFORT` | `low` / `medium` / `high` — `low` keeps voice latency down |
| `ASR_PROMPT` | Vocabulary hint for Whisper; add your own names and jargon |
| `TTS_LATER_CHUNK_CHARS` | Raise it if you hear gaps between sentences |
| `ENABLE_BARGE_IN` | Interrupt-on-hotkey (desktop only) |
| `MAX_HISTORY_TURNS` | Conversation memory depth |

## Project structure

config.py all settings, no hardcoded values elsewhere
interfaces.py provider-neutral contracts (ASR / LLM / TTS / AudioSink)
streaming.py sentence chunking, reasoning-scratchpad filter
metrics.py per-turn latency timestamps
pipeline.py the orchestration - no UI code
agent.py conversation state
asr.py Groq Whisper
llm.py Groq LLM
tts.py ElevenLabs
audio_io.py mic capture and speaker playback (desktop only)
sinks.py in-memory audio sink (web, no hardware needed)
main.py push-to-talk CLI
app.py Streamlit UI
check_setup.py live smoke test
list_audio.py audio device diagnostic
verify_project.py structural + secrets check


## Known limitations

- **No live transcription of your own speech.** Groq Whisper is a batch API —
  there are no partial results. Live user captions would need a streaming ASR
  provider such as Deepgram or AssemblyAI.
- **The web version cannot stream playback or support barge-in.** Both are
  browser platform limits, not bugs — audio only starts once the full reply
  has been synthesized.
- **The model can hallucinate.** It has no tools and no web access, so anything
  after its training cutoff, exact statistics, or specific personal details may
  be confidently wrong.
- **Transcription degrades on long technical sentences**, especially over a
  Bluetooth headset in hands-free mode. Short sentences and a decent
  microphone help; `ASR_PROMPT` helps with jargon.