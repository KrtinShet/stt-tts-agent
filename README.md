Kokoro TTS setup (ONNX)

This project includes a working Kokoro text-to-speech setup using the `kokoro-onnx` package and local model assets.

What’s included
- `kokoro-onnx` installed via `uv` into `.venv`
- Model assets in `assets/kokoro/`:
  - `kokoro-v1.0.onnx` (CPU model)
  - `voices-v1.0.bin` (voice embeddings)
- `kokoro_tts.py` helper script to list voices and generate WAVs

Quick start
- List available voices: `uv run python kokoro_tts.py --list-voices`
- Generate audio: `uv run python kokoro_tts.py -t "Hello from Kokoro" -v af_bella -o kokoro_out.wav`

Script options
- `--text, -t`: Input text to speak
- `--voice, -v`: Voice name (see `--list-voices`)
- `--speed, -s`: Speech speed 0.5–2.0 (default 1.0)
- `--out, -o`: Output WAV path (default `kokoro_out.wav`)
- `--model`: Path to ONNX model (default `assets/kokoro/kokoro-v1.0.onnx`)
- `--voices`: Path to voices bin (default `assets/kokoro/voices-v1.0.bin`)

Notes
- The default model runs on CPU. For GPU variants, see releases at https://github.com/thewh1teagle/kokoro-onnx/releases and update `--model` accordingly.
- Audio is written at 24 kHz (`kokoro_out.wav`).

Realtime playback
- Play as it streams: `uv run python kokoro_realtime.py -t "This plays in realtime" -v af_bella`
- Optional flags:
  - `--blocksize`: e.g. `512`, `1024` (lower reduces latency; higher reduces underruns)
  - `--latency`: `low`, `high`, or seconds (e.g., `0.1`)
  - `--device`: output device name or index (use `python -c "import sounddevice as sd; print(sd.query_devices())"` to list)

Voice Assistant (LangGraph + Ollama + Whisper + Kokoro)
- Requirements:
  - Ollama running locally: `ollama serve`
  - Pull the model: `ollama pull gemma3:270m`
  - Microphone and speakers configured
- Run the assistant:
  - `uv run python assistant_realtime.py --ollama-model gemma3:270m --voice af_bella`
- Behavior:
  - Listens with VAD (voice activity detection)
  - Transcribes locally (Whisper tiny.en via faster-whisper; first run downloads the model to `assets/whisper-cache`)
  - Sends text to Ollama (gemma3:270m) through a minimal LangGraph agent
  - Generates a full reply with the LLM, then streams TTS playback of the reply
- Useful flags:
  - `--in-device` / `--out-device`: select mic/speaker devices
  - `--blocksize` / `--latency`: tune playback
  - `--no-vad`: use a simple push-to-talk flow

Enhanced Voice Assistant (Streaming + Auto Barge‑In + Persona)
- New file: `assistant_voice_agent.py`
- Start Ollama and pull: `ollama serve` then `ollama pull gemma3:270m`
- Run:
  - `uv run python assistant_voice_agent.py --ollama-model gemma3:270m --voice af_bella`
  - Optional persona: `--system "You are a witty, concise voice assistant."`
  - Devices: `--in-device "MacBook Pro Microphone" --out-device "MacBook Pro Speakers"`
  - Tuning: `--blocksize 512 --latency low`
  - Barge‑in sensitivity: `--barge-min-amp 0.03 --barge-trigger-ms 250`
- Features:
  - Streams LLM tokens and begins speaking mid‑generation
  - Automatic barge‑in: starts recording mic during playback and interrupts speech when you start talking
   - System persona sets tone/style for responses

Script‑by‑Script Overview

This section describes each Python file, what it does, how to run it, and how newer scripts improve on earlier ones.

- `main.py` (Bark one‑shot TTS sample)
  - What: Minimal example using the Hugging Face `suno/bark-small` model to synthesize a single utterance to `bark_out.wav`.
  - When to use: Quick sanity check for an alternative TTS backend (non‑Kokoro). No streaming, no realtime playback.
  - Run: `uv run python main.py`
  - Notes: Requires `transformers` and the Bark model; these are not listed in `pyproject.toml`. If missing, install with `uv add transformers`.

- `kokoro_tts.py` (Kokoro one‑shot TTS to WAV)
  - What: Simple CLI to list Kokoro voices and synthesize text to a WAV file using local ONNX assets.
  - Improvements vs `main.py`: Uses Kokoro ONNX with local assets for fast, consistent synthesis; integrates voice selection and speed control.
  - Run:
    - List voices: `uv run python kokoro_tts.py --list-voices`
    - Synthesize: `uv run python kokoro_tts.py -t "Hello" -v af_bella -o kokoro_out.wav`

- `kokoro_realtime.py` (Realtime Kokoro playback)
  - What: Streams audio chunks from Kokoro as they are generated and plays them immediately via `sounddevice`.
  - Improvements vs `kokoro_tts.py`: Realtime playback instead of waiting for full WAV; lower perceived latency.
  - Run: `uv run python kokoro_realtime.py -t "This plays in realtime" -v af_bella`
  - Tuning: `--blocksize`, `--latency`, `--device` to reduce underruns or latency.

- `kokoro_stream_benchmark.py` (Streaming performance metrics)
  - What: Benchmarks Kokoro streaming: first‑chunk latency, total wall time, audio duration, real‑time factor (RTF), and average chunk size.
  - Improvements vs previous: Adds measurable KPIs to tune models/devices; no playback.
  - Run: `uv run python kokoro_stream_benchmark.py -t "Benchmark this text" -v af_bella`

- `assistant_realtime.py` (Baseline voice assistant)
  - What: End‑to‑end loop — VAD microphone capture → faster‑whisper transcription → LangGraph + Ollama LLM → Kokoro TTS streaming playback of the final reply.
  - Limitations: LLM reply is generated as a whole (non‑streaming); no barge‑in/interrupts during playback.
  - Run: `uv run python assistant_realtime.py --ollama-model gemma3:270m --voice af_bella`
  - Options: `--in-device`, `--out-device`, `--blocksize`, `--latency`, `--no-vad`.

- `assistant_realtime_interrupt.py` (Streaming + manual interrupt)
  - What: Streams LLM tokens and starts speaking mid‑generation; supports manual barge‑in by typing `i` (or `stop`/`skip`) + Enter to interrupt current speech.
  - Improvements vs `assistant_realtime.py`: Much lower perceived latency (speaks as tokens arrive) and adds manual interruption; robust generation‑aware audio buffer drops stale audio on interrupt.
  - Run: `uv run python assistant_realtime_interrupt.py --ollama-model gemma3:270m --voice af_bella`
  - Options: same device/blocksize/latency flags; manual interrupt from the terminal.

- `assistant_voice_agent.py` (Streaming + automatic barge‑in + persona)
  - What: Production‑style loop with token streaming, realtime TTS, automatic barge‑in (detects your speech while it’s talking and interrupts), and optional system persona.
  - Improvements vs `assistant_realtime_interrupt.py`:
    - Automatic barge‑in via a mic‑side VAD + amplitude gate (no need to press keys)
    - Optional `--system` prompt to set assistant style and constraints
    - Cleaned up streaming path using `llm.stream(...)` where available
  - Run: `uv run python assistant_voice_agent.py --ollama-model gemma3:270m --voice af_bella --system "You are a concise, friendly voice assistant."`
  - Tuning: `--barge-min-amp` and `--barge-trigger-ms` to control sensitivity; `--in-device` / `--out-device` to select I/O devices.

Feature Differences (at a glance)
- One‑shot synthesis: `main.py` (Bark) and `kokoro_tts.py` (Kokoro)
- Realtime playback: `kokoro_realtime.py`
- Streaming performance metrics: `kokoro_stream_benchmark.py`
- Voice assistant baseline: `assistant_realtime.py` (no streaming LLM, no barge‑in)
- Voice assistant, streaming + manual interrupt: `assistant_realtime_interrupt.py`
- Voice assistant, streaming + automatic barge‑in + persona: `assistant_voice_agent.py`

Per‑Script Guides
- Bark one‑shot: `docs/main.md`
- Kokoro TTS (WAV): `docs/kokoro_tts.md`
- Kokoro realtime: `docs/kokoro_realtime.md`
- Kokoro stream benchmark: `docs/kokoro_stream_benchmark.md`
- Assistant (baseline): `docs/assistant_realtime.md`
- Assistant (streaming + manual interrupt): `docs/assistant_realtime_interrupt.md`
- Assistant (streaming + auto barge‑in + persona): `docs/assistant_voice_agent.md`

Audio devices quick‑start: `docs/quickstart-devices.md`
