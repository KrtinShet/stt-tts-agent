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
  - Streams LLM tokens and starts speaking mid‑generation (no need to wait)
  - Type `i` then Enter during playback to interrupt (barge‑in)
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
