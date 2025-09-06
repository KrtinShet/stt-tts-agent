Baseline Voice Assistant — `assistant_realtime.py`

Pipeline
- VAD microphone capture → faster‑whisper transcription → LangGraph + Ollama (LLM) → Kokoro TTS playback of the final reply (non‑streaming LLM).

Use when
- You want the simplest end‑to‑end loop without token‑streaming or barge‑in.

Requirements
- Ollama running: `ollama serve`
- Pull a model (example): `ollama pull gemma3:270m`
- Microphone and speakers configured

Run
- `uv run python assistant_realtime.py --ollama-model gemma3:270m --voice af_bella`

Options
- `--in-device` / `--out-device`: select mic/speaker devices
- `--blocksize` / `--latency`: tune audio playback
- `--no-vad`: disable VAD and use a simple push‑to‑talk path

Notes
- Whisper model (tiny.en) downloads on first run into `assets/whisper-cache`.
- The LLM reply is generated as a whole; for streaming speech during generation, use `assistant_realtime_interrupt.py` or `assistant_voice_agent.py`.

