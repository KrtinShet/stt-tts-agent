Bark One‑Shot TTS — `main.py`

Purpose
- Minimal example that uses the Hugging Face `suno/bark-small` model to synthesize a single utterance to `bark_out.wav`.

When to use
- Quick sanity check with an alternative TTS backend (not Kokoro). No realtime playback or streaming.

Requirements
- `transformers` and the Bark model are not in `pyproject.toml`. Install if needed:
- `uv add transformers`

Run
- `uv run python main.py`
- Output: `bark_out.wav`

Notes
- This sample downloads the model weights from Hugging Face on first run.
- If you prefer the Kokoro backend (local ONNX), use `kokoro_tts.py` or `kokoro_realtime.py`.

