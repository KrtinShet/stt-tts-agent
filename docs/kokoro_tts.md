Kokoro One‑Shot TTS — `kokoro_tts.py`

Purpose
- Synthesize text to a WAV file using local Kokoro ONNX assets. Also lists available voices.

Why this over `main.py`
- Fully local ONNX model with fast startup and predictable latency.
- Voice selection (`--voice`) and speed control (`--speed`).

Prerequisites
- Model assets are included under `assets/kokoro/`:
  - `kokoro-v1.0.onnx`
  - `voices-v1.0.bin`

Common commands
- List voices: `uv run python kokoro_tts.py --list-voices`
- Synthesize: `uv run python kokoro_tts.py -t "Hello from Kokoro" -v af_bella -o kokoro_out.wav`

Options
- `--voice, -v` Voice name (from `--list-voices`)
- `--speed, -s` Speech speed 0.5–2.0 (default 1.0)
- `--model` Path to ONNX model (default `assets/kokoro/kokoro-v1.0.onnx`)
- `--voices` Path to voices bin (default `assets/kokoro/voices-v1.0.bin`)

Notes
- Output sample rate is 24 kHz. File is written as float32 WAV.
- For GPU variants of the model, download from the kokoro-onnx releases and pass via `--model`.

