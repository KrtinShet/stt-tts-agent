Streaming + Manual Interrupt — `assistant_realtime_interrupt.py`

What it adds over baseline
- Streams LLM tokens and begins speaking mid‑generation (lower latency).
- Manual barge‑in: type `i` (or `stop`/`skip`) + Enter to interrupt current speech.
- Generation‑aware audio buffer drops stale audio on interrupt.

Run
- `uv run python assistant_realtime_interrupt.py --ollama-model gemma3:270m --voice af_bella`

Options
- `--in-device` / `--out-device`, `--blocksize`, `--latency` as in baseline.

Barge‑in controls
- While the assistant is speaking, type `i` + Enter to interrupt and move to the next turn immediately.

Notes
- Keeps the conversation history minimal and focuses on realtime experience.
- For automatic barge‑in (no keypress) and persona, see `assistant_voice_agent.py`.

