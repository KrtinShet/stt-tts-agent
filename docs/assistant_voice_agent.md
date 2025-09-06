Streaming + Auto Barge‑In + Persona — `assistant_voice_agent.py`

What it adds over `assistant_realtime_interrupt.py`
- Automatic barge‑in: detects your speech (via VAD + amplitude) while speaking and interrupts without keypresses.
- Optional system persona via `--system` to control tone/style.
- Clean, synchronous streaming path using `llm.stream(...)` when available.

Run
- `uv run python assistant_voice_agent.py --ollama-model gemma3:270m --voice af_bella --system "You are a concise, friendly voice assistant."`

Options
- `--barge-min-amp` Minimum mic amplitude to qualify as speech (default 0.02–0.03 works well on built‑in mics).
- `--barge-trigger-ms` Consecutive voiced frames required to trigger an interrupt (e.g., 250 ms).
- `--in-device` / `--out-device`, `--blocksize`, `--latency` as before.

Tips
- Start conservative (higher `--barge-trigger-ms`, slightly higher `--barge-min-amp`) and lower gradually.
- See `docs/quickstart-devices.md` to choose audio devices and reduce underruns.

