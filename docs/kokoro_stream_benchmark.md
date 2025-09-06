Kokoro Streaming Benchmark — `kokoro_stream_benchmark.py`

Purpose
- Measure streaming performance: first‑chunk latency, total audio seconds, total wall time, real‑time factor (RTF), chunk count, and average chunk audio length.

Why it’s useful
- Provides KPIs for tuning models/devices and verifying system performance without audio playback.

Run
- `uv run python kokoro_stream_benchmark.py -t "Benchmark this text" -v af_bella`

Interpreting metrics
- First‑chunk latency: time until first audio chunk is available.
- RTF: wall_time / audio_time. Less than 1.0 means faster than realtime.

