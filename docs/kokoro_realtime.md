Kokoro Realtime Playback — `kokoro_realtime.py`

Purpose
- Play Kokoro audio as it is generated (streamed) instead of waiting for the full WAV.

Why this over `kokoro_tts.py`
- Lower perceived latency — speech starts almost immediately.

Run
- `uv run python kokoro_realtime.py -t "This plays in realtime" -v af_bella`

Audio device selection
- See `docs/quickstart-devices.md` to list devices and choose a specific output device with `--device`.

Tuning
- `--blocksize` e.g. `512`, `1024`: lower reduces latency, higher may reduce underruns.
- `--latency` `low`, `high`, or seconds (e.g., `0.1`).

