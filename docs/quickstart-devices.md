Audio Devices Quick‑Start

List audio devices
- `uv run python -c "import sounddevice as sd; print(sd.query_devices())"`
- Each device has an index and a name; you can pass either to `--in-device` / `--out-device` (assistants) or `--device` (realtime player).

Select devices
- By name (macOS example): `--in-device "MacBook Pro Microphone" --out-device "MacBook Pro Speakers"`
- By index (cross‑platform): `--in-device 2 --out-device 5`
- Default device: omit the flags or pass `None`.

Latency and blocksize
- Lower `--blocksize` (e.g., 256–512) reduces latency but risks underruns; increase if you hear dropouts.
- `--latency low` often works well; try a numeric value like `--latency 0.1` if needed.

Troubleshooting
- If you get PortAudio errors, try selecting explicit devices by index.
- Close apps that use the mic/speakers exclusively (video calls, DAWs) before running.

