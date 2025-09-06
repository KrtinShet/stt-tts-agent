import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.io.wavfile as wavfile

from kokoro_onnx import Kokoro


ASSETS_DIR = Path("assets/kokoro")
DEFAULT_MODEL = ASSETS_DIR / "kokoro-v1.0.onnx"
DEFAULT_VOICES = ASSETS_DIR / "voices-v1.0.bin"


def synthesize(
    text: str,
    voice: Optional[str] = None,
    speed: float = 1.0,
    out_path: Path = Path("kokoro_out.wav"),
    model_path: Path = DEFAULT_MODEL,
    voices_path: Path = DEFAULT_VOICES,
):
    k = Kokoro(str(model_path), str(voices_path))
    available = k.get_voices()
    if voice is None:
        # Pick a stable default voice
        voice = next((v for v in available if isinstance(v, str)), available[0])

    if voice not in available:
        raise SystemExit(
            f"Voice '{voice}' not found. Available voices: {', '.join(available[:10])}... (total {len(available)})"
        )

    audio, sr = k.create(text=text, voice=voice, speed=speed, lang="en-us")

    # Ensure directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write float32 WAV (no clipping). Convert to int16 if desired.
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    wavfile.write(str(out_path), sr, audio)
    return out_path, sr, voice


def main():
    parser = argparse.ArgumentParser(description="Synthesize speech with Kokoro (ONNX)")
    parser.add_argument("--text", "-t", default="Hello from Kokoro! This is a quick test.")
    parser.add_argument("--voice", "-v", default=None, help="Voice name (see --list-voices)")
    parser.add_argument("--speed", "-s", type=float, default=1.0, help="Speed 0.5–2.0 (default 1.0)")
    parser.add_argument("--out", "-o", type=Path, default=Path("kokoro_out.wav"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES)
    parser.add_argument("--list-voices", action="store_true", help="List available voice names and exit")

    args = parser.parse_args()

    k = Kokoro(str(args.model), str(args.voices))
    if args.list_voices:
        print("Available voices (sample):")
        voices = k.get_voices()
        for name in voices:
            print(name)
        return

    out_path, sr, used_voice = synthesize(
        text=args.text,
        voice=args.voice,
        speed=args.speed,
        out_path=args.out,
        model_path=args.model,
        voices_path=args.voices,
    )
    print(f"Wrote {out_path} at {sr} Hz using voice '{used_voice}'")


if __name__ == "__main__":
    main()

