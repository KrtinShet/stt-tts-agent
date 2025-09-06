import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from kokoro_onnx import Kokoro


ASSETS_DIR = Path("assets/kokoro")
DEFAULT_MODEL = ASSETS_DIR / "kokoro-v1.0.onnx"
DEFAULT_VOICES = ASSETS_DIR / "voices-v1.0.bin"


@dataclass
class Metrics:
    first_chunk_latency_s: float
    total_audio_s: float
    total_wall_s: float
    rtf: float
    chunks: int
    avg_chunk_audio_s: float


async def run_stream(k: Kokoro, text: str, voice: str, speed: float) -> Metrics:
    t0 = time.perf_counter()
    first_chunk_latency_s: float | None = None
    total_audio_s = 0.0
    chunks = 0

    async for audio, sr in k.create_stream(text=text, voice=voice, speed=speed, lang="en-us"):
        chunks += 1
        if first_chunk_latency_s is None:
            first_chunk_latency_s = time.perf_counter() - t0
        total_audio_s += len(audio) / sr

    total_wall_s = time.perf_counter() - t0
    if first_chunk_latency_s is None:
        first_chunk_latency_s = total_wall_s
    rtf = total_wall_s / total_audio_s if total_audio_s > 0 else float("inf")
    avg_chunk_audio_s = total_audio_s / chunks if chunks else 0.0
    return Metrics(
        first_chunk_latency_s=first_chunk_latency_s,
        total_audio_s=total_audio_s,
        total_wall_s=total_wall_s,
        rtf=rtf,
        chunks=chunks,
        avg_chunk_audio_s=avg_chunk_audio_s,
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark Kokoro streaming performance")
    parser.add_argument("--text", "-t", default=(
        "Kokoro is now set up. This is a quick test of streaming synthesis. "
        "We are measuring first chunk latency and real time factor."
    ))
    parser.add_argument("--voice", "-v", default="af_bella")
    parser.add_argument("--speed", "-s", type=float, default=1.0)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES)

    args = parser.parse_args()
    k = Kokoro(str(args.model), str(args.voices))

    # Validate voice exists
    if args.voice not in k.get_voices():
        raise SystemExit(f"Voice '{args.voice}' not found. Try one of: {', '.join(k.get_voices()[:10])} …")

    metrics = asyncio.run(run_stream(k, args.text, args.voice, args.speed))

    print("Streaming benchmark:")
    print(f"- First-chunk latency: {metrics.first_chunk_latency_s*1000:.0f} ms")
    print(f"- Chunks: {metrics.chunks} (avg {metrics.avg_chunk_audio_s:.2f} s audio/chunk)")
    print(f"- Total audio: {metrics.total_audio_s:.2f} s")
    print(f"- Total wall time: {metrics.total_wall_s:.2f} s")
    print(f"- Real-time factor (RTF): {metrics.rtf:.2f}  (< 1.0 means faster than realtime)")


if __name__ == "__main__":
    main()

