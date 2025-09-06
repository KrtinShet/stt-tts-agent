import argparse
import asyncio
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd

from kokoro_onnx import Kokoro, SAMPLE_RATE as KOKORO_SR


ASSETS_DIR = Path("assets/kokoro")
DEFAULT_MODEL = ASSETS_DIR / "kokoro-v1.0.onnx"
DEFAULT_VOICES = ASSETS_DIR / "voices-v1.0.bin"


class ChunkBuffer:
    def __init__(self):
        self.queue: deque[np.ndarray] = deque()
        self.current: np.ndarray | None = None
        self.offset: int = 0
        self.done: bool = False
        self.lock = threading.Lock()

    def put(self, audio: np.ndarray):
        # Expect 1-D float32, convert to (N,1)
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio = audio.reshape(-1, 1)
        with self.lock:
            self.queue.append(audio)

    def mark_done(self):
        with self.lock:
            self.done = True

    def is_empty(self) -> bool:
        with self.lock:
            return (self.current is None) and (len(self.queue) == 0)

    def read(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 1), dtype=np.float32)
        filled = 0
        while filled < frames:
            with self.lock:
                if self.current is None:
                    if self.queue:
                        self.current = self.queue.popleft()
                        self.offset = 0
                    else:
                        # no data ready; leave remaining zeros
                        break
                cur = self.current
                off = self.offset
            # copy outside lock
            available = len(cur) - off
            n = min(frames - filled, available)
            if n > 0:
                out[filled : filled + n, 0] = cur[off : off + n, 0]
                filled += n
                off += n
            # update state
            with self.lock:
                self.offset = off
                if self.offset >= len(self.current):
                    self.current = None
                    self.offset = 0
        return out


def main():
    parser = argparse.ArgumentParser(description="Realtime playback of Kokoro streaming TTS")
    parser.add_argument("--text", "-t", default=(
        "Hello! This is a realtime playback test using Kokoro. "
        "It should start speaking in about a second."
    ))
    parser.add_argument("--voice", "-v", default="af_bella")
    parser.add_argument("--speed", "-s", type=float, default=1.0)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES)
    parser.add_argument("--blocksize", type=int, default=1024, help="Audio blocksize in frames")
    parser.add_argument("--latency", default="low", help="PortAudio latency setting: 'low', 'high', or seconds")
    parser.add_argument("--device", type=str, default=None, help="Output device name or index")

    args = parser.parse_args()

    k = Kokoro(str(args.model), str(args.voices))
    if args.voice not in k.get_voices():
        raise SystemExit(
            f"Voice '{args.voice}' not found. Try one of: {', '.join(k.get_voices()[:10])} …"
        )

    buf = ChunkBuffer()

    def producer():
        async def run():
            async for audio, sr in k.create_stream(
                text=args.text, voice=args.voice, speed=args.speed, lang="en-us"
            ):  # sr is 24000
                buf.put(audio)
            buf.mark_done()

        asyncio.run(run())

    prod_thr = threading.Thread(target=producer, daemon=True)
    prod_thr.start()

    def callback(outdata, frames, time_info, status):  # noqa: D401
        if status:
            # You may see underflow warnings if text-to-audio lags behind
            pass
        data = buf.read(frames)
        outdata[:] = data

    stream = sd.OutputStream(
        samplerate=KOKORO_SR,
        channels=1,
        dtype="float32",
        callback=callback,
        blocksize=args.blocksize,
        latency=args.latency,
        device=args.device,
        finished_callback=None,
    )

    start_t = time.perf_counter()
    with stream:
        # Wait until all buffered audio is played
        while True:
            if buf.done and buf.is_empty():
                break
            sd.sleep(50)
    dur = time.perf_counter() - start_t
    print(f"Playback finished in {dur:.2f}s (device SR {KOKORO_SR} Hz)")


if __name__ == "__main__":
    main()

