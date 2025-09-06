import argparse
import asyncio
import sys
import threading
import time
from pathlib import Path
from typing import Optional, List

import numpy as np
import sounddevice as sd
import webrtcvad

from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro, SAMPLE_RATE as KOKORO_SR
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama


ASSETS_DIR = Path("assets")
KOKORO_DIR = ASSETS_DIR / "kokoro"
DEFAULT_MODEL = KOKORO_DIR / "kokoro-v1.0.onnx"
DEFAULT_VOICES = KOKORO_DIR / "voices-v1.0.bin"
WHISPER_CACHE = ASSETS_DIR / "whisper-cache"


def beep(freq=880.0, dur=0.08, sr=16000):
    t = np.arange(int(dur * sr)) / sr
    sd.play((0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), samplerate=sr)
    sd.wait()


def ensure_whisper(model_size: str = "tiny.en") -> WhisperModel:
    WHISPER_CACHE.mkdir(parents=True, exist_ok=True)
    return WhisperModel(model_size, device="cpu", compute_type="int8", download_root=str(WHISPER_CACHE))


def record_until_silence(sample_rate=16000, aggressiveness=2, max_seconds=30, start_silence_ms=120, end_silence_ms=600, device=None) -> np.ndarray:
    vad = webrtcvad.Vad(aggressiveness)
    frame_ms = 30
    frame_len = int(sample_rate * frame_ms / 1000)
    voiced = False
    start_silence = 0
    end_silence = 0
    collected: List[np.ndarray] = []
    start_t = time.time()

    def to_pcm16(x: np.ndarray) -> bytes:
        x = np.clip(x, -1.0, 1.0)
        return (x * 32768).astype(np.int16).tobytes()

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=frame_len, device=device) as stream:
        while True:
            if time.time() - start_t > max_seconds:
                break
            block, _ = stream.read(frame_len)
            block = block.reshape(-1)
            is_speech = vad.is_speech(to_pcm16(block), sample_rate)

            if not voiced:
                if is_speech:
                    voiced = True
                    collected.append(block)
                    start_silence = 0
                else:
                    start_silence += frame_ms
            else:
                collected.append(block)
                if is_speech:
                    end_silence = 0
                else:
                    end_silence += frame_ms
                    if end_silence >= end_silence_ms:
                        break

    if collected:
        return np.concatenate(collected)
    return np.zeros(0, dtype=np.float32)


class StopFlag:
    def __init__(self):
        self._stop = False
        self._lock = threading.Lock()

    def set(self):
        with self._lock:
            self._stop = True

    def clear(self):
        with self._lock:
            self._stop = False

    def is_set(self) -> bool:
        with self._lock:
            return self._stop


class GenerationAudioBuffer:
    def __init__(self):
        import queue

        self.queue: "queue.Queue[tuple[int, np.ndarray | None]]" = queue.Queue()
        self.current_chunk: Optional[np.ndarray] = None
        self.current_offset: int = 0
        self.current_gen: int = 0
        self.done_for_current: bool = False
        self.lock = threading.Lock()

    def start_generation(self) -> int:
        with self.lock:
            self.current_gen += 1
            self.done_for_current = False
            self.current_chunk = None
            self.current_offset = 0
            return self.current_gen

    def interrupt_generation(self):
        self.start_generation()

    def put(self, gen: int, audio: np.ndarray):
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio = audio.reshape(-1, 1)
        self.queue.put((gen, audio))

    def mark_done(self, gen: int):
        self.queue.put((gen, None))

    def read(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 1), dtype=np.float32)
        filled = 0
        while filled < frames:
            if self.current_chunk is None:
                while True:
                    try:
                        gen, item = self.queue.get_nowait()
                    except Exception:
                        return out
                    if gen != self.current_gen:
                        continue
                    if item is None:
                        with self.lock:
                            self.done_for_current = True
                        continue
                    self.current_chunk = item
                    self.current_offset = 0
                    break
            cur = self.current_chunk
            avail = len(cur) - self.current_offset
            n = min(frames - filled, avail)
            if n > 0:
                out[filled : filled + n, 0] = cur[self.current_offset : self.current_offset + n, 0]
                filled += n
                self.current_offset += n
            if self.current_offset >= len(cur):
                self.current_chunk = None
                self.current_offset = 0
        return out

    def is_playback_complete(self) -> bool:
        if not self.done_for_current:
            return False
        if self.current_chunk is not None:
            return False
        return True


class TTSManager:
    def __init__(self, kokoro: Kokoro, voice: str, out_device: Optional[str], blocksize: int, latency: str | float):
        self.kokoro = kokoro
        self.voice = voice
        self.device = out_device
        self.blocksize = blocksize
        self.latency = latency
        self.audio_buf = GenerationAudioBuffer()
        self._shutdown = False
        self._player_thread = threading.Thread(target=self._player_loop, daemon=True)
        self._synth_thread = threading.Thread(target=self._synth_loop, daemon=True)
        import queue
        self.text_queue: "queue.Queue[tuple[int, Optional[str]]]" = queue.Queue()

    def start(self):
        if not self._player_thread.is_alive():
            self._player_thread.start()
        if not self._synth_thread.is_alive():
            self._synth_thread.start()

    def stop(self):
        self._shutdown = True
        self.audio_buf.interrupt_generation()
        self.text_queue.put((self.audio_buf.current_gen, None))
        try:
            self._player_thread.join(timeout=0.5)
            self._synth_thread.join(timeout=0.5)
        except Exception:
            pass

    def begin_generation(self) -> int:
        return self.audio_buf.start_generation()

    def append_text(self, gen: int, text: str):
        self.text_queue.put((gen, text))

    def finalize_generation(self, gen: int):
        self.text_queue.put((gen, None))

    def interrupt(self):
        self.audio_buf.interrupt_generation()

    def _player_loop(self):
        def callback(outdata, frames, time_info, status):
            outdata[:] = self.audio_buf.read(frames)

        with sd.OutputStream(samplerate=KOKORO_SR, channels=1, dtype="float32", callback=callback, blocksize=self.blocksize, latency=self.latency, device=self.device):
            while not self._shutdown:
                time.sleep(0.02)

    def _synth_loop(self):
        while not self._shutdown:
            try:
                gen, text = self.text_queue.get(timeout=0.1)
            except Exception:
                continue
            if text is None:
                self.audio_buf.mark_done(gen)
                continue

            async def run_piece():
                async for audio, sr in self.kokoro.create_stream(text=text, voice=self.voice, speed=1.0, lang="en-us"):
                    if gen != self.audio_buf.current_gen:
                        break
                    self.audio_buf.put(gen, audio)

            try:
                asyncio.run(run_piece())
            except Exception:
                self.audio_buf.mark_done(gen)


class BargeInDetector:
    def __init__(self, sample_rate=16000, device=None, aggressiveness=3, trigger_ms=250, min_amplitude=0.02):
        self.sample_rate = sample_rate
        self.device = device
        self.vad = webrtcvad.Vad(aggressiveness)
        self.frame_ms = 30
        self.frame_len = int(sample_rate * self.frame_ms / 1000)
        self.trigger_frames = max(1, trigger_ms // self.frame_ms)
        self.min_amp = float(min_amplitude)
        self.stop_flag = StopFlag()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.enabled = False

    def start(self):
        if not self.thread.is_alive():
            self.thread.start()

    def arm(self):
        self.stop_flag.clear()
        self.enabled = True

    def disarm(self):
        self.enabled = False
        self.stop_flag.clear()

    def triggered(self) -> bool:
        return self.stop_flag.is_set()

    def _loop(self):
        def to_pcm16(x: np.ndarray) -> bytes:
            x = np.clip(x, -1.0, 1.0)
            return (x * 32768).astype(np.int16).tobytes()

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", blocksize=self.frame_len, device=self.device) as stream:
            consec = 0
            while True:
                block, _ = stream.read(self.frame_len)
                block = block.reshape(-1)
                amp = float(np.mean(np.abs(block)))
                is_speech = self.vad.is_speech(to_pcm16(block), self.sample_rate)
                if self.enabled and is_speech and amp >= self.min_amp:
                    consec += 1
                else:
                    consec = 0
                if self.enabled and consec >= self.trigger_frames:
                    self.stop_flag.set()
                    # Keep armed; the main loop will disarm when handled
                time.sleep(0.0)


def main():
    parser = argparse.ArgumentParser(description="Realtime voice assistant with automatic barge-in and persona")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES)
    parser.add_argument("--voice", default="af_bella")
    parser.add_argument("--ollama-model", default="gemma3:270m")
    parser.add_argument("--system", default=(
        "You are a concise, friendly voice assistant. "
        "Keep answers short (1-2 sentences) and actionable."
    ))
    parser.add_argument("--in-device", default=None)
    parser.add_argument("--out-device", default=None)
    parser.add_argument("--blocksize", type=int, default=1024)
    parser.add_argument("--latency", default="low")
    parser.add_argument("--barge-min-amp", type=float, default=0.02)
    parser.add_argument("--barge-trigger-ms", type=int, default=250)
    args = parser.parse_args()

    print("Loading Kokoro…")
    kokoro = Kokoro(str(args.model), str(args.voices))
    if args.voice not in kokoro.get_voices():
        raise SystemExit(f"Voice '{args.voice}' not found. Try one of: {', '.join(kokoro.get_voices()[:10])} …")

    print("Loading Whisper… (tiny.en)")
    whisper = ensure_whisper("tiny.en")

    print(f"Starting Ollama client: {args.ollama_model}")
    llm = ChatOllama(model=args.ollama_model, temperature=0.4)

    tts = TTSManager(kokoro, args.voice, out_device=args.out_device, blocksize=args.blocksize, latency=args.latency)
    tts.start()

    barge = BargeInDetector(sample_rate=16000, device=args.in_device, aggressiveness=3, trigger_ms=args.barge_trigger_ms, min_amplitude=args.barge_min_amp)
    barge.start()

    messages: List[dict] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print("Ready. Speak after the beep. Ctrl+C to exit.")
    beep()

    try:
        while True:
            # Listen for an utterance
            print("Listening…")
            audio = record_until_silence(sample_rate=16000, aggressiveness=2, device=args.in_device)
            segments, _ = whisper.transcribe(audio, language="en", beam_size=1, vad_filter=True)
            text = "".join(s.text for s in segments).strip()
            if not text:
                print("(No speech detected)")
                continue
            print(f"You: {text}")

            # Build message list
            msgs = []
            for m in messages:
                if m["role"] == "system":
                    msgs.append(SystemMessage(content=m["content"]))
            for m in messages:
                if m["role"] == "user":
                    msgs.append(HumanMessage(content=m["content"]))
                elif m["role"] == "assistant":
                    msgs.append(AIMessage(content=m["content"]))
            msgs.append(HumanMessage(content=text))

            # Begin generation and arm barge-in during playback
            gen = tts.begin_generation()
            barge.arm()

            full_reply_parts: List[str] = []
            buf = ""

            # Prefer synchronous streaming to avoid per-turn event loop lifecycle issues
            try:
                stream_cm = llm.stream(msgs)
                has_cm = True
            except AttributeError:
                stream_cm = None
                has_cm = False

            if has_cm and hasattr(stream_cm, "__enter__"):
                with stream_cm as stream:
                    for chunk in stream:
                        part = getattr(chunk, "content", None) or ""
                        if not part:
                            continue
                        full_reply_parts.append(part)
                        buf += part
                        # Emit sentences to TTS as they form
                        if any(p in buf for p in ".!?\n") and len(buf) >= 40:
                            tts.append_text(gen, buf)
                            buf = ""
                        elif len(buf) >= 90:
                            tts.append_text(gen, buf)
                            buf = ""
                        if barge.triggered():
                            break
            elif has_cm:
                # Basic iterator fallback
                for chunk in llm.stream(msgs):
                    part = getattr(chunk, "content", None) or ""
                    if not part:
                        continue
                    full_reply_parts.append(part)
                    buf += part
                    if any(p in buf for p in ".!?\n") and len(buf) >= 40:
                        tts.append_text(gen, buf)
                        buf = ""
                    elif len(buf) >= 90:
                        tts.append_text(gen, buf)
                        buf = ""
                    if barge.triggered():
                        break
            else:
                # Last resort: non-streaming invoke
                ai = llm.invoke(msgs)
                part = getattr(ai, "content", None) or ""
                full_reply_parts.append(part)
                buf += part

            if buf and not barge.triggered():
                tts.append_text(gen, buf)
            tts.finalize_generation(gen)

            reply = "".join(full_reply_parts).strip()
            if not barge.triggered() and reply:
                messages.append({"role": "user", "content": text})
                messages.append({"role": "assistant", "content": reply})
                print(f"Assistant: {reply}")
            else:
                print("(Barged in)")

            # Disarm barge-in when done and small drain
            time.sleep(0.1)
            barge.disarm()

    except KeyboardInterrupt:
        print("\nExiting.")
    finally:
        tts.stop()


if __name__ == "__main__":
    main()
