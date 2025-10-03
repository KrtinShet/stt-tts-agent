import argparse
import asyncio
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional

import numpy as np
import sounddevice as sd
import webrtcvad

from faster_whisper import WhisperModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph
from pydantic import BaseModel, Field

from kokoro_onnx import Kokoro, SAMPLE_RATE as KOKORO_SR


ASSETS_DIR = Path("assets")
KOKORO_DIR = ASSETS_DIR / "kokoro"
DEFAULT_MODEL = KOKORO_DIR / "kokoro-v1.0.onnx"
DEFAULT_VOICES = KOKORO_DIR / "voices-v1.0.bin"
WHISPER_CACHE = ASSETS_DIR / "whisper-cache"


class AssistantState(BaseModel):
    messages: List[dict] = Field(default_factory=list)


def build_graph(model_name: str = "gemma3:270m"):
    llm = ChatOllama(model=model_name, temperature=0.4)

    def model_node(state: AssistantState):
        msgs = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])  # type: ignore
            for m in state.messages
        ]
        ai = llm.invoke(msgs)
        new = state.model_copy(deep=True)
        new.messages.append({"role": "assistant", "content": ai.content})
        return new

    g = StateGraph(AssistantState)
    g.add_node("model", model_node)
    g.set_entry_point("model")
    g.set_finish_point("model")
    return g.compile()


class ChunkBuffer:
    def __init__(self):
        self.queue: queue.Queue[np.ndarray] = queue.Queue()
        self.current: Optional[np.ndarray] = None
        self.offset: int = 0
        self.done = False
        self.lock = threading.Lock()

    def put(self, audio: np.ndarray):
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio = audio.reshape(-1, 1)
        self.queue.put(audio)

    def mark_done(self):
        with self.lock:
            self.done = True

    def read(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 1), dtype=np.float32)
        filled = 0
        while filled < frames:
            if self.current is None:
                try:
                    self.current = self.queue.get_nowait()
                except queue.Empty:
                    break
                self.offset = 0
            cur = self.current
            avail = len(cur) - self.offset
            n = min(frames - filled, avail)
            if n > 0:
                out[filled : filled + n, 0] = cur[self.offset : self.offset + n, 0]
                filled += n
                self.offset += n
            if self.offset >= len(cur):
                self.current = None
                self.offset = 0
        return out


def stream_tts_play(kokoro: Kokoro, text: str, voice: str, blocksize: int = 1024, latency: str | float = "low", device: Optional[str] = None):
    buf = ChunkBuffer()

    def producer():
        async def run():
            async for audio, sr in kokoro.create_stream(text=text, voice=voice, speed=1.0, lang="en-us"):
                buf.put(audio)
            buf.mark_done()

        asyncio.run(run())

    prod = threading.Thread(target=producer, daemon=True)
    prod.start()

    def callback(outdata, frames, time_info, status):
        outdata[:] = buf.read(frames)

    with sd.OutputStream(samplerate=KOKORO_SR, channels=1, dtype="float32", callback=callback, blocksize=blocksize, latency=latency, device=device):
        while True:
            with buf.lock:
                done = buf.done
            if done and buf.queue.empty() and buf.current is None:
                break
            sd.sleep(25)


def record_until_silence(sample_rate=16000, aggressiveness=2, max_seconds=30, start_silence_ms=100, end_silence_ms=700) -> np.ndarray:
    vad = webrtcvad.Vad(aggressiveness)
    frame_ms = 30
    frame_len = int(sample_rate * frame_ms / 1000)
    ring: List[np.ndarray] = []
    voiced = False
    start_silence = 0
    end_silence = 0
    collected: List[np.ndarray] = []
    start_t = time.time()

    def to_pcm16(x: np.ndarray) -> bytes:
        x = np.clip(x, -1.0, 1.0)
        x16 = (x * 32768).astype(np.int16)
        return x16.tobytes()

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32", blocksize=frame_len) as stream:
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
                    if start_silence >= start_silence_ms:
                        # still waiting for speech
                        pass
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


def ensure_whisper(model_size: str = "tiny.en") -> WhisperModel:
    WHISPER_CACHE.mkdir(parents=True, exist_ok=True)
    # CPU-friendly defaults
    return WhisperModel(model_size, device="cpu", compute_type="int8", download_root=str(WHISPER_CACHE))


def transcribe_audio(model: WhisperModel, audio: np.ndarray, sr: int = 16000) -> str:
    if audio.size == 0:
        return ""
    # faster-whisper expects 16 kHz float32 mono
    segments, info = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
    text = "".join(s.text for s in segments).strip()
    return text


def main():
    parser = argparse.ArgumentParser(description="Realtime voice assistant (VAD -> STT -> LLM -> TTS)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES)
    parser.add_argument("--voice", default="af_bella")
    parser.add_argument("--ollama-model", default="gemma3:270m")
    parser.add_argument("--in-device", default=None, help="Input device name or index")
    parser.add_argument("--out-device", default=None, help="Output device name or index")
    parser.add_argument("--blocksize", type=int, default=1024)
    parser.add_argument("--latency", default="low")
    parser.add_argument("--vad", action="store_true", help="Use VAD (default). If not set, press Enter to talk.")
    parser.add_argument("--no-vad", dest="vad", action="store_false")
    parser.set_defaults(vad=True)

    args = parser.parse_args()

    # Initialize components
    print("Loading Kokoro…")
    kokoro = Kokoro(str(args.model), str(args.voices))
    if args.voice not in kokoro.get_voices():
        raise SystemExit(f"Voice '{args.voice}' not found. Try one of: {', '.join(kokoro.get_voices()[:10])} …")

    print("Loading Whisper… (first time may download tiny.en)")
    whisper = ensure_whisper("tiny.en")

    print(f"Building graph with Ollama model: {args.ollama_model}")
    graph = build_graph(args.ollama_model)

    state = AssistantState(messages=[])
    print("Ready. Speak after the beep. Press Ctrl+C to exit.")
    sd.play(np.sin(2*np.pi*440*np.arange(0,0.1,1/16000)).astype(np.float32), samplerate=16000)
    sd.wait()

    try:
        while True:
            if args.vad:
                print("Listening…")
                audio = record_until_silence(sample_rate=16000, aggressiveness=2)
            else:
                input("Press Enter, speak, then press Enter again…")
                duration = 5
                print(f"Recording {duration}s…")
                audio = sd.rec(int(16000*duration), samplerate=16000, channels=1, dtype='float32')
                sd.wait()
                audio = audio.reshape(-1)

            text = transcribe_audio(whisper, audio, sr=16000)
            if not text:
                print("(No speech detected)")
                continue
            print(f"You: {text}")

            # LLM via LangGraph
            user_state = AssistantState(messages=state.messages + [{"role": "user", "content": text}])
            result = graph.invoke(user_state)
            state = AssistantState(**result)
            reply = next((m["content"] for m in state.messages[::-1] if m["role"] == "assistant"), "")
            print(f"Assistant: {reply}")

            # TTS streaming playback
            stream_tts_play(kokoro, reply, args.voice, blocksize=args.blocksize, latency=args.latency, device=args.out_device)

    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()

