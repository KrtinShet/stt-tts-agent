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
            HumanMessage(content=m["content"]) if m["role"] == "user" else
            AIMessage(content=m["content"])  # type: ignore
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


class GenerationAudioBuffer:

    def __init__(self):
        self.queue: queue.Queue[tuple[int, np.ndarray | None]] = queue.Queue()
        self.current_chunk: Optional[np.ndarray] = None
        self.current_offset: int = 0
        self.current_gen: int = 0
        self.done_for_current: bool = False
        self.lock = threading.Lock()

    def start_generation(self) -> int:
        with self.lock:
            self.current_gen += 1
            self.done_for_current = False
            # Drop any in-flight chunk
            self.current_chunk = None
            self.current_offset = 0
            return self.current_gen

    def interrupt_generation(self):
        # Move to next generation; queued items for old gens will be ignored
        self.start_generation()

    def put(self, gen: int, audio: np.ndarray):
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        audio = audio.reshape(-1, 1)
        self.queue.put((gen, audio))

    def mark_done(self, gen: int):
        # Sentinel for completion
        self.queue.put((gen, None))

    def read(self, frames: int) -> np.ndarray:
        out = np.zeros((frames, 1), dtype=np.float32)
        filled = 0
        while filled < frames:
            if self.current_chunk is None:
                # Pull next matching chunk for current generation
                while True:
                    try:
                        gen, item = self.queue.get_nowait()
                    except queue.Empty:
                        return out
                    if gen != self.current_gen:
                        # discard stale chunk
                        continue
                    if item is None:
                        with self.lock:
                            self.done_for_current = True
                        # nothing to output; continue to drain remaining queue
                        continue
                    self.current_chunk = item
                    self.current_offset = 0
                    break
            cur = self.current_chunk
            avail = len(cur) - self.current_offset
            n = min(frames - filled, avail)
            if n > 0:
                out[filled:filled + n,
                    0] = cur[self.current_offset:self.current_offset + n, 0]
                filled += n
                self.current_offset += n
            if self.current_offset >= len(cur):
                self.current_chunk = None
                self.current_offset = 0
        return out

    def is_playback_complete(self) -> bool:
        # Complete if we marked done and the queue has no chunks for this generation and no active chunk
        if not self.done_for_current:
            return False
        if self.current_chunk is not None:
            return False
        # Check if any pending items for current generation remain
        # Non-blocking approximation: scan queue contents by draining and requeueing (avoid expensive ops)
        # Instead, rely on callback loop polling over time; return True when buffer is naturally empty
        return self.queue.empty()


class TTSManager:

    def __init__(self,
                 kokoro: Kokoro,
                 voice: str,
                 blocksize: int = 1024,
                 latency: str | float = "low",
                 device: Optional[str] = None):
        self.kokoro = kokoro
        self.voice = voice
        self.blocksize = blocksize
        self.latency = latency
        self.device = device
        self.audio_buf = GenerationAudioBuffer()
        self.text_queue: queue.Queue[tuple[int, Optional[str]]] = queue.Queue()
        self.shutdown = False
        self.player_thread = threading.Thread(target=self._player_loop,
                                              daemon=True)
        self.synth_thread = threading.Thread(target=self._synth_loop,
                                             daemon=True)

    def start(self):
        if not self.player_thread.is_alive():
            self.player_thread.start()
        if not self.synth_thread.is_alive():
            self.synth_thread.start()

    def stop(self):
        self.shutdown = True
        # Interrupt current generation to unblock
        self.audio_buf.interrupt_generation()
        self.text_queue.put((self.audio_buf.current_gen, None))
        # Give threads a moment to exit
        try:
            self.player_thread.join(timeout=0.5)
            self.synth_thread.join(timeout=0.5)
        except Exception:
            pass

    def interrupt(self):
        # Move to next generation and drop pending audio
        self.audio_buf.interrupt_generation()
        # Also mark no more text for previous gen by enqueuing sentinel
        self.text_queue.put((self.audio_buf.current_gen - 1, None))

    def begin_generation(self) -> int:
        gen = self.audio_buf.start_generation()
        return gen

    def append_text(self, gen: int, text: str):
        self.text_queue.put((gen, text))

    def finalize_generation(self, gen: int):
        # Enqueue sentinel to mark done for this generation
        self.text_queue.put((gen, None))

    def _player_loop(self):

        def callback(outdata, frames, time_info, status):
            outdata[:] = self.audio_buf.read(frames)

        with sd.OutputStream(
                samplerate=KOKORO_SR,
                channels=1,
                dtype="float32",
                callback=callback,
                blocksize=self.blocksize,
                latency=self.latency,
                device=self.device,
        ):
            while not self.shutdown:
                # Exit if playback is complete for current generation and no shutdown requested
                if self.audio_buf.is_playback_complete():
                    time.sleep(0.02)
                time.sleep(0.02)

    def _synth_loop(self):
        # Create a new event loop for this thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        while not self.shutdown:
            try:
                gen, text = self.text_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            # Ignore if this piece belongs to a stale generation
            if gen != self.audio_buf.current_gen and text is not None:
                continue
            if text is None:
                # Mark end of generation
                self.audio_buf.mark_done(gen)
                continue
            # Synthesize this piece and stream into the buffer
            async def run_piece():
                async for audio, sr in self.kokoro.create_stream(
                        text=text, voice=self.voice, speed=1.0, lang="en-us"):
                    # If generation changed while synthesizing, drop remaining chunks
                    if gen != self.audio_buf.current_gen:
                        break
                    self.audio_buf.put(gen, audio)

            try:
                loop.run_until_complete(run_piece())
            except Exception:
                # On any error, try to mark as done to avoid hanging
                self.audio_buf.mark_done(gen)

        loop.close()


def record_until_silence(sample_rate=16000,
                         aggressiveness=2,
                         max_seconds=30,
                         start_silence_ms=100,
                         end_silence_ms=700,
                         device=None) -> np.ndarray:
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

    with sd.InputStream(samplerate=sample_rate,
                        channels=1,
                        dtype="float32",
                        blocksize=frame_len,
                        device=device) as stream:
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
    return WhisperModel(model_size,
                        device="cpu",
                        compute_type="int8",
                        download_root=str(WHISPER_CACHE))


def transcribe_audio(model: WhisperModel,
                     audio: np.ndarray,
                     sr: int = 16000) -> str:
    if audio.size == 0:
        return ""
    # faster-whisper expects 16 kHz float32 mono
    segments, info = model.transcribe(audio,
                                      language="en",
                                      beam_size=1,
                                      vad_filter=True)
    text = "".join(s.text for s in segments).strip()
    return text


def main():
    parser = argparse.ArgumentParser(
        description="Realtime voice assistant (VAD -> STT -> LLM -> TTS)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES)
    parser.add_argument("--voice", default="af_bella")
    parser.add_argument("--ollama-model", default="gemma3:270m")
    parser.add_argument("--in-device",
                        default=None,
                        help="Input device name or index")
    parser.add_argument("--out-device",
                        default=None,
                        help="Output device name or index")
    parser.add_argument("--blocksize", type=int, default=1024)
    parser.add_argument("--latency", default="low")
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Use VAD (default). If not set, press Enter to talk.")
    parser.add_argument("--no-vad", dest="vad", action="store_false")
    parser.set_defaults(vad=True)

    args = parser.parse_args()

    # Initialize components
    print("Loading Kokoro…")
    kokoro = Kokoro(str(args.model), str(args.voices))
    if args.voice not in kokoro.get_voices():
        raise SystemExit(
            f"Voice '{args.voice}' not found. Try one of: {', '.join(kokoro.get_voices()[:10])} …"
        )

    print("Loading Whisper… (first time may download tiny.en)")
    whisper = ensure_whisper("tiny.en")

    print(f"Building graph with Ollama model: {args.ollama_model}")
    graph = build_graph(args.ollama_model)
    # Also prepare direct LLM instance for token streaming
    llm = ChatOllama(model=args.ollama_model, temperature=0.4)

    state = AssistantState(messages=[])
    print("Ready. Speak after the beep. Press Ctrl+C to exit.")
    sd.play(np.sin(2 * np.pi * 440 * np.arange(0, 0.1, 1 / 16000)).astype(
        np.float32),
            samplerate=16000)
    sd.wait()

    try:
        while True:
            if args.vad:
                print("Listening…")
                audio = record_until_silence(sample_rate=16000,
                                             aggressiveness=2,
                                             device=args.in_device)
            else:
                input("Press Enter, speak, then press Enter again…")
                duration = 5
                print(f"Recording {duration}s…")
                audio = sd.rec(int(16000 * duration),
                               samplerate=16000,
                               channels=1,
                               dtype='float32')
                sd.wait()
                audio = audio.reshape(-1)

            text = transcribe_audio(whisper, audio, sr=16000)
            if not text:
                print("(No speech detected)")
                continue
            print(f"You: {text}")

            # Streaming LLM generation and realtime speech
            # Begin a new TTS generation and start player
            tts = TTSManager(kokoro,
                             args.voice,
                             blocksize=args.blocksize,
                             latency=args.latency,
                             device=args.out_device)
            tts.start()
            gen = tts.begin_generation()

            # Interrupt watcher: type 'i' + Enter to interrupt current speech
            interrupt_flag = {"stop": False}

            def interrupt_watcher():
                try:
                    s = sys.stdin.readline()
                    if s.strip().lower() in {"i", "stop", "skip"}:
                        interrupt_flag["stop"] = True
                        tts.interrupt()
                except Exception:
                    pass

            watch_thread = threading.Thread(target=interrupt_watcher,
                                            daemon=True)
            watch_thread.start()

            full_reply_parts: list[str] = []

            async def stream_llm_and_speak():
                msgs = [
                    HumanMessage(content=m["content"]) if m["role"] == "user"
                    else AIMessage(content=m["content"])  # type: ignore
                    for m in (state.messages + [{
                        "role": "user",
                        "content": text
                    }])
                ]
                buf = ""
                async for chunk in llm.astream(msgs):
                    part = getattr(chunk, "content", None) or ""
                    if not part:
                        continue
                    full_reply_parts.append(part)
                    buf += part
                    # Emit when we have a sentence or sufficient buffer
                    if any(p in buf for p in ".!?\n") and len(buf) >= 40:
                        tts.append_text(gen, buf)
                        buf = ""
                    elif len(buf) >= 90:
                        tts.append_text(gen, buf)
                        buf = ""
                    if interrupt_flag["stop"]:
                        break
                if buf and not interrupt_flag["stop"]:
                    tts.append_text(gen, buf)
                tts.finalize_generation(gen)

            # Run streaming generation
            asyncio.run(stream_llm_and_speak())

            reply = "".join(full_reply_parts).strip()
            if reply:
                print(f"Assistant: {reply}")
                # Update state history using LangGraph for the next turn
                user_state = AssistantState(messages=state.messages +
                                            [{
                                                "role": "user",
                                                "content": text
                                            }])
                # Inject the assistant reply in state
                state = user_state.model_copy(deep=True)
                state.messages.append({"role": "assistant", "content": reply})
            else:
                print("(Interrupted)")
            # Give player a moment to drain in case of very short replies, then stop
            time.sleep(0.1)
            tts.stop()

    except KeyboardInterrupt:
        print("\nExiting.")


if __name__ == "__main__":
    main()
