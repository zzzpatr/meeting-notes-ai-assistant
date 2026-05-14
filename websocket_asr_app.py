import asyncio
import contextlib
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

import asr_service


SAMPLE_RATE = 16000
SAMPLE_WIDTH_BYTES = 2
DEFAULT_CHUNK_SECONDS = 4.0
DEFAULT_STEP_SECONDS = 2.0
DEFAULT_MAX_WINDOW_SECONDS = 12.0
DEFAULT_MIN_RMS = 0.008
MAX_REPLACEMENT_CHARS = 3


app = FastAPI(title="Realtime ASR WebSocket")
asr_pipeline = None
pipeline_lock = asyncio.Lock()


@dataclass
class RealtimeAsrSession:
    language: str = "zh"
    task: str = "transcribe"
    hotword_prompt: str = ""
    sample_rate: int = SAMPLE_RATE
    chunk_seconds: float = DEFAULT_CHUNK_SECONDS
    step_seconds: float = DEFAULT_STEP_SECONDS
    max_window_seconds: float = DEFAULT_MAX_WINDOW_SECONDS
    min_rms: float = DEFAULT_MIN_RMS
    audio_buffer: bytearray = field(default_factory=bytearray)
    processed_bytes: int = 0
    last_partial_text: str = ""

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * SAMPLE_WIDTH_BYTES

    @property
    def chunk_bytes(self) -> int:
        return int(self.chunk_seconds * self.bytes_per_second)

    @property
    def step_bytes(self) -> int:
        return int(self.step_seconds * self.bytes_per_second)

    @property
    def max_window_bytes(self) -> int:
        return int(self.max_window_seconds * self.bytes_per_second)

    def append_audio(self, audio_bytes: bytes) -> None:
        self.audio_buffer.extend(audio_bytes)
        if len(self.audio_buffer) > self.max_window_bytes:
            overflow = len(self.audio_buffer) - self.max_window_bytes
            del self.audio_buffer[:overflow]
            self.processed_bytes = max(0, self.processed_bytes - overflow)

    def should_transcribe(self) -> bool:
        enough_audio = len(self.audio_buffer) >= self.chunk_bytes
        enough_new_audio = len(self.audio_buffer) - self.processed_bytes >= self.step_bytes
        return enough_audio and enough_new_audio and self.has_speech()

    def mark_processed(self) -> None:
        self.processed_bytes = len(self.audio_buffer)

    def audio_array(self) -> np.ndarray:
        samples = np.frombuffer(bytes(self.audio_buffer), dtype=np.int16)
        return samples.astype(np.float32) / 32768.0

    def has_speech(self) -> bool:
        audio = self.audio_array()
        if audio.size == 0:
            return False

        return float(np.sqrt(np.mean(np.square(audio)))) >= self.min_rms


@app.on_event("startup")
def load_pipeline() -> None:
    global asr_pipeline
    asr_pipeline = asr_service.build_asr_pipeline()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws/asr")
async def websocket_asr(websocket: WebSocket) -> None:
    await websocket.accept()
    session = RealtimeAsrSession(**parse_session_options(websocket))
    await websocket.send_json(
        {
            "type": "ready",
            "sample_rate": session.sample_rate,
            "encoding": "pcm_s16le",
            "channels": 1,
        }
    )

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                session.append_audio(message["bytes"])
                if session.should_transcribe():
                    await send_transcript(websocket, session, "partial")
                    session.mark_processed()
                continue

            if message.get("text") is not None:
                should_close = await handle_text_message(websocket, session, message["text"])
                if should_close:
                    break
                continue

    except WebSocketDisconnect:
        return
    finally:
        with contextlib.suppress(RuntimeError):
            await websocket.close()


def parse_session_options(websocket: WebSocket) -> dict[str, Any]:
    query = websocket.query_params
    options: dict[str, Any] = {
        "language": query.get("language", "zh"),
        "task": query.get("task", "transcribe"),
        "hotword_prompt": query.get("hotword_prompt", ""),
    }

    for key in ("chunk_seconds", "step_seconds", "max_window_seconds", "min_rms"):
        if query.get(key):
            options[key] = float(query[key])

    return options


async def handle_text_message(websocket: WebSocket, session: RealtimeAsrSession, text: str) -> bool:
    if text == "flush":
        await send_transcript(websocket, session, "partial")
        session.mark_processed()
        return False

    if text == "end":
        await send_transcript(websocket, session, "final")
        return True

    await websocket.send_json({"type": "error", "message": f"Unsupported text command: {text}"})
    return False


async def send_transcript(websocket: WebSocket, session: RealtimeAsrSession, message_type: str) -> None:
    if not session.audio_buffer:
        await websocket.send_json({"type": message_type, "text": ""})
        return

    if not session.has_speech():
        await websocket.send_json(
            {
                "type": message_type,
                "text": session.last_partial_text if message_type == "partial" else "",
                "filtered": True,
                "reason": "low_audio_energy",
            }
        )
        return

    result = await transcribe_session_audio(session)
    text = asr_service.get_transcript_text(result, session.language)

    if is_hallucinated_repetition(text):
        await websocket.send_json(
            {
                "type": message_type,
                "text": session.last_partial_text if message_type == "partial" else "",
                "filtered": True,
                "reason": "repetitive_hallucination",
            }
        )
        return

    session.last_partial_text = text
    await websocket.send_json(
        {
            "type": message_type,
            "text": text,
            "timestamped": asr_service.format_timestamped_chunks(result, session.language),
        }
    )


async def transcribe_session_audio(session: RealtimeAsrSession) -> dict:
    async with pipeline_lock:
        return await asyncio.to_thread(
            asr_service.transcribe_audio_array,
            asr_pipeline,
            session.audio_array(),
            session.sample_rate,
            session.language,
            session.task,
            session.hotword_prompt,
        )


def is_hallucinated_repetition(text: str) -> bool:
    normalized = text.strip()
    if not normalized:
        return False

    if normalized.count("�") > MAX_REPLACEMENT_CHARS:
        return True

    tokens = re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", normalized)
    if len(tokens) < 8:
        return False

    token_counts = {token: tokens.count(token) for token in set(tokens)}
    most_common_count = max(token_counts.values())
    if most_common_count >= 8 and most_common_count / len(tokens) >= 0.6:
        return True

    repeated_pairs = sum(1 for left, right in zip(tokens, tokens[1:]) if left == right)
    return repeated_pairs >= 6
