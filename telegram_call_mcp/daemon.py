from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .call_engine import TelegramCallEngine
from .config import Settings
from .stt import LocalSTTEngine
from .tts import LocalTTSEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("ntgcalls").setLevel(logging.INFO)
logging.getLogger("webrtc").setLevel(logging.WARNING)
logging.getLogger("pytgcalls").setLevel(logging.INFO)
logger = logging.getLogger(__name__)


class CallRequest(BaseModel):
    question: str = Field(..., min_length=1)
    context: str = ""
    target_user: str = ""
    wait_for_answer: bool = True
    confirm_answer: bool = True
    fallback_to_text: bool = True
    ring_timeout_seconds: int | None = None
    max_answer_seconds: int | None = None
    silence_ms: int | None = None
    no_speech_seconds: int | None = None
    confirm_wait_seconds: int | None = None
    text_reply_wait_seconds: int | None = None


class MessageRequest(BaseModel):
    message: str = Field(..., min_length=1)
    target_user: str = ""
    wait_for_reply_seconds: int = Field(default=0, ge=0, le=600)


class MediaRequest(BaseModel):
    file_path: str = Field(..., min_length=1)
    media_type: str = Field(..., pattern="^(video|audio)$")
    caption: str = ""
    target_user: str = ""
    voice_note: bool = False
    video_note: bool = False
    supports_streaming: bool = True
    title: str = ""
    performer: str = ""
    wait_for_reply_seconds: int = Field(default=0, ge=0, le=600)


class _AppContainer:
    settings: Settings
    tts: LocalTTSEngine
    stt: LocalSTTEngine
    engine: TelegramCallEngine


state = _AppContainer()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        import static_ffmpeg

        static_ffmpeg.add_paths()
    except Exception:
        pass
    state.settings = Settings.load()
    state.tts = LocalTTSEngine(state.settings)
    state.stt = LocalSTTEngine(state.settings)
    state.engine = TelegramCallEngine(state.settings, state.tts, state.stt)
    await state.engine.start()
    logger.info("VoxLatch daemon listening on %s", state.settings.daemon_url)
    try:
        yield
    finally:
        await state.engine.stop()
        await state.tts.close()


app = FastAPI(title="VoxLatch Local Voice-Call Daemon", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    tts_health = await state.tts.check_health()
    return {
        "status": "ok",
        "telegram": state.engine.status_dict(),
        "tts": tts_health,
        "stt": state.stt.health_info(),
    }


@app.post("/reload-session")
async def reload_session() -> dict[str, Any]:
    ok = await state.engine.reload_session()
    return {
        "authorized": ok,
        "telegram": state.engine.status_dict(),
    }


@app.post("/call")
async def call_user(req: CallRequest) -> dict[str, Any]:
    result = await state.engine.call_user(
        question=req.question,
        context=req.context,
        target_user=req.target_user or None,
        wait_for_answer=req.wait_for_answer,
        confirm_answer=req.confirm_answer,
        fallback_to_text=req.fallback_to_text,
        ring_timeout_seconds=req.ring_timeout_seconds,
        max_answer_seconds=req.max_answer_seconds,
        silence_ms=req.silence_ms,
        no_speech_seconds=req.no_speech_seconds,
        confirm_wait_seconds=req.confirm_wait_seconds,
        text_reply_wait_seconds=req.text_reply_wait_seconds,
    )
    return result.to_dict()


@app.post("/message")
async def send_message(req: MessageRequest) -> dict[str, Any]:
    return await state.engine.send_text_message(
        message=req.message,
        target_user=req.target_user or None,
        wait_for_reply_seconds=req.wait_for_reply_seconds,
    )


@app.post("/media")
async def send_media(req: MediaRequest) -> dict[str, Any]:
    return await state.engine.send_media(
        file_path=req.file_path,
        media_type=req.media_type,
        caption=req.caption,
        target_user=req.target_user or None,
        voice_note=req.voice_note,
        video_note=req.video_note,
        supports_streaming=req.supports_streaming,
        title=req.title,
        performer=req.performer,
        wait_for_reply_seconds=req.wait_for_reply_seconds,
    )


def main() -> None:
    settings = Settings.load()
    uvicorn.run(
        "telegram_call_mcp.daemon:app",
        host=settings.daemon_host,
        port=settings.daemon_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
