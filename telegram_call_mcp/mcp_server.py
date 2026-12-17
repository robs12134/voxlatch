from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

from .config import PROJECT_ROOT, Settings

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

mcp = MCPServer(
    "voxlatch",
    instructions=(
        "Use VoxLatch when you need real-time spoken input, approval, or clarification from the user "
        "by calling them directly on Telegram. Keep spoken questions concise, natural, and free of "
        "raw code blocks or long file paths. VoxLatch pre-synthesizes your question to speech on local GPU, "
        "streams it over an encrypted 1-on-1 Telegram P2P WebRTC voice call, transcribes the user's spoken reply "
        "on local GPU, reads it back for confirmation, and falls back to a Telegram message if unanswered."
    ),
)

_settings = Settings.load()


async def _ensure_daemon() -> str:
    """Ensure the shared local Telegram call daemon is running and return its base URL."""
    base_url = _settings.daemon_url
    async with httpx.AsyncClient(timeout=2.0) as client:
        try:
            resp = await client.get(f"{base_url}/health")
            if resp.status_code == 200:
                return base_url
        except Exception:
            pass

    # Spawn shared daemon in the background (with CUDA LD_LIBRARY_PATH wrapper)
    script = PROJECT_ROOT / "scripts" / "run-daemon.sh"
    log_dir = _settings.data_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "daemon.log"

    logger.info("Starting shared VoxLatch daemon via %s", script)
    with open(log_file, "a", encoding="utf-8") as lf:
        subprocess.Popen(
            ["/bin/bash", str(script)],
            cwd=str(PROJECT_ROOT),
            stdout=lf,
            stderr=lf,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.monotonic() + 20.0
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            try:
                resp = await client.get(f"{base_url}/health")
                if resp.status_code == 200:
                    return base_url
            except Exception:
                pass
    raise RuntimeError(
        f"Shared VoxLatch daemon did not become ready at {base_url}. "
        f"Check logs at {log_file}"
    )


def _format_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


@mcp.tool()
async def call_user(
    question: str,
    context: str = "",
    target_user: str = "",
    wait_for_answer: bool = True,
    confirm_answer: bool = True,
    fallback_to_text: bool = True,
    ring_timeout_seconds: int | None = None,
    max_answer_seconds: int | None = None,
) -> str:
    """Place a live 1-on-1 Telegram voice call to the user, ask a question via local TTS, and return their transcribed spoken answer.

    Args:
        question: Concise, natural-sounding question to speak to the user (avoid raw code/symbols).
        context: Optional short 1-sentence context spoken right before the question (e.g., which project or task is calling).
        target_user: Optional Telegram @username or numeric user ID override. Defaults to TELEGRAM_TARGET_USER from .env.
        wait_for_answer: If True (default), listens for the user's spoken reply and transcribes it. If False, delivers the voice message and hangs up.
        confirm_answer: If True (default), reads back the transcribed answer and waits CONFIRM_WAIT_SECONDS (silence = send, saying 'no' repeats).
        fallback_to_text: If True (default), sends the question as a Telegram text message if the call is missed/rejected and waits TEXT_REPLY_WAIT_SECONDS for a text or voice-note reply.
        ring_timeout_seconds: Optional override for how long to ring before treating as missed.
        max_answer_seconds: Optional override for maximum answer recording length.
    """
    base_url = await _ensure_daemon()
    ring_s = ring_timeout_seconds or _settings.ring_timeout_seconds
    max_ans_s = max_answer_seconds or _settings.max_answer_seconds
    total_timeout = (
        ring_s
        + (max_ans_s * 3 if wait_for_answer else 15)
        + _settings.confirm_wait_seconds * 3
        + _settings.text_reply_wait_seconds
        + 60
    )

    payload = {
        "question": question,
        "context": context,
        "target_user": target_user,
        "wait_for_answer": wait_for_answer,
        "confirm_answer": confirm_answer,
        "fallback_to_text": fallback_to_text,
        "ring_timeout_seconds": ring_timeout_seconds,
        "max_answer_seconds": max_answer_seconds,
    }
    async with httpx.AsyncClient(timeout=float(total_timeout)) as client:
        resp = await client.post(f"{base_url}/call", json=payload)
        resp.raise_for_status()
        return _format_json(resp.json())


@mcp.tool()
async def send_telegram_message(
    message: str,
    target_user: str = "",
    wait_for_reply_seconds: int = 0,
) -> str:
    """Send a Telegram text message to the user, optionally waiting for a text or voice-note reply.

    Use this for non-urgent updates, links, code snippets, or status summaries that don't need a phone call.

    Args:
        message: The message text to send.
        target_user: Optional Telegram @username or numeric user ID override. Defaults to TELEGRAM_TARGET_USER.
        wait_for_reply_seconds: How many seconds to wait for a reply (0 = fire and forget).
    """
    base_url = await _ensure_daemon()
    timeout = max(30.0, float(wait_for_reply_seconds) + 30.0)
    payload = {
        "message": message,
        "target_user": target_user,
        "wait_for_reply_seconds": wait_for_reply_seconds,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{base_url}/message", json=payload)
        resp.raise_for_status()
        return _format_json(resp.json())


@mcp.tool()
async def send_telegram_video(
    file_path: str,
    caption: str = "",
    target_user: str = "",
    video_note: bool = False,
    supports_streaming: bool = True,
    wait_for_reply_seconds: int = 0,
) -> str:
    """Send a local video file (MP4, MOV, MKV, WebM, etc.) to the user on Telegram.

    Automatically probes duration and resolution so Telegram renders an inline streamable video player.

    Args:
        file_path: Absolute or ~-relative path to the local video file.
        caption: Optional caption displayed with the video.
        target_user: Optional Telegram @username or numeric user ID override. Defaults to TELEGRAM_TARGET_USER.
        video_note: If True, sends as a circular Telegram video note.
        supports_streaming: If True (default), marks the video as streamable inline in Telegram.
        wait_for_reply_seconds: Optional seconds to wait for a text or voice-note reply (0 = fire and forget).
    """
    base_url = await _ensure_daemon()
    timeout = max(120.0, float(wait_for_reply_seconds) + 120.0)
    payload = {
        "file_path": file_path,
        "media_type": "video",
        "caption": caption,
        "target_user": target_user,
        "video_note": video_note,
        "supports_streaming": supports_streaming,
        "wait_for_reply_seconds": wait_for_reply_seconds,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{base_url}/media", json=payload)
        resp.raise_for_status()
        return _format_json(resp.json())


@mcp.tool()
async def send_telegram_audio(
    file_path: str,
    caption: str = "",
    target_user: str = "",
    voice_note: bool = False,
    title: str = "",
    performer: str = "",
    wait_for_reply_seconds: int = 0,
) -> str:
    """Send a local audio file (MP3, WAV, OGG, M4A, FLAC, etc.) or voice note to the user on Telegram.

    Automatically probes audio duration so Telegram renders an inline audio player or voice-note waveform.

    Args:
        file_path: Absolute or ~-relative path to the local audio file.
        caption: Optional caption displayed with the audio file.
        target_user: Optional Telegram @username or numeric user ID override. Defaults to TELEGRAM_TARGET_USER.
        voice_note: If True, sends as a Telegram voice note bubble (recommended for OGG/Opus clips).
        title: Optional track title shown in Telegram's audio player (defaults to filename stem).
        performer: Optional artist/performer label shown in Telegram's audio player.
        wait_for_reply_seconds: Optional seconds to wait for a text or voice-note reply (0 = fire and forget).
    """
    base_url = await _ensure_daemon()
    timeout = max(120.0, float(wait_for_reply_seconds) + 120.0)
    payload = {
        "file_path": file_path,
        "media_type": "audio",
        "caption": caption,
        "target_user": target_user,
        "voice_note": voice_note,
        "title": title,
        "performer": performer,
        "wait_for_reply_seconds": wait_for_reply_seconds,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(f"{base_url}/media", json=payload)
        resp.raise_for_status()
        return _format_json(resp.json())


@mcp.tool()
async def get_telegram_status() -> str:
    """Check whether the Telegram caller daemon, Telegram login session, GPU TTS, and STT models are ready."""
    base_url = await _ensure_daemon()
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(f"{base_url}/health")
        resp.raise_for_status()
        return _format_json(resp.json())


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
