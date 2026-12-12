from __future__ import annotations

import asyncio
import io
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from collections.abc import AsyncIterator
from pathlib import Path

import av
import httpx
import numpy as np

from .audio_utils import (
    CALL_OUT_CHANNELS,
    CALL_OUT_FRAME_BYTES,
    CALL_OUT_SAMPLE_RATE,
    StreamingPCMResampler,
    clean_text_for_speech,
    resample_pcm16_mono,
)
from .config import Settings

logger = logging.getLogger(__name__)

# Kokoro-FastAPI streams raw 24 kHz mono s16le PCM when response_format="pcm"
KOKORO_PCM_SAMPLE_RATE = 24000


class LocalTTSEngine:
    """Streams local GPU TTS audio as 48 kHz mono s16le PCM chunks.

    Primary backend: local Kokoro-FastAPI server running on NVIDIA GPU
    (http://127.0.0.1:8880/v1/audio/speech).
    Emergency fallback: espeak-ng / spd-say if Kokoro-FastAPI is unreachable.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0))
        self.active_backend: str = "kokoro-fastapi (GPU)"

    async def close(self) -> None:
        await self._http.aclose()

    async def check_health(self) -> dict[str, str | bool]:
        try:
            base = self._settings.kokoro_api_url.rsplit("/audio/speech", 1)[0]
            resp = await self._http.get(f"{base}/audio/voices", timeout=2.0)
            if resp.status_code == 200:
                self.active_backend = "kokoro-fastapi (GPU)"
                return {
                    "ok": True,
                    "backend": "kokoro-fastapi (GPU)",
                    "url": self._settings.kokoro_api_url,
                    "voice": self._settings.kokoro_voice,
                }
        except Exception as exc:
            logger.warning("Kokoro-FastAPI health check failed: %s", exc)
        has_espeak = shutil.which("espeak-ng") is not None
        return {
            "ok": has_espeak,
            "backend": "espeak-ng-fallback" if has_espeak else "kokoro-offline",
            "url": self._settings.kokoro_api_url,
        }

    async def ensure_silence_mp3(self, out_path: Path, duration_s: int = 95) -> Path:
        """Create a silent MP3 file used to keep outbound WebRTC RTP active while listening."""
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path

        def _make() -> None:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=48000:cl=stereo",
                    "-t",
                    str(duration_s),
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    str(out_path),
                ],
                check=True,
                timeout=15,
            )

        await asyncio.to_thread(_make)
        return out_path

    async def synthesize_to_mp3(
        self,
        text: str,
        out_path: Path | None = None,
        voice: str | None = None,
        speed: float | None = None,
    ) -> tuple[Path, float]:
        """Synthesize text directly to an .mp3 file via Kokoro-FastAPI (OpenAI-compatible).

        Matches the proven `MediaStream(mp3_path)` pattern in py-tgcalls.
        Returns (mp3_path, duration_seconds).
        """
        speech_text = clean_text_for_speech(text)[:4000]
        if out_path is None:
            fd, raw_path = tempfile.mkstemp(suffix=".mp3", prefix="tg_tts_")
            os.close(fd)
            out_path = Path(raw_path)

        if not speech_text:
            out_path.write_bytes(b"")
            return out_path, 0.0

        use_voice = voice or self._settings.kokoro_voice
        use_speed = speed or self._settings.kokoro_speed
        payload = {
            "model": self._settings.kokoro_model,
            "input": speech_text,
            "voice": use_voice,
            "response_format": "mp3",
            "speed": use_speed,
        }

        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                async with self._http.stream(
                    "POST", self._settings.kokoro_api_url, json=payload
                ) as resp:
                    resp.raise_for_status()
                    with open(out_path, "wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=16384):
                            if chunk:
                                fh.write(chunk)
                if out_path.stat().st_size > 0:
                    self.active_backend = "kokoro-fastapi (GPU)"
                    dur = await asyncio.to_thread(self._probe_duration, out_path)
                    return out_path, dur
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    logger.warning(
                        "Kokoro-FastAPI MP3 TTS attempt 1 failed (%s); retrying in 1.5s",
                        exc,
                    )
                    await asyncio.sleep(1.5)

        logger.error(
            "Kokoro-FastAPI MP3 TTS unavailable (%s); falling back to espeak-ng",
            last_exc,
        )
        await self._synthesize_espeak_mp3_fallback(speech_text, out_path)
        self.active_backend = "espeak-ng (fallback)"
        dur = await asyncio.to_thread(self._probe_duration, out_path)
        return out_path, dur

    @staticmethod
    def _probe_duration(path: Path) -> float:
        try:
            with av.open(str(path), mode="r") as container:
                if container.duration:
                    return float(container.duration) / 1_000_000.0
                for stream in container.streams.audio:
                    if stream.duration and stream.time_base:
                        return float(stream.duration * stream.time_base)
        except Exception:
            pass
        return 0.0

    async def _synthesize_espeak_mp3_fallback(self, text: str, out_path: Path) -> None:
        if shutil.which("espeak-ng") is None or shutil.which("ffmpeg") is None:
            return

        def _run() -> None:
            p1 = subprocess.Popen(
                ["espeak-ng", "--stdout", text],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            p2 = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    "pipe:0",
                    "-codec:a",
                    "libmp3lame",
                    "-b:a",
                    "128k",
                    str(out_path),
                ],
                stdin=p1.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            assert p1.stdout is not None
            p1.stdout.close()
            p2.wait(timeout=15)
            p1.wait(timeout=5)

        try:
            await asyncio.to_thread(_run)
        except Exception as exc:
            logger.error("Emergency espeak-ng MP3 fallback failed: %s", exc)

    async def synthesize_pcm48k(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        leading_silence_ms: int = 0,
        trailing_silence_ms: int = 250,
    ) -> tuple[bytes, float]:
        """Synthesize full text to normalized, 10ms-aligned 48 kHz mono s16le PCM.

        Returns (pcm_bytes, duration_seconds).
        """
        chunks: list[bytes] = []
        async for chunk in self.stream_pcm48k(text, voice=voice, speed=speed):
            chunks.append(chunk)
        raw = b"".join(chunks)
        if not raw:
            return b"", 0.0

        # Normalize peak amplitude to ~-2 dBFS (26000) for clear mobile phone audibility
        usable = len(raw) - (len(raw) % 2)
        arr = np.frombuffer(raw[:usable], dtype=np.int16).astype(np.float32)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 100.0:
            gain = min(3.0, 26000.0 / peak)
            arr = np.clip(np.round(arr * gain), -32768, 32767)
        normalized = arr.astype(np.int16).tobytes()

        bytes_per_ms = CALL_OUT_SAMPLE_RATE * CALL_OUT_CHANNELS * 2 // 1000
        lead = b"\x00" * (bytes_per_ms * leading_silence_ms)
        trail = b"\x00" * (bytes_per_ms * trailing_silence_ms)
        combined = lead + normalized + trail

        # Pad to exact 10ms frame boundary so ntgcalls FileReader never hits partial-frame EOF early
        rem = len(combined) % CALL_OUT_FRAME_BYTES
        if rem:
            combined += b"\x00" * (CALL_OUT_FRAME_BYTES - rem)

        duration_s = len(combined) / (CALL_OUT_SAMPLE_RATE * CALL_OUT_CHANNELS * 2)
        return combined, duration_s

    async def synthesize_to_raw_file(
        self,
        text: str,
        out_path: Path,
        voice: str | None = None,
        speed: float | None = None,
        leading_silence_ms: int = 0,
        trailing_silence_ms: int = 250,
    ) -> float:
        """Convert text to a 48 kHz mono s16le .raw file for ntgcalls MediaSource.FILE."""
        pcm, duration_s = await self.synthesize_pcm48k(
            text,
            voice=voice,
            speed=speed,
            leading_silence_ms=leading_silence_ms,
            trailing_silence_ms=trailing_silence_ms,
        )
        out_path.write_bytes(pcm)
        return duration_s

    async def stream_pcm48k(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        """Yield 48 kHz mono s16le PCM chunks for the given text."""
        speech_text = clean_text_for_speech(text)
        if not speech_text:
            return

        use_voice = voice or self._settings.kokoro_voice
        use_speed = speed or self._settings.kokoro_speed

        # Retry briefly once in case kokoro-fastapi systemd service is finishing a restart
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                yielded_any = False
                async for chunk_48k in self._stream_kokoro_fastapi(
                    speech_text, use_voice, use_speed
                ):
                    yielded_any = True
                    yield chunk_48k
                if yielded_any:
                    self.active_backend = "kokoro-fastapi (GPU)"
                    return
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    logger.warning(
                        "Kokoro-FastAPI TTS attempt 1 failed (%s); retrying in 1.5s",
                        exc,
                    )
                    await asyncio.sleep(1.5)

        logger.error(
            "Kokoro-FastAPI TTS unavailable (%s); trying emergency local fallback",
            last_exc,
        )
        pcm_48k = await self._synthesize_espeak_fallback(speech_text)
        if pcm_48k:
            self.active_backend = "espeak-ng (fallback)"
            step = 9600
            for i in range(0, len(pcm_48k), step):
                yield pcm_48k[i : i + step]

    async def _stream_kokoro_fastapi(
        self, text: str, voice: str, speed: float
    ) -> AsyncIterator[bytes]:
        payload = {
            "model": self._settings.kokoro_model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "speed": speed,
        }
        leftover = b""
        resampler = StreamingPCMResampler(KOKORO_PCM_SAMPLE_RATE, CALL_OUT_SAMPLE_RATE)
        async with self._http.stream(
            "POST", self._settings.kokoro_api_url, json=payload
        ) as resp:
            resp.raise_for_status()
            async for raw in resp.aiter_bytes(chunk_size=4096):
                if not raw:
                    continue
                buf = leftover + raw
                if len(buf) % 2 == 1:
                    leftover = buf[-1:]
                    buf = buf[:-1]
                else:
                    leftover = b""
                if buf:
                    out = resampler.process(buf)
                    if out:
                        yield out
            tail = resampler.flush()
            if tail:
                yield tail

    async def _synthesize_espeak_fallback(self, text: str) -> bytes:
        if shutil.which("espeak-ng") is None:
            return b""

        def _run() -> bytes:
            proc = subprocess.run(
                ["espeak-ng", "--stdout", text],
                capture_output=True,
                check=True,
                timeout=15,
            )
            with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
                src_rate = wf.getframerate()
                channels = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
            if channels > 1:
                import numpy as np

                arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
                raw = arr.mean(axis=1).astype(np.int16).tobytes()
            return resample_pcm16_mono(raw, src_rate, CALL_OUT_SAMPLE_RATE)

        try:
            return await asyncio.to_thread(_run)
        except Exception as exc:
            logger.error("Emergency espeak-ng fallback failed: %s", exc)
            return b""
