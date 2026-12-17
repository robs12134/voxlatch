from __future__ import annotations

import asyncio
import logging
import re
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pytgcalls import PyTgCalls, filters
from pytgcalls.exceptions import (
    CallBusy,
    CallDeclined,
    CallDiscarded,
    NotInCallError,
    TimedOutAnswer,
)
from pytgcalls.types import (
    AudioQuality,
    CallConfig,
    ChatUpdate,
    Device,
    Direction,
    ExternalMedia,
    MediaStream,
    RecordStream,
    StreamFrames,
)
from pytgcalls.types.raw import AudioParameters
from telethon import TelegramClient, events
from telethon.tl.types import DocumentAttributeAudio, DocumentAttributeVideo

from .audio_utils import (
    CALL_OUT_FRAME_BYTES,
    FRAME_MS,
    SILENCE_FRAME_48K,
    STT_SAMPLE_RATE,
    mono_48k_to_mono_16k,
    pcm16_rms,
)
from .config import Settings
from .stt import LocalSTTEngine
from .tts import LocalTTSEngine

logger = logging.getLogger(__name__)

_YES_PATTERNS = {
    "yes",
    "yeah",
    "yep",
    "yup",
    "ya",
    "yas",
    "send",
    "send it",
    "correct",
    "right",
    "thats right",
    "that is right",
    "ok",
    "okay",
    "sure",
    "good",
    "great",
    "perfect",
    "go ahead",
    "confirm",
    "confirmed",
    "sounds good",
    "looks good",
    "fine",
    "haan",
    "ha",
    "theek hai",
    "thik hai",
}
_NO_PATTERNS = {
    "no",
    "nope",
    "nah",
    "repeat",
    "retry",
    "again",
    "wrong",
    "incorrect",
    "redo",
    "try again",
    "wait",
    "change",
    "no repeat",
    "nahi",
    "nahin",
}
_CANCEL_PATTERNS = {
    "cancel",
    "abort",
    "stop",
    "nevermind",
    "never mind",
    "forget it",
    "dont send",
    "do not send",
    "hang up",
    "bye",
}


def _stereo_48k_to_mono_16k(stereo_48k_bytes: bytes) -> bytes:
    """Downmix 48 kHz interleaved stereo s16le PCM to 16 kHz mono s16le PCM."""
    import numpy as np

    usable = len(stereo_48k_bytes) - (len(stereo_48k_bytes) % 12)
    if usable <= 0:
        return b""
    arr = np.frombuffer(stereo_48k_bytes[:usable], dtype=np.int16).astype(np.float32)
    mono16 = arr.reshape(-1, 3, 2).mean(axis=(1, 2))
    return np.clip(np.round(mono16), -32768, 32767).astype(np.int16).tobytes()


def _normalize_incoming_10ms_to_16k_mono(raw_pcm: bytes) -> bytes:
    """Normalize a 10ms incoming PCM frame (16k mono=320B, 48k mono=960B, 48k stereo=1920B) to 16k mono."""
    n = len(raw_pcm)
    if n >= 1800:
        return _stereo_48k_to_mono_16k(raw_pcm)
    if n >= 900:
        return mono_48k_to_mono_16k(raw_pcm)
    return raw_pcm


def _probe_media_metadata(path: Path, media_type: str) -> dict[str, Any]:
    """Extract duration (and video dimensions) using PyAV for native Telegram playback."""
    meta: dict[str, Any] = {"duration": 0.0, "width": 0, "height": 0}
    try:
        import av

        with av.open(str(path), mode="r") as container:
            if container.duration:
                meta["duration"] = max(0.0, float(container.duration) / 1_000_000.0)
            if media_type == "video" and container.streams.video:
                vstream = container.streams.video[0]
                vctx = getattr(vstream, "codec_context", vstream)
                meta["width"] = int(getattr(vctx, "width", 0) or 0)
                meta["height"] = int(getattr(vctx, "height", 0) or 0)
                if meta["duration"] <= 0.0 and vstream.duration and vstream.time_base:
                    meta["duration"] = max(0.0, float(vstream.duration * vstream.time_base))
            elif container.streams.audio:
                astream = container.streams.audio[0]
                if meta["duration"] <= 0.0 and astream.duration and astream.time_base:
                    meta["duration"] = max(0.0, float(astream.duration * astream.time_base))
    except Exception as exc:
        logger.debug("Could not probe media metadata for %s: %s", path.name, exc)
    return meta


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return " ".join(cleaned.split())


def classify_confirmation(text: str) -> tuple[str, str]:
    """Classify user's confirmation response."""
    norm = _normalize_phrase(text)
    if not norm:
        return "confirm", ""

    words = norm.split()
    if norm in _CANCEL_PATTERNS or any(
        p in norm
        for p in ("cancel", "never mind", "nevermind", "dont send", "do not send")
    ):
        return "cancel", ""
    if norm in _NO_PATTERNS or (
        len(words) <= 3
        and words[0] in {"no", "nope", "nah", "repeat", "retry", "wrong", "again"}
    ):
        return "retry", ""
    if norm in _YES_PATTERNS or (
        len(words) <= 4
        and words[0]
        in {"yes", "yeah", "yep", "yup", "ok", "okay", "sure", "send", "correct"}
    ):
        return "confirm", ""

    if words[0] in {"no", "nope", "nah", "wait"} and len(words) > 3:
        stripped = re.sub(
            r"^(no|nope|nah|wait)[\s,]+(actually|i meant|it should be|say)?[\s,]*",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        )
        if stripped:
            return "replace", stripped

    if len(words) >= 4:
        return "replace", text.strip()

    return "retry", ""


@dataclass
class CallResult:
    status: str  # answered | delivered | no_answer | cancelled | hung_up | error
    answer: str = ""
    source: str = ""  # voice_call | telegram_text | telegram_voice_note | none
    call_outcome: str = ""  # connected | missed | rejected | busy | call_failed | hung_up
    target_user: str = ""
    duration_seconds: float = 0.0
    attempts: int = 0
    text_fallback_sent: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _ActiveCallState:
    """Per-call bidirectional audio buffers and lifecycle events."""

    def __init__(self, chat_id: int) -> None:
        self.chat_id = chat_id
        self.out_buf = bytearray()
        self.out_empty = asyncio.Event()
        self.out_empty.set()
        self.in_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1000)
        self.listening = False
        self.ended = asyncio.Event()
        self.end_reason = ""
        self._seen_in_frame = False
        self._seen_nonzero_in_frame = False
        self.total_out_frames = 0
        self.speech_out_frames = 0

    def enqueue_out(self, pcm48k: bytes) -> None:
        if pcm48k:
            self.out_buf.extend(pcm48k)
            self.out_empty.clear()

    def pop_out_frame(self) -> bytes:
        self.total_out_frames += 1
        if not self.out_buf:
            self.out_empty.set()
            return SILENCE_FRAME_48K
        self.speech_out_frames += 1
        if len(self.out_buf) >= CALL_OUT_FRAME_BYTES:
            frame = bytes(self.out_buf[:CALL_OUT_FRAME_BYTES])
            del self.out_buf[:CALL_OUT_FRAME_BYTES]
        else:
            frame = bytes(self.out_buf) + b"\x00" * (
                CALL_OUT_FRAME_BYTES - len(self.out_buf)
            )
            self.out_buf.clear()
        if not self.out_buf:
            self.out_empty.set()
        return frame

    def push_in_frame(self, pcm16_16k: bytes) -> None:
        if not self.listening or not pcm16_16k:
            return
        try:
            self.in_queue.put_nowait(pcm16_16k)
        except asyncio.QueueFull:
            try:
                self.in_queue.get_nowait()
                self.in_queue.put_nowait(pcm16_16k)
            except Exception:
                pass

    def flush_in(self) -> None:
        while not self.in_queue.empty():
            try:
                self.in_queue.get_nowait()
            except asyncio.QueueEmpty:
                break


class TelegramCallEngine:
    """Manages a single Telethon + PyTgCalls P2P session with 10ms 48kHz PCM streaming."""

    def __init__(
        self,
        settings: Settings,
        tts: LocalTTSEngine,
        stt: LocalSTTEngine,
    ) -> None:
        self.settings = settings
        self.tts = tts
        self.stt = stt
        self.client: TelegramClient | None = None
        self.call_py: PyTgCalls | None = None
        self._call_lock = asyncio.Lock()
        self._active_call: _ActiveCallState | None = None
        self._me_info: dict[str, Any] = {}
        self._started = False
        self._authorized = False
        self._last_error = ""

    @property
    def is_authorized(self) -> bool:
        return self._authorized

    @property
    def is_in_call(self) -> bool:
        return self._call_lock.locked()

    async def start(self) -> None:
        if self._started:
            return
        if not self.settings.telegram_api_id or not self.settings.telegram_api_hash:
            self._last_error = "TELEGRAM_API_ID or TELEGRAM_API_HASH not configured"
            logger.error(self._last_error)
            return

        session_file = str(self.settings.session_path)
        self.client = TelegramClient(
            session_file,
            self.settings.telegram_api_id,
            self.settings.telegram_api_hash,
        )
        await self.client.connect()

        if not await self.client.is_user_authorized():
            await self.client.disconnect()
            self.client = None
            self._authorized = False
            self._last_error = (
                "Telegram caller account is not authenticated yet. "
                "Run telegram-call-auth to log in."
            )
            logger.warning(self._last_error)
            self._started = True
            return

        me = await self.client.get_me()
        self._me_info = {
            "id": me.id,
            "username": me.username,
            "first_name": me.first_name,
            "phone": me.phone,
        }
        self._authorized = True
        self._last_error = ""

        self.call_py = PyTgCalls(self.client)
        self._register_handlers()
        await self.call_py.start()
        self._started = True
        logger.info(
            "TelegramCallEngine started as @%s (id=%s)",
            me.username or me.first_name,
            me.id,
        )

    async def reload_session(self) -> bool:
        await self.stop()
        await self.start()
        return self._authorized

    async def stop(self) -> None:
        if self._active_call is not None:
            self._active_call.ended.set()
        if self.client is not None:
            try:
                await self.client.disconnect()
            except Exception:
                pass
        self.client = None
        self.call_py = None
        self._started = False
        self._authorized = False

    def _register_handlers(self) -> None:
        assert self.call_py is not None

        @self.call_py.on_update(filters.stream_frame(Direction.INCOMING))
        async def _on_incoming_frames(_client: PyTgCalls, update: StreamFrames):
            state = self._active_call
            if state is None or update.chat_id != state.chat_id:
                return
            if update.device not in (Device.MICROPHONE, Device.SPEAKER):
                return
            for frame in update.frames:
                raw_pcm = getattr(frame, "frame", None)
                if not raw_pcm:
                    continue
                mono_16k = _normalize_incoming_10ms_to_16k_mono(raw_pcm)
                rms = pcm16_rms(mono_16k)
                if not state._seen_in_frame:
                    state._seen_in_frame = True
                    logger.info(
                        "Receiving incoming PCM frames (device=%s, raw_bytes=%d, mono16k_bytes=%d, rms=%.1f, ssrc=%s)",
                        update.device,
                        len(raw_pcm),
                        len(mono_16k),
                        rms,
                        frame.ssrc,
                    )
                if rms > 5.0 and not state._seen_nonzero_in_frame:
                    state._seen_nonzero_in_frame = True
                    logger.info(
                        "First non-zero incoming audio packet received (rms=%.1f, ssrc=%s)",
                        rms,
                        frame.ssrc,
                    )
                state.push_in_frame(mono_16k)

        @self.call_py.on_update(filters.chat_update(ChatUpdate.Status.LEFT_CALL))
        async def _on_call_ended(_client: PyTgCalls, update: ChatUpdate):
            state = self._active_call
            if state is None or update.chat_id != state.chat_id:
                return
            logger.info(
                "Active call with chat_id=%s ended remotely: %s",
                update.chat_id,
                update.status,
            )
            state.end_reason = str(update.status)
            state.ended.set()

    def status_dict(self) -> dict[str, Any]:
        return {
            "started": self._started,
            "authorized": self._authorized,
            "caller_account": self._me_info,
            "default_target_user": self.settings.telegram_target_user,
            "in_call": self.is_in_call,
            "last_error": self._last_error,
        }

    async def _resolve_target(self, target_user: str | None) -> tuple[int, str]:
        assert self.client is not None
        raw = (target_user or self.settings.telegram_target_user).strip()
        if not raw:
            raise ValueError("No target_user provided and TELEGRAM_TARGET_USER is empty")
        lookup: int | str = int(raw) if raw.lstrip("-").isdigit() else raw
        entity = await self.client.get_entity(lookup)
        label = getattr(entity, "username", None)
        display = f"@{label}" if label else str(entity.id)
        return int(entity.id), display

    async def send_text_message(
        self,
        message: str,
        target_user: str | None = None,
        wait_for_reply_seconds: int = 0,
    ) -> dict[str, Any]:
        if not self._authorized or self.client is None:
            return {
                "status": "error",
                "error": self._last_error or "Telegram client not authorized",
            }
        target_id, display = await self._resolve_target(target_user)
        sent = await self.client.send_message(target_id, message)
        if wait_for_reply_seconds <= 0:
            return {
                "status": "sent",
                "target_user": display,
                "message_id": sent.id,
            }
        reply_text, reply_source = await self._wait_for_telegram_reply(
            target_id, wait_for_reply_seconds
        )
        if reply_text:
            return {
                "status": "answered",
                "answer": reply_text,
                "source": reply_source,
                "target_user": display,
            }
        return {
            "status": "no_reply",
            "target_user": display,
            "waited_seconds": wait_for_reply_seconds,
        }

    async def send_media(
        self,
        file_path: str,
        media_type: str,
        caption: str = "",
        target_user: str | None = None,
        voice_note: bool = False,
        video_note: bool = False,
        supports_streaming: bool = True,
        title: str = "",
        performer: str = "",
        wait_for_reply_seconds: int = 0,
    ) -> dict[str, Any]:
        """Send a local video or audio file to the target Telegram user."""
        if not self._authorized or self.client is None:
            return {
                "status": "error",
                "error": self._last_error or "Telegram client not authorized",
            }
        kind = media_type.strip().lower()
        if kind not in {"video", "audio"}:
            return {
                "status": "error",
                "error": f"Unsupported media_type {media_type!r}; expected 'video' or 'audio'",
            }

        path = Path(file_path).expanduser()
        if not path.exists() or not path.is_file():
            return {
                "status": "error",
                "error": f"Media file not found: {path}",
            }

        target_id, display = await self._resolve_target(target_user)
        meta = await asyncio.to_thread(_probe_media_metadata, path, kind)
        duration = float(meta["duration"])
        attributes: list[Any] = []

        if kind == "video":
            attributes.append(
                DocumentAttributeVideo(
                    duration=duration,
                    w=int(meta["width"]),
                    h=int(meta["height"]),
                    round_message=bool(video_note),
                    supports_streaming=bool(supports_streaming and not video_note),
                )
            )
            send_kwargs: dict[str, Any] = {
                "caption": caption or None,
                "attributes": attributes,
                "video_note": bool(video_note),
                "supports_streaming": bool(supports_streaming and not video_note),
            }
        else:
            attributes.append(
                DocumentAttributeAudio(
                    duration=int(round(duration)),
                    voice=bool(voice_note),
                    title=(title.strip() or path.stem) if not voice_note else None,
                    performer=performer.strip() or None,
                )
            )
            send_kwargs = {
                "caption": caption or None,
                "attributes": attributes,
                "voice_note": bool(voice_note),
            }

        sent = await self.client.send_file(target_id, str(path), **send_kwargs)
        result: dict[str, Any] = {
            "status": "sent",
            "media_type": kind,
            "file_name": path.name,
            "file_size_bytes": path.stat().st_size,
            "duration_seconds": round(duration, 2),
            "target_user": display,
            "message_id": sent.id,
        }
        if kind == "video" and meta["width"] and meta["height"]:
            result["width"] = int(meta["width"])
            result["height"] = int(meta["height"])

        if wait_for_reply_seconds <= 0:
            return result

        reply_text, reply_source = await self._wait_for_telegram_reply(
            target_id, wait_for_reply_seconds
        )
        if reply_text:
            result.update(
                {
                    "status": "answered",
                    "answer": reply_text,
                    "source": reply_source,
                }
            )
            return result

        result.update(
            {
                "status": "no_reply",
                "waited_seconds": wait_for_reply_seconds,
            }
        )
        return result

    async def call_user(
        self,
        question: str,
        context: str = "",
        target_user: str | None = None,
        wait_for_answer: bool = True,
        confirm_answer: bool = True,
        fallback_to_text: bool = True,
        ring_timeout_seconds: int | None = None,
        max_answer_seconds: int | None = None,
        silence_ms: int | None = None,
        no_speech_seconds: int | None = None,
        confirm_wait_seconds: int | None = None,
        text_reply_wait_seconds: int | None = None,
    ) -> CallResult:
        if not self._authorized or self.client is None or self.call_py is None:
            return CallResult(
                status="error",
                error=self._last_error or "Telegram caller account is not authorized",
            )

        ring_timeout = ring_timeout_seconds or self.settings.ring_timeout_seconds
        max_answer = max_answer_seconds or self.settings.max_answer_seconds
        use_silence_ms = silence_ms or self.settings.silence_ms
        use_no_speech = no_speech_seconds or self.settings.no_speech_seconds
        use_confirm_wait = (
            self.settings.confirm_wait_seconds
            if confirm_wait_seconds is None
            else confirm_wait_seconds
        )
        use_text_wait = (
            self.settings.text_reply_wait_seconds
            if text_reply_wait_seconds is None
            else text_reply_wait_seconds
        )

        async with self._call_lock:
            t_start = time.monotonic()
            try:
                target_id, display = await self._resolve_target(target_user)
            except Exception as exc:
                return CallResult(
                    status="error", error=f"Could not resolve target user: {exc}"
                )

            # Step 1: Pre-synthesize question audio BEFORE dialing (Kokoro-FastAPI GPU)
            ctx = context.strip().rstrip(".")
            spoken_prompt = f"{ctx}. {question.strip()}" if ctx else question.strip()
            logger.info(
                "Pre-synthesizing question PCM48k before dialing: %r", spoken_prompt
            )
            question_pcm, question_dur = await self.tts.synthesize_pcm48k(
                spoken_prompt,
                leading_silence_ms=100,
                trailing_silence_ms=250,
            )
            if not question_pcm:
                return CallResult(
                    status="error",
                    error="Local TTS failed to synthesize question audio",
                )
            logger.info(
                "Question PCM48k ready (%.2fs, %d bytes, rms=%.1f, backend=%s)",
                question_dur,
                len(question_pcm),
                pcm16_rms(question_pcm),
                self.tts.active_backend,
            )

            # Preload GPU STT in the background while Telegram rings
            stt_preload_task = asyncio.create_task(self.stt.preload())
            state = _ActiveCallState(target_id)
            self._active_call = state
            pump_task: asyncio.Task[None] | None = None

            try:
                logger.info(
                    "Dialing Telegram P2P call to %s (id=%s, ring_timeout=%ss)",
                    display,
                    target_id,
                    ring_timeout,
                )
                call_outcome = await self._dial_p2p(target_id, ring_timeout)
                if call_outcome != "connected":
                    if fallback_to_text:
                        return await self._handle_text_fallback(
                            target_id=target_id,
                            display=display,
                            question=question,
                            context=context,
                            call_outcome=call_outcome,
                            wait_seconds=use_text_wait,
                            t_start=t_start,
                        )
                    return CallResult(
                        status="no_answer",
                        source="none",
                        call_outcome=call_outcome,
                        target_user=display,
                        duration_seconds=round(time.monotonic() - t_start, 2),
                    )

                # Connected! Attach 16kHz mono incoming capture & start continuous 10ms outgoing frame pacer
                await self.call_py.record(
                    target_id,
                    RecordStream(
                        audio=True,
                        audio_parameters=AudioParameters(
                            sample_rate=STT_SAMPLE_RATE,
                            channels=1,
                        ),
                    ),
                )
                pump_task = asyncio.create_task(self._audio_pump(state))

                try:
                    emojis = await self.call_py._binding.get_emojis_fingerprint(
                        target_id
                    )
                    logger.info("P2P voice call active (emojis=%s)", emojis)
                except Exception:
                    pass

                # Let recipient audio route stabilize for 0.5s with clean 10ms silence frames
                await self._sleep_or_end(state, 0.5)
                if state.ended.is_set():
                    return CallResult(
                        status="hung_up",
                        source="voice_call",
                        call_outcome="hung_up",
                        target_user=display,
                        duration_seconds=round(time.monotonic() - t_start, 2),
                    )

                # Play pre-synthesized question audio
                logger.info(
                    "Playing pre-synthesized question (%.2fs) over 10ms pacer",
                    question_dur,
                )
                await self._play_pcm(state, question_pcm)

                if state.ended.is_set():
                    return CallResult(
                        status="hung_up",
                        source="voice_call",
                        call_outcome="hung_up",
                        target_user=display,
                        duration_seconds=round(time.monotonic() - t_start, 2),
                    )

                if not wait_for_answer:
                    await self._sleep_or_end(state, 0.4)
                    return CallResult(
                        status="delivered",
                        source="voice_call",
                        call_outcome="connected",
                        target_user=display,
                        duration_seconds=round(time.monotonic() - t_start, 2),
                    )

                await stt_preload_task

                # Answer + read-back confirmation loop
                attempts = 0
                max_attempts = 3
                transcript = ""

                while attempts < max_attempts and not state.ended.is_set():
                    attempts += 1
                    pcm_answer, heard_speech = await self._listen_utterance(
                        state=state,
                        no_speech_timeout=use_no_speech,
                        silence_ms=use_silence_ms,
                        max_seconds=max_answer,
                    )

                    if not heard_speech:
                        if state.ended.is_set():
                            return CallResult(
                                status="hung_up",
                                source="voice_call",
                                call_outcome="hung_up",
                                target_user=display,
                                attempts=attempts,
                                duration_seconds=round(time.monotonic() - t_start, 2),
                            )
                        await self._speak(
                            state,
                            "I did not hear a response, hanging up now. Goodbye.",
                        )
                        if fallback_to_text and use_text_wait > 0:
                            await self._hangup_safe(target_id, pump_task)
                            pump_task = None
                            return await self._handle_text_fallback(
                                target_id=target_id,
                                display=display,
                                question=question,
                                context=context,
                                call_outcome="no_speech",
                                wait_seconds=use_text_wait,
                                t_start=t_start,
                            )
                        return CallResult(
                            status="no_answer",
                            source="voice_call",
                            call_outcome="connected",
                            target_user=display,
                            attempts=attempts,
                            duration_seconds=round(time.monotonic() - t_start, 2),
                        )

                    transcript = await self.stt.transcribe_pcm16(
                        pcm_answer, STT_SAMPLE_RATE
                    )

                    if not transcript:
                        if state.ended.is_set():
                            break
                        if attempts < max_attempts:
                            await self._speak(
                                state,
                                "Sorry, I could not understand that. Please say your answer again.",
                            )
                            continue
                        break

                    if (
                        state.ended.is_set()
                        or not confirm_answer
                        or use_confirm_wait <= 0
                    ):
                        if not state.ended.is_set():
                            await self._speak(
                                state, "Got it, sending to your agent. Goodbye."
                            )
                        return CallResult(
                            status="answered",
                            answer=transcript,
                            source="voice_call",
                            call_outcome="connected",
                            target_user=display,
                            attempts=attempts,
                            duration_seconds=round(time.monotonic() - t_start, 2),
                        )

                    confirmed, transcript, decision = await self._confirm_transcript(
                        state=state,
                        transcript=transcript,
                        confirm_wait_seconds=use_confirm_wait,
                    )
                    if decision == "cancel":
                        if not state.ended.is_set():
                            await self._speak(state, "Okay, cancelled. Goodbye.")
                        return CallResult(
                            status="cancelled",
                            source="voice_call",
                            call_outcome="connected",
                            target_user=display,
                            attempts=attempts,
                            duration_seconds=round(time.monotonic() - t_start, 2),
                        )
                    if confirmed:
                        if not state.ended.is_set():
                            await self._speak(
                                state, "Got it, sending to your agent. Goodbye."
                            )
                        return CallResult(
                            status="answered",
                            answer=transcript,
                            source="voice_call",
                            call_outcome="connected",
                            target_user=display,
                            attempts=attempts,
                            duration_seconds=round(time.monotonic() - t_start, 2),
                        )

                    if attempts < max_attempts and not state.ended.is_set():
                        await self._speak(
                            state, "Okay, go ahead and say your answer again."
                        )

                if transcript:
                    return CallResult(
                        status="answered",
                        answer=transcript,
                        source="voice_call",
                        call_outcome=(
                            "hung_up" if state.ended.is_set() else "connected"
                        ),
                        target_user=display,
                        attempts=attempts,
                        duration_seconds=round(time.monotonic() - t_start, 2),
                    )
                return CallResult(
                    status="hung_up" if state.ended.is_set() else "no_answer",
                    source="voice_call",
                    call_outcome="hung_up" if state.ended.is_set() else "connected",
                    target_user=display,
                    attempts=attempts,
                    duration_seconds=round(time.monotonic() - t_start, 2),
                )

            except Exception as exc:
                logger.exception("Unexpected error during Telegram call")
                return CallResult(
                    status="error",
                    error=str(exc),
                    duration_seconds=round(time.monotonic() - t_start, 2),
                )
            finally:
                if not stt_preload_task.done():
                    stt_preload_task.cancel()
                await self._hangup_safe(state.chat_id, pump_task)
                self._active_call = None

    async def _dial_p2p(self, target_id: int, ring_timeout: int) -> str:
        assert self.call_py is not None
        try:
            await self.call_py.play(
                target_id,
                MediaStream(
                    ExternalMedia.AUDIO,
                    audio_parameters=AudioQuality.VOICE,
                    video_flags=MediaStream.Flags.IGNORE,
                ),
                config=CallConfig(timeout=ring_timeout),
            )
            return "connected"
        except TimedOutAnswer:
            logger.info("Call to %s timed out (missed)", target_id)
            return "missed"
        except CallDeclined:
            logger.info("Call to %s was declined", target_id)
            return "rejected"
        except CallBusy:
            logger.info("Target %s is busy on another call", target_id)
            return "busy"
        except CallDiscarded:
            logger.info("Call to %s was discarded during connect", target_id)
            return "rejected"
        except Exception as exc:
            logger.warning("P2P call to %s failed: %s", target_id, exc)
            return f"call_failed: {exc}"

    async def _hangup_safe(
        self, target_id: int, pump_task: asyncio.Task[None] | None
    ) -> None:
        if pump_task is not None and not pump_task.done():
            pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass
        if self.call_py is not None:
            try:
                await self.call_py.leave_call(target_id)
            except NotInCallError:
                pass
            except Exception as exc:
                logger.debug("leave_call cleanup note: %s", exc)

    async def _audio_pump(self, state: _ActiveCallState) -> None:
        """Continuously feeds exact 10ms (960-byte) 48kHz mono s16le frames to WebRTC."""
        assert self.call_py is not None
        interval = FRAME_MS / 1000.0
        next_tick = time.monotonic()
        try:
            while not state.ended.is_set():
                frame = state.pop_out_frame()
                try:
                    await self.call_py.send_frame(
                        state.chat_id, Device.MICROPHONE, frame
                    )
                except NotInCallError:
                    state.ended.set()
                    break
                except Exception as exc:
                    logger.debug("send_frame error: %s", exc)
                    if state.ended.is_set():
                        break
                next_tick += interval
                delay = next_tick - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                elif delay < -0.2:
                    next_tick = time.monotonic()
        except asyncio.CancelledError:
            pass
        finally:
            logger.info(
                "Audio pump stopped (total_frames=%d, speech_frames=%d)",
                state.total_out_frames,
                state.speech_out_frames,
            )

    async def _play_pcm(self, state: _ActiveCallState, pcm48k: bytes) -> None:
        """Enqueue pre-synthesized 48kHz mono PCM and wait until drained + playout guard."""
        if state.ended.is_set() or not pcm48k:
            return
        state.listening = False
        state.flush_in()
        state.enqueue_out(pcm48k)

        wait_empty = asyncio.create_task(state.out_empty.wait())
        wait_ended = asyncio.create_task(state.ended.wait())
        try:
            done, pending = await asyncio.wait(
                [wait_empty, wait_ended],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
        finally:
            if not wait_empty.done():
                wait_empty.cancel()
            if not wait_ended.done():
                wait_ended.cancel()

        await self._sleep_or_end(state, 0.35)
        state.flush_in()

    async def _speak(self, state: _ActiveCallState, text: str) -> None:
        """Synthesize short turn prompt on GPU and stream over the active 10ms pacer."""
        if state.ended.is_set() or not text.strip():
            return
        pcm, dur = await self.tts.synthesize_pcm48k(
            text,
            leading_silence_ms=50,
            trailing_silence_ms=200,
        )
        if not pcm or state.ended.is_set():
            return
        logger.info("Speaking prompt (%.2fs): %r", dur, text)
        await self._play_pcm(state, pcm)

    async def _listen_utterance(
        self,
        state: _ActiveCallState,
        no_speech_timeout: float,
        silence_ms: int,
        max_seconds: float,
    ) -> tuple[bytes, bool]:
        """Record incoming 16kHz PCM until silence after speech, timeout, or hangup."""
        vad = self.stt.create_vad_detector(self.settings.vad_threshold)
        state.flush_in()
        state.listening = True

        pre_roll: deque[bytes] = deque(maxlen=40)
        recorded = bytearray()
        speech_started = False
        start_t = time.monotonic()
        speech_start_t = 0.0
        last_speech_t = 0.0
        silence_limit = silence_ms / 1000.0
        peak_rms_seen = 0.0
        frames_seen = 0

        logger.info(
            "Listening for user speech (no_speech=%ss, silence=%dms, vad_threshold=%d)",
            no_speech_timeout,
            silence_ms,
            self.settings.vad_threshold,
        )

        try:
            while not state.ended.is_set():
                now = time.monotonic()
                if not speech_started and (now - start_t) >= no_speech_timeout:
                    break
                if speech_started and (now - speech_start_t) >= max_seconds:
                    logger.info("Reached MAX_ANSWER_SECONDS=%ss", max_seconds)
                    break
                if speech_started and (now - last_speech_t) >= silence_limit:
                    logger.info(
                        "Detected %dms silence; ending utterance capture (%.2fs recorded)",
                        silence_ms,
                        len(recorded) / (STT_SAMPLE_RATE * 2),
                    )
                    break

                try:
                    chunk = await asyncio.wait_for(state.in_queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue

                frames_seen += 1
                rms = pcm16_rms(chunk)
                if rms > peak_rms_seen:
                    peak_rms_seen = rms

                is_speech = vad.is_speech(chunk)
                now = time.monotonic()

                if not speech_started:
                    pre_roll.append(chunk)
                    if is_speech:
                        speech_started = True
                        speech_start_t = now
                        last_speech_t = now
                        for pre in pre_roll:
                            recorded.extend(pre)
                        pre_roll.clear()
                        logger.info("VAD speech started (rms=%.1f)", rms)
                else:
                    recorded.extend(chunk)
                    if is_speech:
                        last_speech_t = now
        finally:
            state.listening = False
            logger.info(
                "Listen finished: frames=%d, peak_rms=%.1f, speech_started=%s, bytes=%d",
                frames_seen,
                peak_rms_seen,
                speech_started,
                len(recorded),
            )

        return bytes(recorded), speech_started

    async def _confirm_transcript(
        self,
        state: _ActiveCallState,
        transcript: str,
        confirm_wait_seconds: int,
    ) -> tuple[bool, str, str]:
        """Read back transcript and wait CONFIRM_WAIT_SECONDS (silence = send)."""
        current = transcript
        for _ in range(2):
            await self._speak(
                state,
                f"I heard: {current}. Say no to repeat, or stay silent to send.",
            )
            if state.ended.is_set():
                return True, current, "confirm"

            pcm_confirm, heard = await self._listen_utterance(
                state=state,
                no_speech_timeout=float(confirm_wait_seconds),
                silence_ms=1100,
                max_seconds=20.0,
            )
            if not heard:
                logger.info("Confirmation silence timeout -> sending transcript")
                return True, current, "confirm"

            reply_text = await self.stt.transcribe_pcm16(pcm_confirm, STT_SAMPLE_RATE)
            decision, payload = classify_confirmation(reply_text)
            logger.info(
                "Confirmation response=%r -> decision=%s", reply_text, decision
            )
            if decision == "confirm":
                return True, current, "confirm"
            if decision == "cancel":
                return False, "", "cancel"
            if decision == "retry":
                return False, "", "retry"
            if decision == "replace" and payload:
                current = payload
                continue

        return True, current, "confirm"

    async def _handle_text_fallback(
        self,
        target_id: int,
        display: str,
        question: str,
        context: str,
        call_outcome: str,
        wait_seconds: int,
        t_start: float,
    ) -> CallResult:
        assert self.client is not None
        body_parts = [f"📞 Call not answered ({call_outcome}). Your Paseo agent asks:"]
        if context.strip():
            body_parts.append(f"Context: {context.strip()}")
        body_parts.append(question.strip())
        if wait_seconds > 0:
            body_parts.append(
                f"Reply here within {wait_seconds}s (text or voice note) to answer."
            )
        msg_text = "\n\n".join(body_parts)
        await self.client.send_message(target_id, msg_text)

        if wait_seconds <= 0:
            return CallResult(
                status="no_answer",
                source="none",
                call_outcome=call_outcome,
                target_user=display,
                text_fallback_sent=True,
                duration_seconds=round(time.monotonic() - t_start, 2),
            )

        reply_text, reply_source = await self._wait_for_telegram_reply(
            target_id, wait_seconds
        )
        if reply_text:
            try:
                await self.client.send_message(
                    target_id, "✅ Got your reply — sent to your Paseo agent."
                )
            except Exception:
                pass
            return CallResult(
                status="answered",
                answer=reply_text,
                source=reply_source,
                call_outcome=call_outcome,
                target_user=display,
                text_fallback_sent=True,
                duration_seconds=round(time.monotonic() - t_start, 2),
            )

        return CallResult(
            status="no_answer",
            source="none",
            call_outcome=call_outcome,
            target_user=display,
            text_fallback_sent=True,
            duration_seconds=round(time.monotonic() - t_start, 2),
        )

    async def _wait_for_telegram_reply(
        self, target_id: int, wait_seconds: int
    ) -> tuple[str, str]:
        assert self.client is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[str, str]] = loop.create_future()

        async def _on_msg(event: events.NewMessage.Event):
            if fut.done():
                return
            msg = event.message
            if msg.voice or msg.audio:
                try:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        path = Path(tmpdir) / "voice.ogg"
                        downloaded = await msg.download_media(file=str(path))
                        if downloaded:
                            text = await self.stt.transcribe_audio_file(
                                Path(downloaded)
                            )
                            if text and not fut.done():
                                fut.set_result((text, "telegram_voice_note"))
                                return
                except Exception as exc:
                    logger.warning("Failed to transcribe fallback voice note: %s", exc)
            if msg.raw_text and msg.raw_text.strip() and not fut.done():
                fut.set_result((msg.raw_text.strip(), "telegram_text"))

        self.client.add_event_handler(
            _on_msg, events.NewMessage(chats=target_id, incoming=True)
        )
        try:
            return await asyncio.wait_for(fut, timeout=float(wait_seconds))
        except asyncio.TimeoutError:
            return "", "none"
        finally:
            self.client.remove_event_handler(_on_msg)

    @staticmethod
    async def _sleep_or_end(state: _ActiveCallState, seconds: float) -> None:
        if state.ended.is_set() or seconds <= 0:
            return
        try:
            await asyncio.wait_for(state.ended.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass
