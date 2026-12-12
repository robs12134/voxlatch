from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> None:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return float(val.strip())


def _env_str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    return default if val is None else val.strip()


@dataclass(frozen=True)
class Settings:
    telegram_api_id: int
    telegram_api_hash: str
    telegram_phone: str
    telegram_target_user: str

    ring_timeout_seconds: int
    silence_ms: int
    no_speech_seconds: int
    max_answer_seconds: int
    vad_threshold: int
    confirm_wait_seconds: int
    text_reply_wait_seconds: int

    kokoro_api_url: str
    kokoro_model: str
    kokoro_voice: str
    kokoro_speed: float

    stt_backend: str
    stt_whisper_model: str
    stt_whisper_cpu_fallback_model: str
    stt_model_dir: Path
    stt_provider: str
    stt_ram_guard_mb: int
    stt_idle_unload_seconds: int
    silero_vad_path: Path

    data_dir: Path
    daemon_host: str
    daemon_port: int

    @property
    def session_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "caller"

    @property
    def daemon_url(self) -> str:
        return f"http://{self.daemon_host}:{self.daemon_port}"

    @classmethod
    def load(cls) -> "Settings":
        _load_env()
        legacy_dir = Path.home() / ".local/share/telegram-bot-mcp"
        default_dir = (
            legacy_dir
            if (legacy_dir / "caller.session").exists()
            else Path.home() / ".local/share/voxlatch"
        )
        data_dir = Path(_env_str("DATA_DIR", str(default_dir))).expanduser()
        return cls(
            telegram_api_id=_env_int("TELEGRAM_API_ID", 0),
            telegram_api_hash=_env_str("TELEGRAM_API_HASH", ""),
            telegram_phone=_env_str("TELEGRAM_PHONE", ""),
            telegram_target_user=_env_str("TELEGRAM_TARGET_USER", ""),
            ring_timeout_seconds=_env_int("RING_TIMEOUT_SECONDS", 30),
            silence_ms=_env_int("SILENCE_MS", 1800),
            no_speech_seconds=_env_int("NO_SPEECH_SECONDS", 15),
            max_answer_seconds=_env_int("MAX_ANSWER_SECONDS", 90),
            vad_threshold=_env_int("VAD_THRESHOLD", 500),
            confirm_wait_seconds=_env_int("CONFIRM_WAIT_SECONDS", 8),
            text_reply_wait_seconds=_env_int("TEXT_REPLY_WAIT_SECONDS", 15),
            kokoro_api_url=_env_str(
                "KOKORO_API_URL", "http://127.0.0.1:8880/v1/audio/speech"
            ),
            kokoro_model=_env_str("KOKORO_MODEL", "kokoro"),
            kokoro_voice=_env_str("KOKORO_VOICE", "af_heart"),
            kokoro_speed=_env_float("KOKORO_SPEED", 1.0),
            stt_backend=_env_str("STT_BACKEND", "faster-whisper"),
            stt_whisper_model=_env_str("STT_WHISPER_MODEL", "small"),
            stt_whisper_cpu_fallback_model=_env_str(
                "STT_WHISPER_CPU_FALLBACK_MODEL", "base"
            ),
            stt_model_dir=Path(
                _env_str(
                    "STT_MODEL_DIR",
                    str(
                        Path.home()
                        / ".paseo/models/local-speech/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
                    ),
                )
            ).expanduser(),
            stt_provider=_env_str("STT_PROVIDER", "cuda"),
            stt_ram_guard_mb=_env_int("STT_RAM_GUARD_MB", 950),
            stt_idle_unload_seconds=_env_int("STT_IDLE_UNLOAD_SECONDS", 120),
            silero_vad_path=Path(
                _env_str(
                    "SILERO_VAD_PATH",
                    str(
                        Path.home()
                        / ".paseo/models/local-speech/silero-vad/silero_vad.onnx"
                    ),
                )
            ).expanduser(),
            data_dir=data_dir,
            daemon_host=_env_str("DAEMON_HOST", "127.0.0.1"),
            daemon_port=_env_int("DAEMON_PORT", 8765),
        )
