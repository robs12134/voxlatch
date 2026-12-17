# Changelog

## [Unreleased]

### Added
- `send_telegram_video` and `send_telegram_audio` MCP tools, `POST /media` daemon endpoint, and `TelegramCallEngine.send_media()` for sending local video files, circular video notes, audio files, and voice notes with captions and optional reply waiting.
- Automatic `PyAV` media metadata probing (`duration`, `width`, `height`) for native Telegram inline `DocumentAttributeVideo` and `DocumentAttributeAudio` playback.

## [1.0.0] - 2026-12-12

### Added
- Full 1-on-1 Telegram P2P WebRTC voice-call MCP server (`call_user`, `send_telegram_message`, `get_telegram_status`).
- Shared local FastAPI daemon (`127.0.0.1:8765`) serializing concurrent call requests across multiple MCP stdio agent processes.
- Pre-call local GPU speech synthesis via `Kokoro-FastAPI` (`24 kHz -> 48 kHz` libswresample upsampling, `-2 dBFS` peak normalization, 10 ms frame alignment, and offline `espeak-ng` fallback).
- Exact 10 ms (`960`-byte) continuous PCM pacer over `ntgcalls 4.0.0b7` / `py-tgcalls 4.0.0b6` (`AudioQuality.VOICE`, `Format.PCM`, `capture_time=0`) with silence keepalive between turns.
- Local GPU speech recognition (`faster-whisper` CUDA `int8_float16` and `sherpa-onnx` NeMo Parakeet TDT 0.6B v2) with `STT_RAM_GUARD_MB` OOM protection and automatic 120-second idle VRAM unloading.
- `HybridVAD` combining configurable RMS noise floor (`VAD_THRESHOLD`) with Silero neural ONNX VAD.
- Spoken read-back confirmation loop (`CONFIRM_WAIT_SECONDS`, where silence confirms, `"no"` retries, `"cancel"` aborts, and spoken corrections replace the answer in place).
- Automatic missed/declined call fallback to Telegram text message, accepting either typed text replies or Telegram voice notes (transcribed locally on GPU).
- Interactive and two-step CLI authentication (`voxlatch-auth --send-code` / `--verify-code` / `--status`) with live daemon session hot-reload.
