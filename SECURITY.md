# Security Policy

## Local-first security model

VoxLatch runs speech synthesis, voice activity detection, speech recognition, and call orchestration locally on your machine:

- **100% local audio processing:** Prompts are converted to PCM audio on your own GPU (`kokoro-fastapi` on `127.0.0.1:8880` or offline `espeak-ng` fallback), and incoming speech is transcribed locally (`faster-whisper` or `sherpa-onnx` Parakeet TDT). Spoken audio is never sent to third-party TTS or STT cloud APIs.
- **End-to-end encrypted Telegram P2P WebRTC:** Voice calls use Telegram's standard 1-on-1 MTProto Diffie-Hellman key exchange (`2048-bit` prime, verified via 4-emoji SHA-256 fingerprint) and DTLS-SRTP media encryption directly between your caller account and your phone.
- **Loopback-only daemon binding:** The shared call daemon binds exclusively to `127.0.0.1:8765` by default (`DAEMON_HOST=127.0.0.1`). Do not expose the daemon port on a public interface.
- **Isolated credentials and MTProto sessions:** `.env` credentials (`TELEGRAM_API_ID`, `TELEGRAM_API_HASH`), temporary OTP state (`.auth_state.json`, `chmod 0600`), and Telethon SQLite session files (`~/.local/share/voxlatch/caller.session`) stay outside the git working tree and are ignored by `.gitignore`.
- **Zero telemetry:** VoxLatch makes no analytics, tracking, or phone-home requests.

## Supported versions

| Version | Supported |
| :--- | :---: |
| `1.x` | Yes |

## Reporting a vulnerability

If you find a security vulnerability in VoxLatch, please do not open a public issue. Submit a private report via [GitHub Security Advisories](https://github.com/robs12134/voxlatch/security/advisories/new) with reproduction steps and impact details.
