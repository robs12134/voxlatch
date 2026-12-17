<p align="center">
  <img src="assets/banner.jpg" alt="VoxLatch: Local GPU Voice-Call MCP for Autonomous AI Agents" width="100%" />
</p>

<p align="center">
  <strong>Let your autonomous coding agents ring your phone directly on Telegram, speak their question using local GPU neural TTS, transcribe your spoken answer on local GPU, confirm it with you, and resume work with zero cloud speech APIs or telephony bills.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/Protocol-MCP%20Stdio-6366f1?style=flat-square" alt="MCP Stdio" />
  <img src="https://img.shields.io/badge/Speech-100%25%20Local%20CUDA%20GPU-10b981?style=flat-square&logo=nvidia&logoColor=white" alt="100% Local CUDA GPU" />
  <img src="https://img.shields.io/badge/Transport-Telegram%20P2P%20WebRTC%20(SRTP)-06b6d4?style=flat-square&logo=telegram&logoColor=white" alt="Telegram P2P WebRTC" />
  <img src="https://img.shields.io/badge/Telephony%20Cost-%240.00%20%2F%20min-22c55e?style=flat-square" alt="$0.00 per minute" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square" alt="MIT License" /></a>
</p>

## Why VoxLatch

Long-running agents in Paseo, Claude Code, Codex, OpenCode, Cursor, or Antigravity eventually hit decisions they should not guess on: production deploys, schema migrations, ambiguous product requirements, or unexpected test failures while you are away from your desk. Chat messages are easy to miss. Traditional phone-call MCPs require paid Twilio or Vapi accounts, per-minute cloud voice charges, SIM verification, and public webhook tunnels (`ngrok`).

**VoxLatch** turns a secondary Telegram account into a private, zero-cost voice line for all of your local agents. Speech synthesis (`Kokoro-FastAPI`) and speech recognition (`faster-whisper` or `NeMo Parakeet TDT` + `Silero VAD`) run locally on your own NVIDIA GPU, and audio travels directly over Telegram's end-to-end encrypted 1-on-1 P2P WebRTC voice call.

| Capability | Twilio / Vapi Voice MCPs | Text-Only Telegram Bot MCPs | **VoxLatch** |
| :--- | :---: | :---: | :---: |
| Real ringing phone call that wakes your phone | Yes | No | **Yes (1-on-1 Telegram VoIP)** |
| Per-minute telephony & carrier cost | $0.05 to $0.20 / min | $0.00 | **$0.00 forever** |
| TTS + STT API cost | OpenAI / ElevenLabs / Deepgram | N/A | **$0.00 (100% local CUDA GPU)** |
| Public webhook / `ngrok` tunnel required | Yes | Often | **None (outbound MTProto + P2P)** |
| Audio privacy | Routed via 3+ cloud vendors | Text on Telegram | **Local GPU + E2EE P2P SRTP** |
| Runs on a 4 GB VRAM laptop GPU | Cloud only | N/A | **Yes (~1.5 GB total VRAM)** |
| Multi-agent call queue across concurrent sessions | Manual | Manual | **Shared local daemon lock** |
| Missed-call fallback (text + voice-note transcription) | SMS extra cost | Text only | **Built in (text + GPU voice note)** |

## What we cracked: real-time Telegram P2P WebRTC audio

Getting live, bidirectional speech over programmatic Telegram 1-on-1 P2P calls is notoriously tricky. Most attempts fail with silent WebRTC streams, choppy half-speed or double-speed audio, or Linux OOM kills when running TTS and STT together on consumer hardware.

<p align="center">
  <img src="assets/audio-pipeline.jpg" alt="Cracking Real-Time Telegram P2P WebRTC Audio: 20ms Drop vs VoxLatch 10ms Locked Pacer" width="100%" />
</p>

Here are the five specific engineering problems we hit during live call testing and how VoxLatch solves them:

### 1. The 10 ms `AudioSink` truncation trap (why 20 ms VoIP chunks drop 50% of speech)
Standard VoIP pipelines slice 48 kHz mono 16-bit PCM into 20 ms (`1920`-byte) chunks. Inside `ntgcalls`, however, `AudioStreamer::send_data()` ignores the caller's byte length and reads strictly `frame_size()`, which is **10 ms (`480` samples = `960` bytes at 48 kHz mono `s16le`)** per `send_frame()` call. Pushing 1920 bytes every 20 ms silently discards every second 10 ms slice, turning speech into fast, garbled fragments. VoxLatch enforces exact `960`-byte frame boundaries paced on a drift-corrected 10 ms monotonic clock.

### 2. Pre-call GPU synthesis and `-2 dBFS` peak normalization
Streaming TTS chunks over HTTP after the callee taps "Accept" introduces resampler startup latency right as mobile OSes switch audio routing to the earpiece or Bluetooth headset, clipping the opening words. VoxLatch pre-synthesizes the full prompt on GPU *before* placing the call (~0.34 s for 10.3 s of speech), upsamples 24 kHz PCM to 48 kHz via stateful `libswresample` (`PyAV`), normalizes peak amplitude to `26000` (`-2 dBFS`) for clear mobile speaker volume, aligns the buffer to a multiple of `960` bytes, and feeds `500 ms` of clean silence frames immediately on connect before playing speech.

### 3. WebRTC network-thread channel race, `.reflector` ICE resolution, and `Format.PCM`
In live tests across Wi-Fi and mobile CGNAT networks, earlier `ntgcalls` releases failed in two distinct ways:
- `ntgcalls 2.1.x` failed DNS resolution on Telegram's `reflector-*.reflector` TURN candidates and aborted (`SIGABRT`) whenever remote signaling packets arrived prior to `connect_p2p()`.
- `ntgcalls 3.0.7` toggled `audio_channel_->set_enabled()` off WebRTC's real-time `network_thread`, causing a bimodal race where ICE, DTLS, and SCTP DataChannels all succeeded (`MediaState` exchanged with 6 ms RTT), yet SRTP audio stayed dead in one or both directions.
- `ntgcalls 4.0.0b7` + `py-tgcalls 4.0.0b6` resolves the network-thread race, adds `AudioQuality.VOICE` (`48000 Hz`, `1` channel Opus VoIP profile), and introduces container passthrough where raw `AudioDescription` requires explicit `Format.PCM` framing.

### 4. Capture timestamp epoch mismatch and continuous SRTP keepalive
Passing Python's relative `time.monotonic() * 1000` into WebRTC's `absolute_capture_timestamp_ms` (`Frame.Info(capture_time=...)`) mismatches WebRTC's internal clock epoch and stalls remote jitter-buffer playout. Leaving `capture_time=0` allows `ntgcalls` and WebRTC to stamp RTP timing natively. Between spoken prompts, VoxLatch's `_audio_pump` continuously transmits `SILENCE_FRAME_48K` (`960` zero bytes) every 10 ms so outbound SRTP and Transport-Wide Congestion Control (TWCC) stay warm while listening for your answer.

### 5. Dual-CUDA OOM guard on 4 GB VRAM / 7 GB RAM laptops
Running `Kokoro-FastAPI` (~1046 MiB VRAM) and `faster-whisper` (`small`, `int8_float16`, ~440 MiB VRAM) simultaneously uses only **1.5 GiB of VRAM**, easily fitting on an RTX 3050 4 GB laptop GPU. However, initializing a second CUDA context allocates ~750 MiB of host RAM. On a 7–8 GB RAM laptop with heavy browser tabs open, loading CUDA STT without checking host memory can trigger the Linux OOM killer against the TTS server. Before loading STT, VoxLatch reads `/proc/meminfo` (`MemAvailable + SwapFree`):
- When headroom is `>= STT_RAM_GUARD_MB` (default `950 MB`), STT loads on **NVIDIA CUDA GPU** while the phone is ringing (~1.5 s load, ~0.6 s transcription).
- When host RAM is tight, it transparently drops to low-RAM `int8` CPU `base` Whisper for that call so GPU TTS never crashes.
- After `STT_IDLE_UNLOAD_SECONDS` (default `120 s`), STT weights unload automatically to return VRAM and host RAM.

## Architecture

<p align="center">
  <img src="assets/architecture.jpg" alt="VoxLatch Four-Stage Local GPU Architecture" width="100%" />
</p>

### Why a shared local daemon?
Developers routinely run multiple agent processes at once (several Paseo workers, Claude Code terminals, or Cursor windows). A Telegram MTProto user session (`caller.session`) uses a local SQLite database that cannot be locked concurrently by multiple processes, and a caller account can only hold one active phone call at a time.

1. **`voxlatch-mcp` (`telegram_call_mcp.mcp_server`)**: Lightweight MCP `stdio` server spawned per agent client. If the daemon is not running yet, `voxlatch-mcp` auto-starts it in the background.
2. **`voxlatch-daemon` (`telegram_call_mcp.daemon` on `127.0.0.1:8765`)**: Owns the single persistent Telethon + `PyTgCalls` connection and serializes concurrent `/call` requests with an async lock so agents wait their turn cleanly instead of colliding.

### End-to-end call lifecycle
1. **Pre-synthesis**: Agent invokes `call_user(question, context)`. VoxLatch cleans markdown artifacts and synthesizes normalized 48 kHz mono PCM on your local GPU before dialing.
2. **Parallel ring + GPU warm-up**: VoxLatch initiates a 1-on-1 Telegram P2P call to `TELEGRAM_TARGET_USER` and preloads `faster-whisper` on CUDA in parallel while your phone rings.
3. **Prompt playback**: Once answered, VoxLatch attaches 16 kHz mono incoming capture, stabilizes the audio path for 0.5 s, and plays the question over the 10 ms pacer.
4. **Neural VAD capture (`HybridVAD`)**: Incoming 10 ms frames pass through both a configurable RMS noise floor (`VAD_THRESHOLD=500`) and local **Silero neural ONNX VAD**, capturing 400 ms of pre-roll and stopping automatically once you pause for `SILENCE_MS` (`1800 ms`).
5. **Read-back confirmation**: GPU Whisper transcribes your answer and reads it back: *"I heard: `<answer>`. Say no to repeat, or stay silent to send."*
   - Stay silent for `CONFIRM_WAIT_SECONDS` (`8 s`) or say *"yes"* / *"correct"* / *"send it"* to return the answer immediately.
   - Say *"no"* or *"repeat"* to record again.
   - Say *"no, actually deploy the staging branch"* to replace the transcript in place.
   - Say *"cancel"* to abort cleanly.
6. **Missed-call text & voice-note fallback**: If you miss or decline the call, VoxLatch sends the agent's question as a Telegram message and waits `TEXT_REPLY_WAIT_SECONDS` (`15 s`) for either a typed reply or a **Telegram voice note** (which it downloads and transcribes locally on your GPU).

## Measured performance (RTX 3050 4 GB Laptop GPU)

Measured on Ubuntu Linux (AMD Ryzen 7 4800H, 6.8 GiB usable system RAM, NVIDIA GeForce RTX 3050 4096 MiB Laptop GPU):

| Stage | Model / Engine | Hardware | Latency / Footprint |
| :--- | :--- | :--- | :--- |
| Pre-call TTS (10.35 s speech) | `Kokoro-82M` (`kokoro-fastapi`) | CUDA GPU | **0.34 s** (`1046 MiB` VRAM) |
| Read-back TTS (7.52 s speech) | `Kokoro-82M` (`kokoro-fastapi`) | CUDA GPU | **0.25 s** |
| Voice Activity Detection | `Silero VAD` ONNX + RMS floor | CPU (1 thread) | **< 0.2 ms / frame** |
| STT preload (hidden during ring) | `faster-whisper` (`small`, `int8_float16`) | CUDA GPU | **1.55 s** (`440 MiB` VRAM) |
| Utterance transcription (6.41 s audio) | `faster-whisper` (`small`, `int8_float16`) | CUDA GPU | **0.62 s** |
| Total dual-model GPU footprint | Kokoro TTS + Faster-Whisper STT | CUDA GPU | **1503 MiB / 4096 MiB VRAM** |

## Quickstart

### Prerequisites
1. **Two Telegram accounts**:
   - **Caller account**: A secondary Telegram account dedicated to your AI agents. Log in at [https://my.telegram.org](https://my.telegram.org) ("API development tools") to create an `api_id` and `api_hash`.
   - **Target account**: Your personal Telegram `@username` that will receive calls.
   - *(Tip: Send one regular message from your personal account to the caller account first so Telegram permits P2P calls without contact restrictions.)*
2. **Local GPU TTS server (`Kokoro-FastAPI`)** running on `http://127.0.0.1:8880` (for example via [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) on CUDA). If `Kokoro-FastAPI` is offline, VoxLatch falls back automatically to `espeak-ng` if installed.
3. **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

### 1. Clone & install

```bash
git clone https://github.com/robs12134/voxlatch.git
cd voxlatch

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Optional on Linux if system CUDA 12 runtime libraries are not installed globally:
uv pip install --python .venv/bin/python "nvidia-cuda-runtime-cu12>=12.8" "nvidia-cublas-cu12" "nvidia-cudnn-cu12"
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Edit `.env` with your caller account's API credentials and your personal `@username`:

```dotenv
TELEGRAM_API_ID=12345678
TELEGRAM_API_HASH=your_32_char_api_hash_from_my_telegram_org
TELEGRAM_PHONE=+15551234567
TELEGRAM_TARGET_USER=@your_main_username
```

### 3. Authenticate the caller Telegram account (one-time)

Interactive terminal login:

```bash
.venv/bin/voxlatch-auth
```

Or non-interactive two-step login (convenient over SSH or inside an agent terminal):

```bash
# Step 1: Request login code
.venv/bin/voxlatch-auth --send-code --phone +15551234567

# Step 2: Verify OTP (add --password <2FA_PASS> if Two-Step Verification is enabled)
.venv/bin/voxlatch-auth --verify-code 12345

# Verify saved session
.venv/bin/voxlatch-auth --status
```

The authenticated MTProto session is stored outside the repository at `~/.local/share/voxlatch/caller.session`.

### 4. Register with your MCP agents

Run the installer to add `voxlatch` to existing Claude Code (`~/.claude.json`), Cursor (`~/.cursor/mcp.json`), or Antigravity (`~/.gemini/config/mcp_config.json`) configs:

```bash
.venv/bin/python install.py
```

Or add it manually to any MCP client:

#### Claude Code / Cursor / Antigravity / Windsurf (`mcpServers` JSON)

```json
{
  "mcpServers": {
    "voxlatch": {
      "command": "/absolute/path/to/voxlatch/.venv/bin/python",
      "args": ["-m", "telegram_call_mcp.mcp_server"]
    }
  }
}
```

#### OpenAI Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.voxlatch]
command = "/absolute/path/to/voxlatch/.venv/bin/python"
args = ["-m", "telegram_call_mcp.mcp_server"]
```

#### OpenCode (`~/.config/opencode/opencode.json`)

```json
{
  "mcp": {
    "voxlatch": {
      "type": "local",
      "command": [
        "/absolute/path/to/voxlatch/.venv/bin/python",
        "-m",
        "telegram_call_mcp.mcp_server"
      ],
      "enabled": true
    }
  }
}
```

### Optional: Run the shared daemon as a `systemd` user service

`voxlatch-mcp` auto-spawns the shared daemon on demand, or you can keep it warm permanently via `systemd`:

```ini
# ~/.config/systemd/user/voxlatch.service
[Unit]
Description=VoxLatch Shared Local GPU Telegram Voice-Call Daemon
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/absolute/path/to/voxlatch
ExecStart=/bin/bash /absolute/path/to/voxlatch/scripts/run-daemon.sh
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user enable --now voxlatch.service
curl -s http://127.0.0.1:8765/health | python3 -m json.tool
```

## MCP tools reference

### `call_user`
Places a live 1-on-1 Telegram voice call, speaks `context` + `question` via local GPU TTS, captures and transcribes the spoken reply, optionally reads it back for confirmation, and falls back to Telegram messaging if unanswered.

| Parameter | Type | Default | Description |
| :--- | :--- | :---: | :--- |
| `question` | `string` | *(required)* | Natural-language question to speak over the phone call. |
| `context` | `string` | `""` | Short 1-sentence prefix spoken before the question (e.g. project or task name). |
| `target_user` | `string` | `TELEGRAM_TARGET_USER` | Override `@username` or numeric Telegram user ID to call. |
| `wait_for_answer` | `bool` | `true` | Set `false` for one-way voice alerts that hang up after speaking. |
| `confirm_answer` | `bool` | `true` | Read back the transcript and wait `CONFIRM_WAIT_SECONDS` for confirmation. |
| `fallback_to_text` | `bool` | `true` | Send a Telegram message and wait for a text/voice-note reply if missed. |
| `ring_timeout_seconds` | `int \| null` | `30` | Seconds to ring before treating the call as missed. |
| `max_answer_seconds` | `int \| null` | `90` | Maximum duration of a single spoken answer. |

Example JSON response returned to the agent:

```json
{
  "status": "answered",
  "answer": "Deploy the staging branch first and run the payment smoke suite.",
  "source": "voice_call",
  "call_outcome": "connected",
  "target_user": "@your_main_username",
  "duration_seconds": 34.8,
  "attempts": 1,
  "text_fallback_sent": false,
  "error": ""
}
```

### `send_telegram_message`
Sends a Telegram text message from the caller account (ideal for URLs, diffs, or non-urgent updates) and optionally waits `wait_for_reply_seconds` for a text or voice-note response.

### `send_telegram_video`
Sends a local video file (`MP4`, `MOV`, `MKV`, `WebM`, etc.) to the target user on Telegram. Automatically probes duration and resolution via `PyAV` (`DocumentAttributeVideo`, `supports_streaming=true`) so Telegram renders an inline streamable video player (or circular video note with `video_note=true`), with optional `caption` and `wait_for_reply_seconds`.

### `send_telegram_audio`
Sends a local audio file (`MP3`, `WAV`, `OGG`, `M4A`, `FLAC`, etc.) or Telegram voice note (`voice_note=true`) to the target user. Automatically probes duration via `PyAV` (`DocumentAttributeAudio`) and supports optional `caption`, `title`, `performer`, and `wait_for_reply_seconds`.

### `get_telegram_status`
Returns the health of the local daemon, MTProto authorization state, GPU TTS reachability, active STT device (`cuda` / `cpu` / `unloaded`), host RAM headroom, and Silero VAD availability.

## Configuration reference (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TELEGRAM_API_ID` | *(required)* | Integer API ID from `my.telegram.org` for the caller account. |
| `TELEGRAM_API_HASH` | *(required)* | 32-character API hash from `my.telegram.org`. |
| `TELEGRAM_PHONE` | `""` | Caller account phone number in international format (`+1555...`). |
| `TELEGRAM_TARGET_USER` | *(required)* | Your personal Telegram `@username` or numeric user ID to call. |
| `RING_TIMEOUT_SECONDS` | `30` | Ring timeout before missed-call handling. |
| `SILENCE_MS` | `1800` | Trailing silence duration (ms) that ends answer recording. |
| `NO_SPEECH_SECONDS` | `15` | Hang-up timeout if no speech is detected after the prompt finishes. |
| `MAX_ANSWER_SECONDS` | `90` | Hard cap on spoken answer duration per turn. |
| `VAD_THRESHOLD` | `500` | Int16 RMS noise floor (`0..32768`); raise in noisy environments. |
| `CONFIRM_WAIT_SECONDS` | `8` | Seconds of silence after read-back treated as confirmation (`0` skips read-back). |
| `TEXT_REPLY_WAIT_SECONDS` | `15` | Seconds to wait for a text/voice-note reply after a missed call. |
| `KOKORO_API_URL` | `http://127.0.0.1:8880/v1/audio/speech` | Local OpenAI-compatible Kokoro-FastAPI TTS endpoint. |
| `KOKORO_VOICE` | `af_heart` | Kokoro voice ID (`af_heart`, `af_bella`, `am_adam`, etc.). |
| `KOKORO_SPEED` | `1.0` | Speech synthesis playback speed multiplier. |
| `STT_BACKEND` | `faster-whisper` | `faster-whisper` or `parakeet` (`sherpa-onnx` NeMo Parakeet TDT). |
| `STT_WHISPER_MODEL` | `small` | CUDA Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3-turbo`). |
| `STT_WHISPER_CPU_FALLBACK_MODEL` | `base` | Low-RAM CPU fallback Whisper model when RAM guard triggers. |
| `STT_PROVIDER` | `cuda` | `cuda` (NVIDIA GPU) or `cpu`. |
| `STT_RAM_GUARD_MB` | `950` | Minimum `MemAvailable + SwapFree` (MB) required to allocate CUDA STT. |
| `STT_IDLE_UNLOAD_SECONDS` | `120` | Idle seconds before unloading STT model from VRAM/RAM. |
| `SILERO_VAD_PATH` | `~/.paseo/models/.../silero_vad.onnx` | Optional path to `silero_vad.onnx` for neural voice activity detection. |
| `DATA_DIR` | `~/.local/share/voxlatch` | Local directory for `caller.session` and daemon logs. |
| `DAEMON_HOST` / `DAEMON_PORT` | `127.0.0.1` / `8765` | Loopback bind address and port for the shared call daemon. |

## Local WebRTC loopback testing (no Telegram account needed)

You can verify 10 ms PCM framing, `libswresample` 24 kHz-to-48 kHz upsampling, confirmation classification, `HybridVAD`, and a real bidirectional `ntgcalls` WebRTC P2P audio call locally on your machine before placing any live Telegram call:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).
