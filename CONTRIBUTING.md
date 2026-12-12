# Contributing to VoxLatch

Contributions that improve audio clarity, hardware portability, STT/TTS backends, or MCP client compatibility are welcome.

## Local development setup

```bash
git clone https://github.com/robs12134/voxlatch.git
cd voxlatch
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

## Running the local test suite

VoxLatch includes an offline test suite that verifies 10 ms PCM framing, sample-rate conversion, confirmation intent classification, `HybridVAD`, configuration safety, and a full loopback WebRTC P2P audio call between two local `ntgcalls` peers (no Telegram credentials required):

```bash
.venv/bin/pytest -v
```

## Pull request checklist

1. Keep `DAEMON_HOST` bound to `127.0.0.1` by default and never commit `.env`, `.session`, or recorded audio files.
2. Preserve 10 ms (`960`-byte at 48 kHz mono s16le) frame alignment on the outbound `ExternalMedia.AUDIO` path.
3. Verify that `STT_RAM_GUARD_MB` continues to guard dual-CUDA allocation on 4 GB VRAM / 7 GB RAM machines.
4. Add or update unit tests in `tests/` for behavioral changes.
