from __future__ import annotations

import av
import numpy as np

# Telegram WebRTC / ntgcalls standard (verified from ntgcalls C++ AudioSink):
# 48 kHz mono 16-bit signed LE PCM, 10 ms frames = 480 samples = 960 bytes
CALL_OUT_SAMPLE_RATE = 48000
CALL_OUT_CHANNELS = 1
FRAME_MS = 10
CALL_OUT_FRAME_SAMPLES = CALL_OUT_SAMPLE_RATE * FRAME_MS // 1000  # 480 samples
CALL_OUT_FRAME_BYTES = CALL_OUT_FRAME_SAMPLES * 2 * CALL_OUT_CHANNELS  # 960 bytes
SILENCE_FRAME_48K = b"\x00" * CALL_OUT_FRAME_BYTES

# Whisper / Silero VAD sample rate: 16 kHz mono s16le
STT_SAMPLE_RATE = 16000


class StreamingPCMResampler:
    """Stateful high-quality libswresample PCM16 mono resampler (click-free across chunks)."""

    def __init__(self, src_rate: int, dst_rate: int = CALL_OUT_SAMPLE_RATE) -> None:
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._resampler = (
            None
            if src_rate == dst_rate
            else av.AudioResampler(format="s16", layout="mono", rate=dst_rate)
        )
        self._pts = 0

    def process(self, pcm_bytes: bytes) -> bytes:
        if not pcm_bytes:
            return b""
        if self._resampler is None:
            return pcm_bytes
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable <= 0:
            return b""
        arr = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(arr, format="s16", layout="mono")
        frame.sample_rate = self.src_rate
        frame.pts = self._pts
        self._pts += arr.shape[1]
        out_chunks = [f.to_ndarray().tobytes() for f in self._resampler.resample(frame)]
        return b"".join(out_chunks)

    def flush(self) -> bytes:
        if self._resampler is None:
            return b""
        out_chunks = [f.to_ndarray().tobytes() for f in self._resampler.resample(None)]
        return b"".join(out_chunks)


def resample_pcm16_mono(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """High-quality libswresample one-shot resampler for mono s16le PCM."""
    if not pcm_bytes or src_rate == dst_rate:
        return pcm_bytes
    resampler = StreamingPCMResampler(src_rate, dst_rate)
    return resampler.process(pcm_bytes) + resampler.flush()


def mono_48k_to_mono_16k(mono_48k_bytes: bytes) -> bytes:
    """Fast 3:1 box-averaged downsample from 48 kHz mono s16le to 16 kHz mono s16le."""
    usable = len(mono_48k_bytes) - (len(mono_48k_bytes) % 6)  # 3 samples = 6 bytes
    if usable <= 0:
        return b""
    arr = np.frombuffer(mono_48k_bytes[:usable], dtype=np.int16).astype(np.float32)
    mono16 = arr.reshape(-1, 3).mean(axis=1)
    return np.clip(np.round(mono16), -32768, 32767).astype(np.int16).tobytes()


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert float32 [-1.0, 1.0] mono audio to s16le PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype(np.int16).tobytes()


def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert s16le PCM bytes to float32 [-1.0, 1.0] array."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute RMS amplitude on the int16 scale (0..32768)."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    arr = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(arr * arr)))


def clean_text_for_speech(text: str) -> str:
    """Sanitize markdown/code artifacts so TTS reads cleanly on a phone call."""
    cleaned = text.strip()
    for token in ("```", "`", "**", "__", "###", "##", "#"):
        cleaned = cleaned.replace(token, " ")
    return " ".join(cleaned.split())
