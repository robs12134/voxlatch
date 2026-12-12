from __future__ import annotations

import asyncio
import gc
import logging
import subprocess
import time
from pathlib import Path

import numpy as np

from .audio_utils import STT_SAMPLE_RATE, pcm16_rms, pcm16_to_float32
from .config import Settings

logger = logging.getLogger(__name__)


def _available_ram_plus_swap_mb() -> int:
    """Read Linux /proc/meminfo to estimate safe allocation headroom (MemAvailable + SwapFree)."""
    mem_avail_kb = 0
    swap_free_kb = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                elif line.startswith("SwapFree:"):
                    swap_free_kb = int(line.split()[1])
    except Exception:
        return 4096
    return (mem_avail_kb + swap_free_kb) // 1024


class LocalSTTEngine:
    """Local speech-to-text engine with GPU acceleration, OOM-safe guard, and idle unloading.

    Supports:
    - faster-whisper (default: `small` on CUDA GPU; automatically drops to low-RAM `base` CPU
      when host RAM+swap headroom is below STT_RAM_GUARD_MB so Kokoro-FastAPI is never OOM-killed)
    - parakeet (sherpa-onnx NeMo Parakeet TDT 0.6B v2 on CUDA or CPU)
    Plus local Silero VAD combined with configurable RMS threshold (VAD_THRESHOLD).
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._whisper_model = None
        self._parakeet_recognizer = None
        self._vad_config = None
        self._load_lock = asyncio.Lock()
        self._last_used_t: float = 0.0
        self._unload_task: asyncio.Task | None = None

        self.active_backend: str = "unloaded"
        self.active_device: str = "unloaded"
        self.active_model: str = "unloaded"
        self.silero_available: bool = False
        self._init_silero_vad()

    def _init_silero_vad(self) -> None:
        if not self._settings.silero_vad_path.exists():
            return
        try:
            import sherpa_onnx

            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(self._settings.silero_vad_path)
            cfg.silero_vad.threshold = 0.4
            cfg.silero_vad.min_silence_duration = 0.25
            cfg.silero_vad.min_speech_duration = 0.1
            cfg.silero_vad.window_size = 512
            cfg.sample_rate = STT_SAMPLE_RATE
            cfg.num_threads = 1
            cfg.provider = "cpu"
            self._vad_config = cfg
            self.silero_available = True
            logger.info("Configured Silero VAD from %s", self._settings.silero_vad_path)
        except Exception as exc:
            logger.warning("Silero VAD unavailable, using RMS VAD only: %s", exc)

    def _is_loaded(self) -> bool:
        return self._whisper_model is not None or self._parakeet_recognizer is not None

    async def preload(self) -> None:
        """Load the STT model (called in parallel while Telegram rings)."""
        await self._ensure_loaded()

    async def unload(self) -> None:
        async with self._load_lock:
            if not self._is_loaded():
                return
            self._whisper_model = None
            self._parakeet_recognizer = None
            self.active_backend = "unloaded"
            self.active_device = "unloaded"
            self.active_model = "unloaded"
            gc.collect()
            logger.info("Unloaded idle STT model to free RAM/VRAM")

    def _schedule_idle_unload(self) -> None:
        self._last_used_t = time.monotonic()
        idle_s = self._settings.stt_idle_unload_seconds
        if idle_s <= 0:
            return
        if self._unload_task is not None and not self._unload_task.done():
            return

        async def _watcher():
            while self._is_loaded():
                remaining = idle_s - (time.monotonic() - self._last_used_t)
                if remaining <= 0:
                    await self.unload()
                    return
                await asyncio.sleep(min(remaining + 0.5, 30.0))

        self._unload_task = asyncio.create_task(_watcher())

    async def _ensure_loaded(self) -> None:
        if self._is_loaded():
            self._schedule_idle_unload()
            return
        async with self._load_lock:
            if self._is_loaded():
                self._schedule_idle_unload()
                return
            await asyncio.to_thread(self._init_stt_sync)
            self._schedule_idle_unload()

    def _choose_device(self) -> str:
        want = self._settings.stt_provider.lower()
        if want == "cpu":
            return "cpu"
        guard_mb = self._settings.stt_ram_guard_mb
        if guard_mb > 0:
            headroom_mb = _available_ram_plus_swap_mb()
            if headroom_mb < guard_mb:
                logger.warning(
                    "Host RAM+swap headroom is %d MB (< STT_RAM_GUARD_MB=%d MB); "
                    "using low-RAM CPU STT to avoid OOM-killing Kokoro-FastAPI GPU TTS",
                    headroom_mb,
                    guard_mb,
                )
                return "cpu"
            logger.info(
                "Host RAM+swap headroom is %d MB (>= %d MB); loading STT on CUDA GPU",
                headroom_mb,
                guard_mb,
            )
        return "cuda"

    def _init_stt_sync(self) -> None:
        device = self._choose_device()
        backend = self._settings.stt_backend.lower()

        if backend == "parakeet":
            self._load_parakeet_sync(device)
            return

        # Default: faster-whisper
        try:
            self._load_whisper_sync(device)
        except Exception as exc:
            if device == "cuda":
                logger.warning(
                    "CUDA faster-whisper load failed (%s); falling back to CPU", exc
                )
                self._load_whisper_sync("cpu")
            else:
                raise

    def _load_whisper_sync(self, device: str) -> None:
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        if device == "cuda":
            model_name = self._settings.stt_whisper_model
            model = WhisperModel(
                model_name,
                device="cuda",
                compute_type="int8_float16",
            )
        else:
            model_name = self._settings.stt_whisper_cpu_fallback_model
            model = WhisperModel(
                model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
            )
        self._whisper_model = model
        self.active_backend = "faster-whisper"
        self.active_device = device
        self.active_model = model_name
        logger.info(
            "Loaded faster-whisper (%s) on %s in %.2fs",
            model_name,
            device,
            time.perf_counter() - t0,
        )

    def _load_parakeet_sync(self, device: str) -> None:
        import sherpa_onnx

        model_dir: Path = self._settings.stt_model_dir
        encoder = model_dir / "encoder.int8.onnx"
        decoder = model_dir / "decoder.int8.onnx"
        joiner = model_dir / "joiner.int8.onnx"
        tokens = model_dir / "tokens.txt"

        for p in (encoder, decoder, joiner, tokens):
            if not p.exists():
                raise FileNotFoundError(f"Missing Parakeet STT model file: {p}")

        providers = [device] if device == "cpu" else ["cuda", "cpu"]
        last_err: Exception | None = None
        for provider in providers:
            try:
                t0 = time.perf_counter()
                rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=str(encoder),
                    decoder=str(decoder),
                    joiner=str(joiner),
                    tokens=str(tokens),
                    num_threads=2,
                    model_type="nemo_transducer",
                    provider=provider,
                )
                self._parakeet_recognizer = rec
                self.active_backend = "parakeet-sherpa-onnx"
                self.active_device = provider
                self.active_model = model_dir.name
                logger.info(
                    "Loaded Parakeet TDT 0.6B v2 on %s in %.2fs",
                    provider,
                    time.perf_counter() - t0,
                )
                return
            except Exception as exc:
                last_err = exc
                logger.warning("Parakeet load on %s failed: %s", provider, exc)
        raise RuntimeError(f"Could not initialize Parakeet STT: {last_err}")

    def create_vad_detector(self, vad_threshold: int) -> "HybridVAD":
        """Create a fresh per-turn HybridVAD instance (RMS floor + Silero VAD)."""
        vad_instance = None
        if self._vad_config is not None:
            try:
                import sherpa_onnx

                vad_instance = sherpa_onnx.VoiceActivityDetector(
                    self._vad_config, buffer_size_in_seconds=30
                )
            except Exception as exc:
                logger.warning("Could not create Silero VAD instance: %s", exc)
        return HybridVAD(rms_threshold=vad_threshold, silero_vad=vad_instance)

    async def transcribe_pcm16(
        self, pcm_bytes: bytes, sample_rate: int = STT_SAMPLE_RATE
    ) -> str:
        """Transcribe raw mono s16le PCM bytes."""
        if not pcm_bytes:
            return ""
        await self._ensure_loaded()
        samples = pcm16_to_float32(pcm_bytes)
        if samples.size < int(sample_rate * 0.15):
            return ""
        text = await asyncio.to_thread(self._decode_sync, samples, sample_rate)
        self._schedule_idle_unload()
        return text

    async def transcribe_audio_file(self, audio_path: Path) -> str:
        """Decode any audio file (e.g. Telegram OGG/Opus voice note) using PyAV and transcribe."""
        await self._ensure_loaded()

        def _decode_file() -> bytes:
            import av

            resampler = av.AudioResampler(
                format="s16", layout="mono", rate=STT_SAMPLE_RATE
            )
            chunks: list[bytes] = []
            with av.open(str(audio_path), mode="r") as container:
                for frame in container.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        chunks.append(resampled.to_ndarray().tobytes())
                for resampled in resampler.resample(None):
                    chunks.append(resampled.to_ndarray().tobytes())
            return b"".join(chunks)

        pcm = await asyncio.to_thread(_decode_file)
        return await self.transcribe_pcm16(pcm, STT_SAMPLE_RATE)

    def _decode_sync(self, samples: np.ndarray, sample_rate: int) -> str:
        t0 = time.perf_counter()
        if self._whisper_model is not None:
            segs, info = self._whisper_model.transcribe(
                samples,
                beam_size=5 if self.active_device == "cuda" else 3,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
            logger.info(
                "STT (faster-whisper/%s/%s, lang=%s) %.2fs audio -> %.3fs: %r",
                self.active_model,
                self.active_device,
                getattr(info, "language", "?"),
                samples.size / sample_rate,
                time.perf_counter() - t0,
                text,
            )
            return text

        assert self._parakeet_recognizer is not None
        stream = self._parakeet_recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self._parakeet_recognizer.decode_stream(stream)
        text = stream.result.text.strip()
        logger.info(
            "STT (parakeet/%s) %.2fs audio -> %.3fs: %r",
            self.active_device,
            samples.size / sample_rate,
            time.perf_counter() - t0,
            text,
        )
        return text

    def health_info(self) -> dict[str, str | bool | int]:
        return {
            "loaded": self._is_loaded(),
            "configured_backend": self._settings.stt_backend,
            "configured_provider": self._settings.stt_provider,
            "active_backend": self.active_backend,
            "active_device": self.active_device,
            "active_model": self.active_model,
            "ram_headroom_mb": _available_ram_plus_swap_mb(),
            "ram_guard_mb": self._settings.stt_ram_guard_mb,
            "silero_vad": self.silero_available,
        }


class HybridVAD:
    """Combines configurable RMS noise floor (VAD_THRESHOLD) with Silero neural VAD.

    Raising VAD_THRESHOLD suppresses loud background noise; Silero VAD rejects
    non-speech bursts (clicks, keyboard typing, coughs) above the floor.
    """

    def __init__(self, rms_threshold: int, silero_vad=None) -> None:
        self._rms_threshold = max(1, rms_threshold)
        self._silero = silero_vad
        self._silero_buf = np.empty(0, dtype=np.float32)

    def is_speech(self, pcm16_16k: bytes) -> bool:
        rms = pcm16_rms(pcm16_16k)
        if rms < self._rms_threshold:
            if self._silero is not None:
                self._feed_silero(pcm16_16k)
            return False

        if self._silero is None:
            return True

        silero_active = self._feed_silero(pcm16_16k)
        return silero_active or (rms >= self._rms_threshold * 2.5)

    def _feed_silero(self, pcm16_16k: bytes) -> bool:
        samples = pcm16_to_float32(pcm16_16k)
        if samples.size == 0:
            return False
        self._silero_buf = np.concatenate([self._silero_buf, samples])
        window = 512
        detected = False
        while self._silero_buf.size >= window:
            chunk = self._silero_buf[:window]
            self._silero_buf = self._silero_buf[window:]
            self._silero.accept_waveform(chunk)
            if self._silero.is_speech_detected():
                detected = True
        while not self._silero.empty():
            self._silero.pop()
        return detected or self._silero.is_speech_detected()
