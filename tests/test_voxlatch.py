from __future__ import annotations

import asyncio
import math
import os
import struct
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import av
import ntgcalls
import numpy as np
from telethon.tl.types import DocumentAttributeAudio, DocumentAttributeVideo

from telegram_call_mcp.audio_utils import (
    CALL_OUT_FRAME_BYTES,
    CALL_OUT_SAMPLE_RATE,
    SILENCE_FRAME_48K,
    STT_SAMPLE_RATE,
    clean_text_for_speech,
    mono_48k_to_mono_16k,
    pcm16_rms,
    resample_pcm16_mono,
)
from telegram_call_mcp.call_engine import (
    TelegramCallEngine,
    _normalize_incoming_10ms_to_16k_mono,
    _probe_media_metadata,
    classify_confirmation,
)
from telegram_call_mcp.config import Settings
from telegram_call_mcp.daemon import MediaRequest
from telegram_call_mcp.stt import HybridVAD

RFC3526_PRIME = bytes.fromhex(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74"
    "020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F1437"
    "4FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF05"
    "98DA48361C55D39A69163FA8FD24CF5F83655D23DCA3AD961C62F356208552BB"
    "9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
    "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF695581718"
    "3995497CEA956AE515D2261898FA051015728E5A8AACAA68FFFFFFFFFFFFFFFF"
)


class TestAudioFramingAndConfirmation(unittest.TestCase):
    def test_10ms_frame_constants(self) -> None:
        self.assertEqual(CALL_OUT_SAMPLE_RATE, 48000)
        self.assertEqual(CALL_OUT_FRAME_BYTES, 960)
        self.assertEqual(len(SILENCE_FRAME_48K), 960)

    def test_resample_24k_to_48k_doubles_duration_samples(self) -> None:
        t = np.arange(24000, dtype=np.float32) / 24000.0
        pcm_24k = (np.sin(2.0 * np.pi * 440.0 * t) * 14000.0).astype(np.int16).tobytes()
        pcm_48k = resample_pcm16_mono(pcm_24k, 24000, 48000)
        self.assertGreaterEqual(len(pcm_48k), 95000)
        self.assertLessEqual(len(pcm_48k), 97000)
        self.assertGreater(pcm16_rms(pcm_48k), 9000.0)

    def test_incoming_frame_normalization(self) -> None:
        frame_16k = b"\x10\x00" * 160  # 320 bytes
        frame_48k_mono = b"\x10\x00" * 480  # 960 bytes
        frame_48k_stereo = b"\x10\x00" * 960  # 1920 bytes
        self.assertEqual(len(_normalize_incoming_10ms_to_16k_mono(frame_16k)), 320)
        self.assertEqual(len(_normalize_incoming_10ms_to_16k_mono(frame_48k_mono)), 320)
        self.assertEqual(len(_normalize_incoming_10ms_to_16k_mono(frame_48k_stereo)), 320)
        self.assertEqual(len(mono_48k_to_mono_16k(frame_48k_mono)), 320)

    def test_confirmation_classifier(self) -> None:
        self.assertEqual(classify_confirmation(""), ("confirm", ""))
        self.assertEqual(classify_confirmation("Yes, go ahead!"), ("confirm", ""))
        self.assertEqual(classify_confirmation("No, repeat"), ("retry", ""))
        self.assertEqual(classify_confirmation("Cancel that"), ("cancel", ""))
        decision, payload = classify_confirmation("No, actually deploy the main branch today")
        self.assertEqual(decision, "replace")
        self.assertIn("main branch", payload)

    def test_hybrid_vad_rms_floor(self) -> None:
        vad = HybridVAD(rms_threshold=500, silero_vad=None)
        quiet = (np.ones(160, dtype=np.int16) * 50).tobytes()
        loud = (np.ones(160, dtype=np.int16) * 2000).tobytes()
        self.assertFalse(vad.is_speech(quiet))
        self.assertTrue(vad.is_speech(loud))

    def test_clean_text_for_speech(self) -> None:
        self.assertEqual(clean_text_for_speech("### **Deploy** `v1.0`"), "Deploy v1.0")


class TestLocalWebRTCLoopback(unittest.IsolatedAsyncioTestCase):
    async def test_bidirectional_10ms_pcm_p2p_call(self) -> None:
        loop = asyncio.get_running_loop()
        user_id = 42
        caller = ntgcalls.NTgCalls()
        callee = ntgcalls.NTgCalls()
        conn_caller = asyncio.Event()
        conn_callee = asyncio.Event()

        caller.on_signaling_data(
            lambda u, d: loop.call_soon_threadsafe(
                lambda b=bytes(d): asyncio.ensure_future(callee.send_signaling_data(u, b))
            )
        )
        callee.on_signaling_data(
            lambda u, d: loop.call_soon_threadsafe(
                lambda b=bytes(d): asyncio.ensure_future(caller.send_signaling_data(u, b))
            )
        )
        caller.on_connection_change(
            lambda _c, info: info.state == ntgcalls.ConnectionState.CONNECTED
            and loop.call_soon_threadsafe(conn_caller.set)
        )
        callee.on_connection_change(
            lambda _c, info: info.state == ntgcalls.ConnectionState.CONNECTED
            and loop.call_soon_threadsafe(conn_callee.set)
        )

        rx_callee = bytearray()
        rx_caller = bytearray()
        callee.on_frames(
            lambda _c, mode, _d, frames: [rx_callee.extend(bytes(f.data)) for f in frames]
            if mode == ntgcalls.StreamMode.PLAYBACK
            else None
        )
        caller.on_frames(
            lambda _c, mode, _d, frames: [rx_caller.extend(bytes(f.data)) for f in frames]
            if mode == ntgcalls.StreamMode.PLAYBACK
            else None
        )

        try:
            await caller.create_p2p_call(user_id)
            await callee.create_p2p_call(user_id)
            for peer in (caller, callee):
                await peer.set_stream_sources(
                    user_id,
                    ntgcalls.StreamMode.CAPTURE,
                    ntgcalls.MediaDescription(
                        ntgcalls.AudioDescription(
                            ntgcalls.MediaSource.EXTERNAL,
                            CALL_OUT_SAMPLE_RATE,
                            1,
                            "",
                            False,
                            format=ntgcalls.Format.PCM,
                        ),
                        None,
                        None,
                        None,
                    ),
                )
                await peer.set_stream_sources(
                    user_id,
                    ntgcalls.StreamMode.PLAYBACK,
                    ntgcalls.MediaDescription(
                        ntgcalls.AudioDescription(
                            ntgcalls.MediaSource.EXTERNAL,
                            STT_SAMPLE_RATE,
                            1,
                            "",
                            False,
                            format=ntgcalls.Format.PCM,
                        ),
                        None,
                        None,
                        None,
                    ),
                )

            dh = ntgcalls.DhConfig(3, RFC3526_PRIME, os.urandom(256))
            ga_hash = await caller.init_exchange(user_id, dh, None)
            gb = await callee.init_exchange(user_id, dh, ga_hash)
            auth = await caller.exchange_keys(user_id, gb, 0)
            await callee.exchange_keys(user_id, auth.g_a_or_b, auth.key_fingerprint)

            await callee.connect_p2p(user_id, [], ["8.0.0"], True, None)
            await caller.connect_p2p(user_id, [], ["8.0.0"], True, None)
            await asyncio.wait_for(
                asyncio.gather(conn_caller.wait(), conn_callee.wait()), timeout=5.0
            )

            tone_48k = b"".join(
                struct.pack("<h", int(14000 * math.sin(2 * math.pi * 440 * i / 48000)))
                for i in range(48000)
            )
            fd = ntgcalls.FrameData()
            for off in range(0, len(tone_48k), CALL_OUT_FRAME_BYTES):
                chunk = tone_48k[off : off + CALL_OUT_FRAME_BYTES]
                await caller.send_external_frame(
                    user_id, ntgcalls.StreamDevice.MICROPHONE, chunk, fd
                )
                await callee.send_external_frame(
                    user_id, ntgcalls.StreamDevice.MICROPHONE, chunk, fd
                )
                await asyncio.sleep(0.01)

            self.assertGreater(pcm16_rms(bytes(rx_callee[-16000:])), 3000.0)
            self.assertGreater(pcm16_rms(bytes(rx_caller[-16000:])), 3000.0)
        finally:
            for peer in (caller, callee):
                try:
                    await peer.stop(user_id)
                except Exception:
                    pass


class TestMediaSending(unittest.IsolatedAsyncioTestCase):
    def _write_test_wav(self, path: Path, seconds: float = 1.0) -> None:
        import wave

        sample_rate = 16000
        n_samples = int(sample_rate * seconds)
        t = np.arange(n_samples, dtype=np.float32) / sample_rate
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype(np.int16).tobytes()
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)

    def _write_test_mp4(self, path: Path, width: int = 160, height: int = 120, frames: int = 15) -> None:
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=15)
            vctx = getattr(stream, "codec_context", stream)
            vctx.width = width
            vctx.height = height
            vctx.pix_fmt = "yuv420p"
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 1] = 180
            for _ in range(frames):
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    def _make_engine(self) -> TelegramCallEngine:
        engine = TelegramCallEngine(Settings.load(), tts=None, stt=None)  # type: ignore[arg-type]
        engine._authorized = True
        engine.client = SimpleNamespace(
            get_entity=AsyncMock(return_value=SimpleNamespace(id=123456, username="demo_user")),
            send_file=AsyncMock(return_value=SimpleNamespace(id=999)),
        )
        return engine

    async def test_send_video_probes_metadata_and_sets_video_attribute(self) -> None:
        engine = self._make_engine()
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "clip.mp4"
            self._write_test_mp4(video_path, width=160, height=120, frames=15)

            meta = _probe_media_metadata(video_path, "video")
            self.assertEqual(meta["width"], 160)
            self.assertEqual(meta["height"], 120)
            self.assertGreater(meta["duration"], 0.5)

            res = await engine.send_media(
                file_path=str(video_path),
                media_type="video",
                caption="Build demo",
                target_user="@demo_user",
            )
            self.assertEqual(res["status"], "sent")
            self.assertEqual(res["media_type"], "video")
            self.assertEqual(res["width"], 160)
            self.assertEqual(res["height"], 120)
            self.assertEqual(res["message_id"], 999)

            _, kwargs = engine.client.send_file.await_args
            self.assertEqual(kwargs["caption"], "Build demo")
            self.assertTrue(kwargs["supports_streaming"])
            self.assertFalse(kwargs["video_note"])
            self.assertEqual(len(kwargs["attributes"]), 1)
            attr = kwargs["attributes"][0]
            self.assertIsInstance(attr, DocumentAttributeVideo)
            self.assertEqual(attr.w, 160)
            self.assertEqual(attr.h, 120)

    async def test_send_audio_and_voice_note_attributes(self) -> None:
        engine = self._make_engine()
        with tempfile.TemporaryDirectory() as tmp:
            audio_path = Path(tmp) / "summary.wav"
            self._write_test_wav(audio_path, seconds=2.0)

            res = await engine.send_media(
                file_path=str(audio_path),
                media_type="audio",
                title="Daily Summary",
                performer="VoxLatch",
                target_user="@demo_user",
            )
            self.assertEqual(res["status"], "sent")
            self.assertEqual(res["media_type"], "audio")
            self.assertGreaterEqual(res["duration_seconds"], 1.9)

            _, kwargs = engine.client.send_file.await_args
            attr = kwargs["attributes"][0]
            self.assertIsInstance(attr, DocumentAttributeAudio)
            self.assertFalse(attr.voice)
            self.assertEqual(attr.title, "Daily Summary")
            self.assertEqual(attr.performer, "VoxLatch")

            res_voice = await engine.send_media(
                file_path=str(audio_path),
                media_type="audio",
                voice_note=True,
                target_user="@demo_user",
            )
            self.assertEqual(res_voice["status"], "sent")
            _, vkwargs = engine.client.send_file.await_args
            self.assertTrue(vkwargs["voice_note"])
            self.assertTrue(vkwargs["attributes"][0].voice)

    async def test_send_media_missing_file_and_invalid_type(self) -> None:
        engine = self._make_engine()
        res_missing = await engine.send_media(
            file_path="/nonexistent/path/video.mp4",
            media_type="video",
        )
        self.assertEqual(res_missing["status"], "error")
        self.assertIn("not found", res_missing["error"].lower())

        res_bad = await engine.send_media(
            file_path="/nonexistent/path/file.bin",
            media_type="pdf",
        )
        self.assertEqual(res_bad["status"], "error")

    def test_media_request_validation(self) -> None:
        req = MediaRequest(file_path="/tmp/a.mp4", media_type="video", caption="hi")
        self.assertEqual(req.media_type, "video")
        self.assertTrue(req.supports_streaming)
        with self.assertRaises(Exception):
            MediaRequest(file_path="/tmp/a.txt", media_type="document")


if __name__ == "__main__":
    unittest.main()
