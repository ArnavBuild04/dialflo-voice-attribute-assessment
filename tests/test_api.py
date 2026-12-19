"""Unit tests for HTTP UI, in-memory multipart POST /analyze, locking, and WS /ws/analyze."""
from __future__ import annotations

import io
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app.main as main_mod
from app.audio import TARGET_SR
from app.inference import Attribute
from app.main import app, get_predictor


def _make_speech_wav_bytes(speech_sec: float = 3.0, pause_sec: float = 1.0) -> bytes:
    rng = np.random.default_rng(11)
    sr = TARGET_SR
    t = np.linspace(0.0, speech_sec, int(sr * speech_sec), endpoint=False)
    voiced = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + rng.normal(
        0.0, 0.002, size=int(sr * speech_sec)
    )
    pause = rng.normal(0.0, 0.002, size=int(sr * pause_sec))
    pcm = (np.clip(np.concatenate([pause, voiced]), -1.0, 1.0) * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_webm_opus_bytes(speech_sec: float = 3.0, pause_sec: float = 1.0) -> bytes:
    wav_bytes = _make_speech_wav_bytes(speech_sec=speech_sec, pause_sec=pause_sec)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-f",
            "webm",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        timeout=5.0,
        check=True,
    )
    return proc.stdout


def test_index_serves_html_ui_with_safe_filename_and_ordered_ws_stop() -> None:
    with patch("app.main.get_predictor", return_value=object()):
        with TestClient(app) as client:
            res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "/analyze" in res.text
    assert "/ws/analyze" in res.text
    assert "liveToggle" in res.text
    assert '"upload.audio"' in res.text
    assert "file.name" not in res.text
    assert "wsSendChain" in res.text


def test_get_predictor_thread_safe_single_initialization() -> None:
    init_calls = 0

    class _SlowPredictor:
        def __init__(self) -> None:
            nonlocal init_calls
            time.sleep(0.05)
            init_calls += 1

    orig = main_mod._predictor
    main_mod._predictor = None
    try:
        with patch("app.main.Predictor", _SlowPredictor):
            with ThreadPoolExecutor(max_workers=6) as pool:
                instances = list(pool.map(lambda _: get_predictor(), range(6)))
        assert init_calls == 1
        assert len({id(obj) for obj in instances}) == 1
    finally:
        main_mod._predictor = orig


def test_analyze_success_contract_and_no_disk_spooling_over_1mb(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FakePredictor:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
            self.calls += 1
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(prediction="hi", confidence=0.985),
            }

    fake_pred = _FakePredictor()
    # > 1 MB WAV (approx 1.22 MB) would trigger Starlette's 1 MB disk spooler if UploadFile were used.
    wav_bytes = _make_speech_wav_bytes(speech_sec=34.0, pause_sec=4.0)
    assert len(wav_bytes) > 1024 * 1024
    sensitive_filename = "rahul_sharma_9876543210_call.wav"

    with patch("app.main.get_predictor", return_value=fake_pred):
        with patch.object(tempfile, "SpooledTemporaryFile", side_effect=AssertionError("disk spooling forbidden")):
            with caplog.at_level("INFO"):
                with TestClient(app) as client:
                    res = client.post(
                        "/analyze",
                        files={"audio": (sensitive_filename, wav_bytes, "audio/wav")},
                    )

    assert res.status_code == 200
    body = res.json()
    uuid.UUID(body["contact_id"])
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["language"] == {"prediction": "hi", "confidence": 0.985}
    assert body["audio_quality"] == "good"
    assert isinstance(body["processing_ms"], int) and body["processing_ms"] >= 0
    assert fake_pred.calls == 1
    assert sensitive_filename not in caplog.text
    assert "rahul_sharma" not in caplog.text


def test_analyze_missing_audio_field_returns_422_and_empty_returns_insufficient() -> None:
    with patch("app.main.get_predictor", return_value=object()):
        with TestClient(app) as client:
            res_missing = client.post("/analyze", files={"other": ("a.wav", b"123", "audio/wav")})
            res_empty = client.post("/analyze", files={"audio": ("a.wav", b"", "audio/wav")})

    assert res_missing.status_code == 422
    assert res_empty.status_code == 200
    assert res_empty.json()["audio_quality"] == "insufficient"
    assert res_empty.json()["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_oversized_short_circuits_before_load_audio(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _NeverCalledPredictor:
        def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
            raise AssertionError("Predictor should not be called for invalid uploads")

    valid_wav = _make_speech_wav_bytes()
    assert len(valid_wav) > 64

    with patch("app.main.get_predictor", return_value=_NeverCalledPredictor()):
        with patch("app.main.load_audio", side_effect=AssertionError("load_audio must not run")) as mock_load:
            with patch("app.main.MAX_AUDIO_BYTES", 64):
                with caplog.at_level("INFO"):
                    with TestClient(app) as client:
                        res_big = client.post(
                            "/analyze",
                            files={"audio": ("pii_name.wav", valid_wav, "audio/wav")},
                        )

    assert mock_load.call_count == 0
    assert res_big.status_code == 200
    body = res_big.json()
    assert body["audio_quality"] == "insufficient"
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert "exceeded" in caplog.text
    assert "pii_name" not in caplog.text


def test_ws_analyze_early_stop_on_good_high_confidence() -> None:
    class _MockPredictor:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
            self.calls += 1
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(prediction="ta", confidence=0.95),
            }

    webm_bytes = _make_webm_opus_bytes(speech_sec=3.0, pause_sec=0.5)
    split = len(webm_bytes) // 3
    fake_pred = _MockPredictor()

    with patch("app.main.get_predictor", return_value=fake_pred):
        with patch("app.main.WS_DECODE_INTERVAL_SEC", 0.0):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/analyze") as ws:
                    ws.send_bytes(webm_bytes[:split])
                    first = ws.receive_json()
                    assert first["final"] is False
                    assert first["audio_quality"] in {"insufficient", "degraded"}

                    ws.send_bytes(webm_bytes[split:])
                    second = ws.receive_json()
                    assert second["audio_quality"] == "good"
                    assert second["language"] == {"prediction": "ta", "confidence": 0.95}
                    assert second["final"] is True


def test_ws_analyze_garbage_input_keeps_buffering_until_end() -> None:
    class _NeverCalledPredictor:
        def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
            raise AssertionError("Predictor should not run on undecodable garbage")

    with patch("app.main.get_predictor", return_value=_NeverCalledPredictor()):
        with patch("app.main.WS_DECODE_INTERVAL_SEC", 0.0):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/analyze") as ws:
                    ws.send_bytes(b"corrupt-non-audio-garbage")
                    interim = ws.receive_json()
                    assert interim["audio_quality"] == "insufficient"
                    assert interim["language"] == {"prediction": "unknown", "confidence": 0.0}
                    assert interim["final"] is False

                    ws.send_text("end")
                    final_msg = ws.receive_json()
                    assert final_msg["audio_quality"] == "insufficient"
                    assert final_msg["language"] == {"prediction": "unknown", "confidence": 0.0}
                    assert final_msg["final"] is True


def test_ws_analyze_recovers_after_undecodable_first_chunk() -> None:
    class _MockPredictor:
        def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(prediction="hi", confidence=0.96),
            }

    webm_bytes = _make_webm_opus_bytes(speech_sec=3.0, pause_sec=0.5)
    with patch("app.main.get_predictor", return_value=_MockPredictor()):
        with patch("app.main.WS_DECODE_INTERVAL_SEC", 0.0):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/analyze") as ws:
                    ws.send_bytes(webm_bytes[:12])
                    first = ws.receive_json()
                    assert first["audio_quality"] == "insufficient"
                    assert first["final"] is False

                    ws.send_bytes(webm_bytes[12:])
                    second = ws.receive_json()
                    assert second["audio_quality"] == "good"
                    assert second["language"] == {"prediction": "hi", "confidence": 0.96}
                    assert second["final"] is True


def test_ws_analyze_timeout_when_client_never_sends_end() -> None:
    class _LowConfPredictor:
        def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(prediction="hi", confidence=0.72),
            }

    webm_bytes = _make_webm_opus_bytes(speech_sec=3.0, pause_sec=0.5)

    with patch("app.main.get_predictor", return_value=_LowConfPredictor()):
        with patch("app.main.WS_MAX_DURATION_SEC", 0.25):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/analyze") as ws:
                    ws.send_bytes(webm_bytes)
                    first = ws.receive_json()
                    assert first["final"] is False
                    assert first["language"]["prediction"] == "hi"

                    final_msg = ws.receive_json()
                    assert final_msg["final"] is True
                    assert final_msg["language"]["prediction"] == "hi"


def test_ws_analyze_rejects_excess_concurrent_connections() -> None:
    with patch("app.main.get_predictor", return_value=object()):
        with patch("app.main.MAX_WS_CONNECTIONS", 1):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/analyze"):
                    with pytest.raises(WebSocketDisconnect) as exc_info:
                        with client.websocket_connect("/ws/analyze") as ws2:
                            ws2.receive_json()
                    assert exc_info.value.code == 1013
