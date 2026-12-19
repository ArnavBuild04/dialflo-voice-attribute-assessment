"""End-to-end API contract and quality-flagging tests for /healthz and /analyze."""
from __future__ import annotations

import io
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.audio import TARGET_SR
from app.inference import Attribute
from app.main import app


def _make_wav_bytes(
    speech_sec: float,
    pause_sec: float,
    speech_amp: float = 0.25,
    noise_amp: float = 0.002,
) -> bytes:
    rng = np.random.default_rng(99)
    n_speech = int(speech_sec * TARGET_SR)
    n_pause = int(pause_sec * TARGET_SR)
    t = np.linspace(0.0, speech_sec, n_speech, endpoint=False)
    speech = speech_amp * np.sin(2.0 * np.pi * 220.0 * t) + rng.normal(0.0, noise_amp, size=n_speech)
    pause = rng.normal(0.0, noise_amp, size=n_pause)
    pcm = (np.clip(np.concatenate([pause, speech]), -1.0, 1.0) * 32767.0).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _StubPredictor:
    def __init__(self, prediction: str = "en", confidence: float = 0.94) -> None:
        self._prediction = prediction
        self._confidence = confidence

    def predict(self, wave_arr: np.ndarray, sr: int) -> dict[str, Attribute]:
        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": Attribute(prediction=self._prediction, confidence=self._confidence),
        }


def test_healthz() -> None:
    with patch("app.main.get_predictor", return_value=_StubPredictor()):
        with TestClient(app) as client:
            assert client.get("/healthz").json()["ok"] is True


def test_analyze_returns_contract() -> None:
    sample_path = Path("samples/sample.wav")
    wav_bytes = sample_path.read_bytes() if sample_path.exists() else _make_wav_bytes(3.0, 1.0)

    with patch("app.main.get_predictor", return_value=_StubPredictor("hi", 0.97)):
        with TestClient(app) as client:
            res = client.post(
                "/analyze",
                files={"audio": ("sample.wav", wav_bytes, "audio/wav")},
            )

    assert res.status_code == 200
    body = res.json()
    assert {"contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"} <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["language"]["prediction"] == "hi"


def test_analyze_quality_flagging_on_short_and_noisy_clips() -> None:
    short_wav = _make_wav_bytes(speech_sec=1.5, pause_sec=1.0)
    too_short_wav = _make_wav_bytes(speech_sec=0.5, pause_sec=1.0)
    noisy_wav = _make_wav_bytes(speech_sec=3.0, pause_sec=1.0, speech_amp=0.05, noise_amp=0.05)

    with patch("app.main.get_predictor", return_value=_StubPredictor("en", 0.91)):
        with TestClient(app) as client:
            res_short = client.post("/analyze", files={"audio": ("short.wav", short_wav, "audio/wav")})
            res_too_short = client.post("/analyze", files={"audio": ("tiny.wav", too_short_wav, "audio/wav")})
            res_noisy = client.post("/analyze", files={"audio": ("noisy.wav", noisy_wav, "audio/wav")})

    assert res_short.json()["audio_quality"] == "degraded"
    assert res_short.json()["language"]["prediction"] == "en"

    assert res_too_short.json()["audio_quality"] == "insufficient"
    assert res_too_short.json()["language"] == {"prediction": "unknown", "confidence": 0.0}

    assert res_noisy.json()["audio_quality"] == "insufficient"
    assert res_noisy.json()["language"] == {"prediction": "unknown", "confidence": 0.0}
