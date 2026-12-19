"""Unit tests for hybrid language inference, semaphore, and gating."""
from __future__ import annotations

import io
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.inference import (
    EXPECTED_SR,
    Predictor,
    normalize_language_code,
    select_prediction,
)
from app.main import app


@dataclass
class _FakeEncoder:
    labels: list[str]

    def decode_ndim(self, indices: list[int]) -> list[str]:
        return [self.labels[i] for i in indices]


@dataclass
class _FakeHparams:
    label_encoder: _FakeEncoder


class _FakePrimaryModel:
    def __init__(
        self,
        label: str,
        prob: float,
        error: Exception | None = None,
        delay_sec: float = 0.0,
    ) -> None:
        self.hparams = _FakeHparams(label_encoder=_FakeEncoder(labels=[label]))
        self._prob = prob
        self._error = error
        self._delay_sec = delay_sec
        self.calls = 0
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def classify_batch(self, tensor: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self._delay_sec > 0:
                time.sleep(self._delay_sec)
            if self._error is not None:
                raise self._error
            log_probs = torch.tensor([[np.log(max(self._prob, 1e-6))]], dtype=torch.float32)
            return log_probs, None, None, None
        finally:
            with self._lock:
                self.active -= 1


class _FakeFallbackModel:
    def __init__(self, lang: str, prob: float, error: Exception | None = None) -> None:
        self._lang = lang
        self._prob = prob
        self._error = error
        self.calls = 0

    def detect_language(self, wave_arr: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._lang, self._prob, [(self._lang, self._prob)]


def test_normalize_language_code() -> None:
    assert normalize_language_code("hi: Hindi") == "hi"
    assert normalize_language_code("en: English") == "en"
    assert normalize_language_code("iw: Hebrew") == "he"
    assert normalize_language_code("jw: Javanese") == "jv"
    assert normalize_language_code("TA") == "ta"
    assert normalize_language_code("") == "unknown"


def test_select_prediction_policy() -> None:
    # 1. Primary >= 0.75: trusted immediately
    high = select_prediction(("hi", 0.98), None)
    assert high.prediction == "hi"
    assert high.confidence == 0.98

    # 2. Primary < 0.75, both agree (>= 0.50): accepted with combined mean confidence
    agree = select_prediction(("kn", 0.70), ("kn", 0.45))
    assert agree.prediction == "kn"
    assert agree.confidence == pytest.approx(0.575, abs=1e-4)

    # Weak agreement (< 0.50) rejected as unknown
    weak_agree = select_prediction(("kn", 0.40), ("kn", 0.35))
    assert weak_agree.prediction == "unknown"
    assert weak_agree.confidence == 0.0

    # 3. Disagreement with primary < 0.50 and strong fallback (>= 0.80): trust fallback
    strong_fb = select_prediction(("la", 0.427), ("en", 0.923))
    assert strong_fb.prediction == "en"
    assert strong_fb.confidence == 0.923

    # 4. Disagreement with primary >= 0.50: fallback must NOT override, returns unknown
    no_override = select_prediction(("hi", 0.72), ("ur", 0.953))
    assert no_override.prediction == "unknown"
    assert no_override.confidence == 0.0

    # 5. Disagreement with primary < 0.50 and weak fallback (< 0.80): unknown
    weak_fb = select_prediction(("la", 0.43), ("si", 0.72))
    assert weak_fb.prediction == "unknown"
    assert weak_fb.confidence == 0.0

    # 6. Primary < 0.75 and fallback unavailable (None): unknown
    no_fb = select_prediction(("hi", 0.70), None)
    assert no_fb.prediction == "unknown"
    assert no_fb.confidence == 0.0


def test_predictor_skips_fallback_when_primary_is_confident() -> None:
    primary = _FakePrimaryModel("ta: Tamil", 0.99)
    fallback = _FakeFallbackModel("ml", 0.60)
    predictor = Predictor(primary_classifier=primary, fallback_whisper=fallback)

    wave_arr = np.ones(EXPECTED_SR, dtype=np.float32) * 0.1
    result = predictor.predict(wave_arr, EXPECTED_SR)

    assert primary.calls == 1
    assert fallback.calls == 0
    assert result["language"].prediction == "ta"
    assert result["language"].confidence == pytest.approx(0.99, abs=1e-4)
    assert result["gender"].prediction == "unknown"
    assert result["age_bracket"].prediction == "unknown"


def test_predictor_agreement_and_override_boundaries() -> None:
    agree_pred = Predictor(
        primary_classifier=_FakePrimaryModel("kn: Kannada", 0.70),
        fallback_whisper=_FakeFallbackModel("kn", 0.45),
    )
    res_agree = agree_pred.predict(np.ones(EXPECTED_SR, dtype=np.float32) * 0.1, EXPECTED_SR)
    assert res_agree["language"].prediction == "kn"
    assert res_agree["language"].confidence == pytest.approx(0.575, abs=1e-4)

    override_pred = Predictor(
        primary_classifier=_FakePrimaryModel("la: Latin", 0.43),
        fallback_whisper=_FakeFallbackModel("en", 0.93),
    )
    res_override = override_pred.predict(np.ones(EXPECTED_SR, dtype=np.float32) * 0.1, EXPECTED_SR)
    assert res_override["language"].prediction == "en"
    assert res_override["language"].confidence == pytest.approx(0.93, abs=1e-4)

    # Primary >= 0.50 must not be overridden when models disagree; returns unknown
    disagree_mid = Predictor(
        primary_classifier=_FakePrimaryModel("hi: Hindi", 0.72),
        fallback_whisper=_FakeFallbackModel("ur", 0.95),
    )
    res_disagree = disagree_mid.predict(np.ones(EXPECTED_SR, dtype=np.float32) * 0.1, EXPECTED_SR)
    assert res_disagree["language"].prediction == "unknown"
    assert res_disagree["language"].confidence == 0.0


def test_predictor_handles_model_exceptions_gracefully(
    caplog: pytest.LogCaptureFixture,
) -> None:
    primary = _FakePrimaryModel("la: Latin", 0.45)
    broken_fallback = _FakeFallbackModel("en", 0.0, error=RuntimeError("ctranslate2 crash"))
    predictor = Predictor(primary_classifier=primary, fallback_whisper=broken_fallback)

    with caplog.at_level("WARNING", logger="app.inference"):
        res = predictor.predict(np.ones(EXPECTED_SR, dtype=np.float32) * 0.1, EXPECTED_SR)

    assert res["language"].prediction == "unknown"
    assert res["language"].confidence == 0.0
    assert "Fallback LID model failed" in caplog.text

    caplog.clear()
    broken_primary = _FakePrimaryModel("hi: Hindi", 0.0, error=RuntimeError("torch failure"))
    healthy_fallback = _FakeFallbackModel("en", 0.91)
    predictor2 = Predictor(primary_classifier=broken_primary, fallback_whisper=healthy_fallback)

    with caplog.at_level("WARNING", logger="app.inference"):
        res2 = predictor2.predict(np.ones(EXPECTED_SR, dtype=np.float32) * 0.1, EXPECTED_SR)

    assert res2["language"].prediction == "en"
    assert res2["language"].confidence == pytest.approx(0.91, abs=1e-4)
    assert "Primary LID model failed" in caplog.text


def test_predictor_semaphore_bounds_parallel_inference() -> None:
    primary = _FakePrimaryModel("hi: Hindi", 0.99, delay_sec=0.05)
    fallback = _FakeFallbackModel("hi", 0.99)
    predictor = Predictor(
        primary_classifier=primary,
        fallback_whisper=fallback,
        max_concurrent=2,
    )
    wave_arr = np.ones(EXPECTED_SR, dtype=np.float32) * 0.1

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda _: predictor.predict(wave_arr, EXPECTED_SR), range(5)))

    assert len(results) == 5
    assert primary.calls == 5
    assert primary.max_active <= 2


def test_predictor_handles_invalid_inputs_gracefully() -> None:
    primary = _FakePrimaryModel("hi: Hindi", 0.99)
    fallback = _FakeFallbackModel("hi", 0.99)
    predictor = Predictor(primary_classifier=primary, fallback_whisper=fallback)

    empty = np.empty(0, dtype=np.float32)
    res_empty = predictor.predict(empty, EXPECTED_SR)
    assert res_empty["language"].prediction == "unknown"
    assert res_empty["language"].confidence == 0.0

    wrong_sr = np.ones(8000, dtype=np.float32)
    res_sr = predictor.predict(wrong_sr, 8000)
    assert res_sr["language"].prediction == "unknown"
    assert primary.calls == 0


def test_analyze_gates_insufficient_audio_before_predictor() -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(EXPECTED_SR)
        wf.writeframes(np.zeros(EXPECTED_SR * 2, dtype=np.int16).tobytes())

    primary = _FakePrimaryModel("hi: Hindi", 0.99)
    fallback = _FakeFallbackModel("hi", 0.99)
    fake_predictor = Predictor(primary_classifier=primary, fallback_whisper=fallback)

    with patch("app.main.get_predictor", return_value=fake_predictor):
        client = TestClient(app)
        res = client.post(
            "/analyze",
            files={"audio": ("secret_caller_name.wav", buf.getvalue(), "audio/wav")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["audio_quality"] == "insufficient"
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert primary.calls == 0
    assert fallback.calls == 0
