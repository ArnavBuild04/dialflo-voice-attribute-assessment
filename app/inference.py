"""Language identification inference using VoxLingua107 + Whisper fallback.

Primary:  speechbrain/lang-id-voxlingua107-ecapa (~30 ms on 5s CPU audio).
Fallback: faster-whisper base (int8 on CPU, ~405 ms) invoked only when the
          primary model's confidence falls below PRIMARY_CONFIDENCE_THRESHOLD
          (e.g. Indian-accented English or ambiguous clips).
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.models import Attribute

logger = logging.getLogger(__name__)

PRIMARY_MODEL_ID: str = "speechbrain/lang-id-voxlingua107-ecapa"
FALLBACK_MODEL_SIZE: str = "base"
EXPECTED_SR: int = 16000
PRIMARY_CONFIDENCE_THRESHOLD: float = 0.75
FALLBACK_OVERRIDE_PRIMARY_MAX_CONF: float = 0.50
FALLBACK_OVERRIDE_THRESHOLD: float = 0.80
MIN_AGREEMENT_CONFIDENCE: float = 0.50
MAX_CONCURRENT_INFERENCES: int = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCES", "1")))
INFERENCE_CPU_THREADS: int = max(1, int(os.getenv("INFERENCE_CPU_THREADS", "2")))

_LEGACY_ISO_MAP: dict[str, str] = {
    "iw": "he",
    "jw": "jv",
    "in": "id",
}


def default_cache_dir() -> Path:
    """Return directory for caching public model weights."""
    env_dir = os.getenv("MODEL_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "voice-attribute-assessment"


def normalize_language_code(raw_label: str) -> str:
    """Normalize labels like 'hi: Hindi' or legacy 'iw' to lowercase ISO-639-1 codes."""
    if not isinstance(raw_label, str):
        return "unknown"
    code = raw_label.split(":", 1)[0].strip().lower()
    if not code:
        return "unknown"
    return _LEGACY_ISO_MAP.get(code, code)


def select_prediction(
    primary: tuple[str, float],
    fallback: tuple[str, float] | None,
    primary_threshold: float = PRIMARY_CONFIDENCE_THRESHOLD,
    fallback_override_threshold: float = FALLBACK_OVERRIDE_THRESHOLD,
    min_agreement_confidence: float = MIN_AGREEMENT_CONFIDENCE,
    fallback_override_primary_max_conf: float = FALLBACK_OVERRIDE_PRIMARY_MAX_CONF,
) -> Attribute:
    """Select final language Attribute from primary and optional fallback outputs.

    Policy:
      1. Primary >= primary_threshold (0.92): trust primary without fallback.
      2. Primary and fallback predict the same language (>= 0.50): accept agreed.
      3. Disagreement and primary < 0.50 and fallback >= 0.80: trust fallback.
      4. Otherwise (disagreement or weak/failed fallback): return 'unknown'.
    """
    primary_lang, primary_conf = primary

    if primary_lang != "unknown" and primary_conf >= primary_threshold:
        return Attribute(prediction=primary_lang, confidence=round(primary_conf, 4))

    if fallback is None:
        return Attribute(prediction="unknown", confidence=0.0)

    fallback_lang, fallback_conf = fallback

    if (
        primary_lang != "unknown"
        and primary_lang == fallback_lang
        and max(primary_conf, fallback_conf) >= min_agreement_confidence
    ):
        combined_conf = (primary_conf + fallback_conf) / 2.0
        return Attribute(
            prediction=primary_lang,
            confidence=round(combined_conf, 4),
        )

    if (
        primary_conf < fallback_override_primary_max_conf
        and fallback_lang != "unknown"
        and fallback_conf >= fallback_override_threshold
    ):
        return Attribute(prediction=fallback_lang, confidence=round(fallback_conf, 4))

    return Attribute(prediction="unknown", confidence=0.0)


def unknown_attributes() -> dict[str, Attribute]:
    """Return the default all-'unknown' attribute payload."""
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


class Predictor:
    """Load model weights once at startup and bound concurrent CPU inference."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        primary_classifier: Any = None,
        fallback_whisper: Any = None,
        primary_threshold: float = PRIMARY_CONFIDENCE_THRESHOLD,
        fallback_override_threshold: float = FALLBACK_OVERRIDE_THRESHOLD,
        min_agreement_confidence: float = MIN_AGREEMENT_CONFIDENCE,
        fallback_override_primary_max_conf: float = FALLBACK_OVERRIDE_PRIMARY_MAX_CONF,
        max_concurrent: int = MAX_CONCURRENT_INFERENCES,
    ) -> None:
        self._primary_threshold = primary_threshold
        self._fallback_override_threshold = fallback_override_threshold
        self._min_agreement_confidence = min_agreement_confidence
        self._fallback_override_primary_max_conf = fallback_override_primary_max_conf
        self._semaphore = threading.BoundedSemaphore(max(1, max_concurrent))
        root_cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()

        models_loaded_from_hub = False
        if primary_classifier is not None:
            self._primary = primary_classifier
        else:
            from speechbrain.inference.classifiers import EncoderClassifier

            torch.set_num_threads(INFERENCE_CPU_THREADS)
            self._primary = EncoderClassifier.from_hparams(
                source=PRIMARY_MODEL_ID,
                savedir=str(root_cache / "voxlingua107"),
                run_opts={"device": "cpu"},
            )
            models_loaded_from_hub = True

        if fallback_whisper is not None:
            self._fallback = fallback_whisper
        else:
            from faster_whisper import WhisperModel

            self._fallback = WhisperModel(
                FALLBACK_MODEL_SIZE,
                device="cpu",
                compute_type="int8",
                cpu_threads=INFERENCE_CPU_THREADS,
                download_root=str(root_cache / "faster_whisper"),
            )
            models_loaded_from_hub = True

        if models_loaded_from_hub:
            self._warmup()

    def _warmup(self) -> None:
        """Run one dummy forward pass so first-request latency stays predictable."""
        dummy = np.zeros(EXPECTED_SR, dtype=np.float32)
        try:
            self._predict_primary(dummy)
            self._predict_fallback(dummy)
        except Exception as exc:  # pragma: no cover - defensive startup guard
            logger.warning("Model warmup failed (%s)", type(exc).__name__)

    def _predict_primary(self, wave: np.ndarray) -> tuple[str, float]:
        tensor = torch.from_numpy(wave).unsqueeze(0)
        with torch.no_grad():
            out_prob, _, _, _ = self._primary.classify_batch(tensor)
        probs = torch.exp(out_prob).squeeze(0)
        top_val, top_idx = torch.topk(probs, k=1)
        labels = self._primary.hparams.label_encoder.decode_ndim(top_idx.tolist())
        raw_label = str(labels[0]) if labels else "unknown"
        return normalize_language_code(raw_label), float(top_val.item())

    def _predict_fallback(self, wave: np.ndarray) -> tuple[str, float]:
        lang, prob, _ = self._fallback.detect_language(wave)
        return normalize_language_code(str(lang)), float(prob)

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Predict spoken language from a 16 kHz mono float32 waveform."""
        if (
            not isinstance(wave, np.ndarray)
            or wave.ndim != 1
            or wave.size == 0
            or sr != EXPECTED_SR
            or not np.all(np.isfinite(wave))
        ):
            logger.warning("Skipping inference due to invalid waveform input")
            return unknown_attributes()

        audio = np.ascontiguousarray(wave, dtype=np.float32)

        with self._semaphore:
            try:
                primary_pred = self._predict_primary(audio)
            except Exception as exc:
                logger.warning("Primary LID model failed (%s)", type(exc).__name__)
                primary_pred = ("unknown", 0.0)

            fallback_pred: tuple[str, float] | None = None
            if primary_pred[0] == "unknown" or primary_pred[1] < self._primary_threshold:
                try:
                    fallback_pred = self._predict_fallback(audio)
                    logger.info(
                        "lid_fallback primary=%s(%.3f) fallback=%s(%.3f)",
                        primary_pred[0],
                        primary_pred[1],
                        fallback_pred[0],
                        fallback_pred[1],
                    )
                except Exception as exc:
                    logger.warning("Fallback LID model failed (%s)", type(exc).__name__)
                    fallback_pred = None
            else:
                logger.info("lid_primary=%s(%.3f)", primary_pred[0], primary_pred[1])

        language_attr = select_prediction(
            primary=primary_pred,
            fallback=fallback_pred,
            primary_threshold=self._primary_threshold,
            fallback_override_threshold=self._fallback_override_threshold,
            min_agreement_confidence=self._min_agreement_confidence,
            fallback_override_primary_max_conf=self._fallback_override_primary_max_conf,
        )

        return {
            "gender": Attribute(),
            "age_bracket": Attribute(),
            "language": language_attr,
        }
