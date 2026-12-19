"""Unit tests for calibration (ECE) and cached policy replay in scripts/eval_fleurs.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from scripts.eval_fleurs import (
    add_additive_noise,
    apply_decision_policy,
    compute_ece,
    load_cache,
)


def test_compute_ece_perfect_and_miscalibrated() -> None:
    # 10 predictions all at conf=0.80 where 8 are right -> ECE = 0.0
    ece_zero, bins = compute_ece([0.80] * 10, [True] * 8 + [False] * 2)
    assert ece_zero == pytest.approx(0.0, abs=1e-6)
    assert bins[8]["count"] == 10
    assert bins[8]["acc"] == pytest.approx(0.8)

    # All at conf=0.95 but only 50% right -> |0.50 - 0.95| = 0.45
    ece_bad, _ = compute_ece([0.95] * 4, [True, True, False, False])
    assert ece_bad == pytest.approx(0.45, abs=1e-6)


def test_apply_decision_policy_replays_thresholds_without_reinference() -> None:
    row = {
        "config": "en_us",
        "expected": "en",
        "clip_id": "1",
        "crop_sec": 5,
        "quality": "good",
        "primary_lang": "la",
        "primary_conf": 0.40,
        "primary_ms": 30.0,
        "fallback_lang": "en",
        "fallback_conf": 0.85,
        "fallback_ms": 240.0,
    }

    # With primary_conf < 0.50 and fb_thr=0.80, fallback overrides primary
    pred1, conf1, ms1, fb1 = apply_decision_policy(row, 0.92, 0.80, 0.50)
    assert (pred1, conf1, fb1) == ("en", 0.85, True)
    assert ms1 == pytest.approx(270.0)

    # Sweeping fb_thr=0.90 turns the same cached record into "unknown"
    pred2, conf2, _, fb2 = apply_decision_policy(row, 0.92, 0.90, 0.50)
    assert (pred2, conf2, fb2) == ("unknown", 0.0, True)


def test_load_cache_reads_jsonl(tmp_path: Path) -> None:
    cache_file = tmp_path / "fleurs_base.jsonl"
    cache_file.write_text(
        '{"config":"hi_in","expected":"hi","clip_id":"7","crop_sec":5,'
        '"quality":"good","primary_lang":"hi","primary_conf":0.99,'
        '"primary_ms":28.0,"fallback_lang":"hi","fallback_conf":0.96,"fallback_ms":240.0}\n',
        encoding="utf-8",
    )
    loaded = load_cache(cache_file)
    assert ("hi_in", "7", 5) in loaded
    assert loaded[("hi_in", "7", 5)]["primary_lang"] == "hi"


def test_add_additive_noise_achieves_target_snr() -> None:
    import numpy as np

    t = np.linspace(0.0, 1.0, 16000, endpoint=False)
    clean = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    noisy = add_additive_noise(clean, snr_db=10.0, seed=123)
    noise = noisy - clean
    sig_rms = float(np.sqrt(np.mean(clean**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    measured_snr = 20.0 * np.log10(sig_rms / noise_rms)
    assert measured_snr == pytest.approx(10.0, abs=0.5)
    assert float(np.max(np.abs(noisy))) <= 1.0
