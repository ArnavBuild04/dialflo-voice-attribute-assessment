"""Unit tests for in-memory audio decoding in app/audio.py."""
from __future__ import annotations

import io
import subprocess
import wave
from unittest.mock import patch

import numpy as np
import pytest

from app.audio import (
    AudioDecodeError,
    TARGET_SR,
    assess_quality,
    assess_quality_details,
    build_ffmpeg_command,
    decode_pcm_bytes,
    estimate_noise_floor,
    load_audio,
    validate_raw_audio,
)


def _make_wav_bytes(
    duration_sec: float = 1.0,
    sr: int = 44100,
    channels: int = 2,
    freq_hz: float = 440.0,
    amplitude: float = 0.5,
) -> bytes:
    """Generate an in-memory PCM16 WAV clip without writing to disk."""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    mono = (amplitude * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype("<i2")
    if channels > 1:
        samples = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    else:
        samples = mono

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _transcode_in_memory(wav_bytes: bytes, output_format: str, codec: str) -> bytes:
    """Use ffmpeg pipes to build compressed test payloads strictly in memory."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-c:a",
            codec,
            "-f",
            output_format,
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        timeout=5.0,
        check=True,
    )
    return proc.stdout


def test_validate_raw_audio_rejects_empty_and_oversized(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="app.audio"):
        with pytest.raises(AudioDecodeError):
            validate_raw_audio(b"")
    assert "empty payload" in caplog.text

    caplog.clear()
    with caplog.at_level("WARNING", logger="app.audio"):
        with pytest.raises(AudioDecodeError):
            validate_raw_audio(b"x" * 11, max_bytes=10)
    assert "exceeds limit" in caplog.text


def test_build_ffmpeg_command_uses_stdio_pipes() -> None:
    cmd = build_ffmpeg_command(target_sr=16000, max_duration_sec=30.0)
    assert "pipe:0" in cmd
    assert "pipe:1" in cmd
    assert "-ac" in cmd and "1" in cmd
    assert "-ar" in cmd and "16000" in cmd


def test_decode_pcm_bytes_rejects_invalid_buffers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level("WARNING", logger="app.audio"):
        with pytest.raises(AudioDecodeError):
            decode_pcm_bytes(b"")
    assert "empty PCM stream" in caplog.text

    with pytest.raises(AudioDecodeError):
        decode_pcm_bytes(b"\x00\x01\x02")

    nan_pcm = np.array([0.1, np.nan, -0.2], dtype="<f4").tobytes()
    with pytest.raises(AudioDecodeError):
        decode_pcm_bytes(nan_pcm)


def test_load_audio_resamples_stereo_wav_to_16khz_mono() -> None:
    stereo_wav = _make_wav_bytes(duration_sec=1.0, sr=44100, channels=2, amplitude=0.5)
    waveform, sr = load_audio(stereo_wav)

    assert sr == TARGET_SR
    assert waveform.dtype == np.float32
    assert waveform.ndim == 1
    assert abs(waveform.size - TARGET_SR) <= 32
    # ffmpeg downmixes identical stereo channels using 1/sqrt(2) scaling per channel.
    assert np.max(np.abs(waveform)) == pytest.approx(0.5 * np.sqrt(2.0), abs=0.05)

    mono_wav = _make_wav_bytes(duration_sec=1.0, sr=44100, channels=1, amplitude=0.5)
    mono_wave, mono_sr = load_audio(mono_wav)
    assert mono_sr == TARGET_SR
    assert np.max(np.abs(mono_wave)) == pytest.approx(0.5, abs=0.05)


def test_load_audio_decodes_mp3_and_ogg_opus() -> None:
    wav_bytes = _make_wav_bytes(duration_sec=1.0, sr=16000, channels=1, amplitude=0.4)

    mp3_bytes = _transcode_in_memory(wav_bytes, output_format="mp3", codec="libmp3lame")
    mp3_wave, mp3_sr = load_audio(mp3_bytes)
    assert mp3_sr == TARGET_SR
    assert mp3_wave.dtype == np.float32
    assert mp3_wave.size >= int(0.9 * TARGET_SR)

    opus_bytes = _transcode_in_memory(wav_bytes, output_format="ogg", codec="libopus")
    opus_wave, opus_sr = load_audio(opus_bytes)
    assert opus_sr == TARGET_SR
    assert opus_wave.dtype == np.float32
    assert opus_wave.size >= int(0.9 * TARGET_SR)


def test_load_audio_caps_duration() -> None:
    wav_bytes = _make_wav_bytes(duration_sec=3.0, sr=16000, channels=1)
    waveform, sr = load_audio(wav_bytes, max_duration_sec=1.0)

    assert sr == TARGET_SR
    assert waveform.size <= TARGET_SR


def test_load_audio_rejects_garbage_bytes(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="app.audio"):
        with pytest.raises(AudioDecodeError):
            load_audio(b"not-valid-audio-data-at-all")
    assert "exit code" in caplog.text


def test_load_audio_handles_timeout_and_missing_ffmpeg(
    caplog: pytest.LogCaptureFixture,
) -> None:
    wav_bytes = _make_wav_bytes(duration_sec=0.5, sr=16000, channels=1)

    with caplog.at_level("WARNING", logger="app.audio"):
        with patch("app.audio.subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 5.0)):
            with pytest.raises(AudioDecodeError, match="timed out"):
                load_audio(wav_bytes)
        assert "timed out" in caplog.text

        caplog.clear()
        with patch("app.audio.subprocess.run", side_effect=FileNotFoundError()):
            with pytest.raises(AudioDecodeError, match="unavailable"):
                load_audio(wav_bytes)
        assert "unavailable" in caplog.text


def _make_speech_like_wave(
    speech_sec: float,
    pause_sec: float,
    sr: int = TARGET_SR,
    speech_amp: float = 0.25,
    noise_amp: float = 0.003,
    leading_zero_sec: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Create a synthetic speech+pause waveform purely in memory."""
    rng = np.random.default_rng(seed)
    n_zero = int(leading_zero_sec * sr)
    n_pause = int(pause_sec * sr)
    n_speech = int(speech_sec * sr)

    t = np.linspace(0.0, speech_sec, n_speech, endpoint=False)
    speech = speech_amp * np.sin(2.0 * np.pi * 220.0 * t)

    zeros = np.zeros(n_zero, dtype=np.float32)
    pause = rng.normal(0.0, noise_amp, size=n_pause).astype(np.float32)
    voiced = (speech + rng.normal(0.0, noise_amp, size=n_speech)).astype(np.float32)
    return np.concatenate([zeros, pause, voiced])


def test_estimate_noise_floor_ignores_digital_zero_padding() -> None:
    frames = np.array([0.0, 0.0, 0.02, 0.025, 0.30, 0.35], dtype=np.float32)
    floor = estimate_noise_floor(frames, percentile=15.0)
    assert floor > 0.015


def test_assess_quality_good_speech(caplog: pytest.LogCaptureFixture) -> None:
    wave_data = _make_speech_like_wave(speech_sec=3.0, pause_sec=1.0)
    with caplog.at_level("INFO", logger="app.audio"):
        quality = assess_quality(wave_data, TARGET_SR)

    assert quality == "good"
    assert "audio_quality=good reasons=none" in caplog.text


def test_assess_quality_insufficient_on_silence_and_steady_noise() -> None:
    silence = np.zeros(TARGET_SR * 2, dtype=np.float32)
    q_silence, reasons_silence = assess_quality_details(silence, TARGET_SR)
    assert q_silence == "insufficient"
    assert "no_speech_detected" in reasons_silence

    quiet = _make_speech_like_wave(
        speech_sec=3.0, pause_sec=1.0, speech_amp=0.0002, noise_amp=0.00005
    )
    q_quiet, reasons_quiet = assess_quality_details(quiet, TARGET_SR)
    assert q_quiet == "insufficient"
    assert "no_speech_detected" in reasons_quiet


def test_assess_quality_accepts_quiet_high_snr_speech() -> None:
    # Mirrors clean FLEURS studio clips: low overall gain (-50 dBFS) with +30 dB SNR.
    quiet_clean = _make_speech_like_wave(
        speech_sec=3.2, pause_sec=1.0, speech_amp=0.004, noise_amp=0.0001
    )
    quality, reasons = assess_quality_details(quiet_clean, TARGET_SR)
    assert quality == "good"
    assert reasons == []

    rng = np.random.default_rng(7)
    steady_noise = rng.normal(0.0, 0.05, size=TARGET_SR * 3).astype(np.float32)
    q_noise, reasons_noise = assess_quality_details(steady_noise, TARGET_SR)
    assert q_noise == "insufficient"
    assert "no_speech_detected" in reasons_noise


def test_assess_quality_duration_tiers() -> None:
    too_short = _make_speech_like_wave(speech_sec=0.6, pause_sec=1.0)
    q_short, reasons_short = assess_quality_details(too_short, TARGET_SR)
    assert q_short == "insufficient"
    assert "insufficient_speech_duration" in reasons_short

    degraded_short = _make_speech_like_wave(speech_sec=1.6, pause_sec=1.0)
    q_deg, reasons_deg = assess_quality_details(degraded_short, TARGET_SR)
    assert q_deg == "degraded"
    assert "short_speech_duration" in reasons_deg


def test_assess_quality_noise_and_clipping_tiers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    moderate_noise = _make_speech_like_wave(
        speech_sec=3.0,
        pause_sec=1.0,
        speech_amp=0.14,
        noise_amp=0.04,
        leading_zero_sec=0.0,
    )
    with caplog.at_level("INFO", logger="app.audio"):
        q_mod = assess_quality(moderate_noise, TARGET_SR)
    assert q_mod == "degraded"
    assert "moderate_noise" in caplog.text

    clean = _make_speech_like_wave(speech_sec=3.0, pause_sec=1.0)
    moderately_clipped = clean.copy()
    n_clip_mod = int(0.03 * clean.size)
    moderately_clipped[-n_clip_mod:] = 1.0
    q_clip_mod, reasons_clip_mod = assess_quality_details(moderately_clipped, TARGET_SR)
    assert q_clip_mod == "degraded"
    assert "moderate_clipping" in reasons_clip_mod

    severely_clipped = clean.copy()
    n_clip_sev = int(0.15 * clean.size)
    severely_clipped[-n_clip_sev:] = 1.0
    q_clip_sev, reasons_clip_sev = assess_quality_details(severely_clipped, TARGET_SR)
    assert q_clip_sev == "insufficient"
    assert "severe_clipping" in reasons_clip_sev


def test_assess_quality_clipping_not_diluted_by_long_silence() -> None:
    # 10s total: 8s silence + 2s speech where 15% of the speech segment is clipped.
    # Across the full 10s clip that is only 3%, so naive full-clip averaging would
    # miss severe clipping; evaluating over active frames preserves 15% (>10%).
    clipped_speech = _make_speech_like_wave(
        speech_sec=2.0, pause_sec=0.2, leading_zero_sec=0.0
    )
    n_clip = int(0.15 * int(2.0 * TARGET_SR))
    clipped_speech[-n_clip:] = 1.0
    long_silence = np.zeros(int(7.8 * TARGET_SR), dtype=np.float32)
    combined = np.concatenate([long_silence, clipped_speech])

    quality, reasons = assess_quality_details(combined, TARGET_SR)
    assert quality == "insufficient"
    assert "severe_clipping" in reasons

