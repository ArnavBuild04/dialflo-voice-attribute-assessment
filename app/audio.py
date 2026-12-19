"""Audio loading / decoding helpers.

Decodes uploaded audio formats (WAV, MP3, WebM/Opus, OGG, etc.) strictly in
memory via ffmpeg stdin/stdout pipes into a mono float32 waveform at 16 kHz.
"""
from __future__ import annotations

import logging
import subprocess

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SR: int = 16000
MAX_AUDIO_BYTES: int = 10 * 1024 * 1024  # 10 MB cap to bound request memory
MAX_DURATION_SEC: float = 30.0  # Cap decoded audio to bound RAM and latency
FFMPEG_TIMEOUT_SEC: float = 5.0

FRAME_MS: int = 25
HOP_MS: int = 10
MIN_SPEECH_DURATION_SEC: float = 1.0
GOOD_SPEECH_DURATION_SEC: float = 2.5
ABS_SILENCE_RMS: float = 0.0005
DIGITAL_ZERO_RMS: float = 1e-6
NOISE_FLOOR_PERCENTILE: float = 10.0
VAD_NOISE_MULTIPLIER: float = 1.5
INSUFFICIENT_SNR_DB: float = 3.0
DEGRADED_SNR_DB: float = 12.0
CLIP_THRESHOLD: float = 0.99
INSUFFICIENT_CLIP_RATIO: float = 0.10
DEGRADED_CLIP_RATIO: float = 0.01


class AudioDecodeError(ValueError):
    """Raised when uploaded audio cannot be safely decoded into a waveform."""


def validate_raw_audio(raw: bytes, max_bytes: int = MAX_AUDIO_BYTES) -> None:
    """Validate raw uploaded audio bytes before spawning a decoder process."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        logger.warning("Audio validation failed: empty payload")
        raise AudioDecodeError("Audio payload is empty.")
    if len(raw) > max_bytes:
        logger.warning(
            "Audio validation failed: payload size %d exceeds limit %d",
            len(raw),
            max_bytes,
        )
        raise AudioDecodeError(
            f"Audio payload exceeds maximum allowed size of {max_bytes} bytes."
        )


def build_ffmpeg_command(target_sr: int, max_duration_sec: float) -> list[str]:
    """Build an ffmpeg command that decodes stdin to mono f32le PCM on stdout."""
    if target_sr <= 0:
        raise ValueError("target_sr must be positive.")
    if max_duration_sec <= 0:
        raise ValueError("max_duration_sec must be positive.")

    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-t",
        f"{max_duration_sec:.3f}",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]


def decode_pcm_bytes(
    pcm_bytes: bytes,
    target_sr: int = TARGET_SR,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> np.ndarray:
    """Convert raw little-endian float32 PCM bytes into a validated 1D array."""
    if len(pcm_bytes) == 0:
        logger.warning("ffmpeg returned an empty PCM stream")
        raise AudioDecodeError("Decoded audio stream contains no samples.")
    if len(pcm_bytes) % 4 != 0:
        logger.warning("ffmpeg returned a misaligned PCM stream (%d bytes)", len(pcm_bytes))
        raise AudioDecodeError("Decoded PCM stream is misaligned.")

    wave = np.frombuffer(pcm_bytes, dtype="<f4").copy()
    if wave.size == 0 or not np.all(np.isfinite(wave)):
        logger.warning("Decoded waveform contains non-finite or empty samples")
        raise AudioDecodeError("Decoded waveform contains invalid or non-finite samples.")

    max_samples = int(target_sr * max_duration_sec)
    if max_samples > 0 and wave.size > max_samples:
        wave = wave[:max_samples]

    return wave.astype(np.float32, copy=False)


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    max_bytes: int = MAX_AUDIO_BYTES,
    max_duration_sec: float = MAX_DURATION_SEC,
    timeout_sec: float = FFMPEG_TIMEOUT_SEC,
) -> tuple[np.ndarray, int]:
    """Decode raw bytes in memory to a mono float32 waveform at `target_sr`."""
    validate_raw_audio(raw, max_bytes=max_bytes)
    cmd = build_ffmpeg_command(target_sr=target_sr, max_duration_sec=max_duration_sec)

    try:
        proc = subprocess.run(
            cmd,
            input=bytes(raw),
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        logger.warning("ffmpeg decoding timed out after %.1fs", timeout_sec)
        raise AudioDecodeError("Audio decoding timed out.") from exc
    except FileNotFoundError as exc:
        logger.error("ffmpeg binary is unavailable on PATH")
        raise AudioDecodeError("ffmpeg binary is unavailable.") from exc

    if proc.returncode != 0:
        logger.warning("ffmpeg decoding failed with exit code %d", proc.returncode)
        raise AudioDecodeError("Audio decoding failed.")

    wave = decode_pcm_bytes(
        proc.stdout,
        target_sr=target_sr,
        max_duration_sec=max_duration_sec,
    )
    return wave, target_sr


def slice_frames(
    wave: np.ndarray,
    sr: int,
    frame_ms: int = FRAME_MS,
    hop_ms: int = HOP_MS,
) -> np.ndarray:
    """Slice a 1D waveform into a 2D view of overlapping frames (n_frames, frame_len)."""
    if sr <= 0 or wave.size == 0:
        return np.empty((0, 0), dtype=np.float32)

    frame_len = max(1, int(sr * frame_ms / 1000))
    hop_len = max(1, int(sr * hop_ms / 1000))

    if wave.size < frame_len:
        return wave[np.newaxis, :]

    return np.lib.stride_tricks.sliding_window_view(wave, frame_len)[::hop_len]


def compute_frame_rms(
    wave: np.ndarray,
    sr: int,
    frame_ms: int = FRAME_MS,
    hop_ms: int = HOP_MS,
) -> np.ndarray:
    """Compute RMS energy over overlapping frames using 25 ms windows and 10 ms hops."""
    frames = slice_frames(wave, sr, frame_ms=frame_ms, hop_ms=hop_ms)
    if frames.size == 0:
        return np.empty(0, dtype=np.float32)

    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return rms.astype(np.float32, copy=False)


def estimate_noise_floor(
    frame_rms: np.ndarray,
    percentile: float = NOISE_FLOOR_PERCENTILE,
) -> float:
    """Estimate background noise RMS from a low percentile, ignoring digital-zero padding."""
    if frame_rms.size == 0:
        return 0.0

    non_zero = frame_rms[frame_rms > DIGITAL_ZERO_RMS]
    if non_zero.size == 0:
        return 0.0

    return float(np.percentile(non_zero, percentile))


def compute_active_mask(frame_rms: np.ndarray, noise_floor: float) -> np.ndarray:
    """Return boolean mask of frames exceeding the energy-VAD threshold."""
    if frame_rms.size == 0:
        return np.empty(0, dtype=bool)
    vad_threshold = max(ABS_SILENCE_RMS, noise_floor * VAD_NOISE_MULTIPLIER)
    return frame_rms > vad_threshold


def compute_speech_stats(
    frame_rms: np.ndarray,
    noise_floor: float,
    hop_ms: int = HOP_MS,
) -> tuple[float, float, float]:
    """Return (speech_duration_sec, speech_rms, snr_db) via energy-based VAD."""
    if frame_rms.size == 0:
        return 0.0, 0.0, 0.0

    active_mask = compute_active_mask(frame_rms, noise_floor)
    active_count = int(np.sum(active_mask))

    if active_count == 0:
        return 0.0, float(np.max(frame_rms)), 0.0

    speech_duration_sec = active_count * (hop_ms / 1000.0)
    speech_rms = float(np.mean(frame_rms[active_mask]))

    if noise_floor <= DIGITAL_ZERO_RMS:
        snr_db = 60.0
    else:
        snr_db = float(20.0 * np.log10(speech_rms / noise_floor))

    return speech_duration_sec, speech_rms, snr_db


def compute_clip_ratio(
    samples: np.ndarray,
    threshold: float = CLIP_THRESHOLD,
) -> float:
    """Return the fraction of samples at or above the clipping threshold."""
    if samples.size == 0:
        return 0.0
    return float(np.mean(np.abs(samples) >= threshold))


def assess_quality_details(wave: np.ndarray, sr: int) -> tuple[str, list[str]]:
    """Assess waveform quality and return ('good'|'degraded'|'insufficient', reasons)."""
    if (
        not isinstance(wave, np.ndarray)
        or wave.ndim != 1
        or wave.size == 0
        or sr <= 0
        or not np.all(np.isfinite(wave))
    ):
        return "insufficient", ["invalid_waveform"]

    frames = slice_frames(wave, sr)
    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(
        np.float32, copy=False
    )
    noise_floor = estimate_noise_floor(frame_rms)
    active_mask = compute_active_mask(frame_rms, noise_floor)
    speech_duration_sec, _, snr_db = compute_speech_stats(frame_rms, noise_floor)

    # Evaluate clipping over active speech frames so long pauses do not dilute it.
    clip_target = frames[active_mask] if np.any(active_mask) else wave
    clip_ratio = compute_clip_ratio(clip_target)

    insufficient_reasons: list[str] = []
    if speech_duration_sec == 0.0:
        insufficient_reasons.append("no_speech_detected")
    elif speech_duration_sec < MIN_SPEECH_DURATION_SEC:
        insufficient_reasons.append("insufficient_speech_duration")
    if speech_duration_sec > 0.0 and snr_db < INSUFFICIENT_SNR_DB:
        insufficient_reasons.append("severe_noise")
    if clip_ratio > INSUFFICIENT_CLIP_RATIO:
        insufficient_reasons.append("severe_clipping")

    if insufficient_reasons:
        return "insufficient", insufficient_reasons

    degraded_reasons: list[str] = []
    if speech_duration_sec < GOOD_SPEECH_DURATION_SEC:
        degraded_reasons.append("short_speech_duration")
    if snr_db < DEGRADED_SNR_DB:
        degraded_reasons.append("moderate_noise")
    if clip_ratio > DEGRADED_CLIP_RATIO:
        degraded_reasons.append("moderate_clipping")

    if degraded_reasons:
        return "degraded", degraded_reasons

    return "good", []


def assess_quality(wave: np.ndarray, sr: int) -> str:
    """Return 'good' | 'degraded' | 'insufficient' and log non-PII quality reasons."""
    quality, reasons = assess_quality_details(wave, sr)
    reason_str = ",".join(reasons) if reasons else "none"
    logger.info("audio_quality=%s reasons=%s", quality, reason_str)
    return quality
